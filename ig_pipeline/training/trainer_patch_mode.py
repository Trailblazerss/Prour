"""Mode-conditioned extension of the external `trainer_patch.py` reward module.

The IG paper's reward is:
    R_t = log P(y | h_t, Q_t, A_t) − log P(y | h_t)
where Q_t is the QueryGenerator's question and A_t is the (simulated) responder's answer.

We extend this so the *responder* and the *target* y are chosen per row by `mode_t`
(precomputed at data-prep time and stored in the parquet's `mode` column):

    mode = CLARIFY → target y = G*  ; A_t produced by Qwen3-8B user-sim
    mode = VERIFY  → target y = a*_t ; A_t produced by Qwen3-8B Verifier (policy + history-grounded)

The PMI formula is unchanged; only the source of A_t and the value of y differ.

Why we override the full orchestrator (not just the fetcher):
    The reference `compute_log_prob_qa_reward` implementation calls
        fetch_responses_batch(selected_questions, selected_ground_truths)
    with only TWO positional args (see trainer_patch.py line 861). Monkey-patching
    `fetch_responses_batch` alone never receives `mode` or `history` — every row
    falls back to CLARIFY. To wire the mode signal through, we must own the call
    site. We do that here by re-implementing the orchestrator, importing IG's
    helper functions to keep the change surface minimal.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ig_pipeline.utils.history import strip_hidden_thinking

logger = logging.getLogger(__name__)

INSUFFICIENT_EVIDENCE = "insufficient evidence"
DEFAULT_MODE = "clarify"
DEFAULT_REWARD_HISTORY_MAX_CHARS = int(os.environ.get("IG_PIPELINE_REWARD_HISTORY_MAX_CHARS", "8000"))

# Mode-specific recovery prompts used to score PMI:
#   R = log P(target | h, Q, A) − log P(target | h)
# IG's RECOVER_PROMPT_TEMPLATE asks the model to summarize hidden user intent,
# which matches the clarify-mode target (G*, a goal description) but NOT the
# verify-mode target (a*_t, a serialized next action). For verify rows we ask
# the model to predict the next tool call instead, and label the response turn
# with "Verifier:" rather than "User:" since the answer is grounded evidence,
# not a user utterance.
VERIFY_RECOVER_PROMPT_TEMPLATE = """You are a τ-bench agent. Given the dialogue history and any verifier evidence, predict the next tool call the agent should make.

[Dialogue]
{history}
{verification_turn}

### Next tool call:"""


# ---------------------------------------------------------------------------
# Mode-aware response fetcher
# ---------------------------------------------------------------------------
def _build_user_sim_client():
    from ig_pipeline.llm_client import ChatClient

    return ChatClient(
        model=os.environ.get("USER_SIM_MODEL", "Qwen/Qwen3-8B"),
        base_url=os.environ.get(
            "USER_SIM_BASE_URL",
            os.environ.get("IG_QWEN_BASE_URL", "http://127.0.0.1:18000/v1"),
        ),
        api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        temperature=0.7,
    )


def _build_verifier_client():
    from ig_pipeline.llm_client import ChatClient

    return ChatClient(
        model=os.environ.get("VERIFIER_MODEL", "Qwen/Qwen3-8B"),
        base_url=os.environ.get(
            "VERIFIER_BASE_URL",
            os.environ.get("IG_QWEN_BASE_URL", "http://127.0.0.1:18000/v1"),
        ),
        api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        temperature=0.0,
    )


def _load_training_policy() -> str:
    """Load the domain wiki for the training-time Verifier (Gap-2 mitigation).

    Reads from env var `TRAINING_DOMAIN={retail,airline}` and imports the corresponding
    tau_bench wiki text. Falls back to empty string if not available.
    """
    domain = os.environ.get("TRAINING_DOMAIN", "retail").lower()
    try:
        if domain == "retail":
            from tau_bench.envs.retail.wiki import WIKI  # type: ignore[import-not-found]
            return WIKI
        if domain == "airline":
            from tau_bench.envs.airline.wiki import WIKI  # type: ignore[import-not-found]
            return WIKI
    except Exception as exc:
        logger.warning("Could not load %s wiki for training Verifier: %s", domain, exc)
    return ""


_CACHED_POLICY: Optional[str] = None
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)


def _policy_text() -> str:
    global _CACHED_POLICY
    if _CACHED_POLICY is None:
        _CACHED_POLICY = _load_training_policy()
    return _CACHED_POLICY


def _truncate_history(history: str, max_chars: int) -> str:
    if len(history) <= max_chars:
        return history

    # Preserve the most recent tail so teacher-generated suffixes survive when
    # the prompt is trimmed to the reward history budget.
    truncated = history[-max_chars:].lstrip()
    return f"... [truncated earlier history] ...\n{truncated}".strip()


def _extract_think_content(text: Optional[str]) -> str:
    if not text:
        return ""
    match = _THINK_BLOCK_RE.search(str(text))
    if not match:
        return ""
    return match.group(1).strip()


def _build_response_record(*, mode: str, response: Optional[str]) -> Dict[str, Any]:
    raw = response or ""
    return {
        "response_mode": mode,
        "response_role": "verifier" if mode == "verify" else "user_sim",
        "response_raw": raw,
        "response_think": _extract_think_content(raw),
        "response_final": strip_hidden_thinking(raw),
    }


def _extract_history_from_prompt(prompt_text: str) -> str:
    """Extract the dialogue history from either repo or legacy IG prompts.

    The current ig_pipeline trainset writes prompts with `[Dialogue history]` and
    `[Task]` sections, while the upstream IG reward code expects `Context:` / `Your task:`.
    This helper supports both so the reward path preserves the teacher-history suffix
    generated during trainset extraction.
    """
    if not prompt_text:
        return ""

    text = str(prompt_text)
    patterns = (
        r"\[Dialogue history\]\s*(.*?)(?:\n\[Task\]|\Z)",
        r"\[Dialogue history at decision point\]\s*(.*?)(?:\n\[Task\]|\Z)",
        r"Context:\s*(.*?)(?:Your task:|$)",
    )
    history = None
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            history = match.group(1).strip()
            break

    if history is None:
        history = text.strip()

    history = strip_hidden_thinking(history)
    return _truncate_history(history, DEFAULT_REWARD_HISTORY_MAX_CHARS)


def _user_sim_answer(question: str, g_star: str, client) -> str:
    """Single-turn user-sim: given the question and the hidden G*, produce a reply."""
    system = (
        "Role\n"
        "You are a user interacting with an agent. Your behavior simulates a human user "
        "following a hidden instruction.\n"
        f"Your hidden instruction:\n{g_star}\n\n"
        "Instructions:\n"
        "conversation guidelines:\n"
        "- Respond with one message at a time using first-person statements.\n"
        "- Do not invent details that are not in the instruction; if something is unknown, "
        "say you do not remember it.\n"
        "- Rephrase the instruction in your own words and maintain a natural, human-like tone.\n\n"
        "IMPORTANT - Handling vague or generic questions:\n"
        "- If the agent asks a vague, overly broad, or generic question (e.g., \"Is there any "
        "additional information?\", \"Can you tell me more?\", \"Anything else?\"), reply with: "
        "\"No, that's all.\" or \"Just do what I asked.\"\n"
        "- If the agent outputs a placeholder or acts out of character (e.g., text like "
        "\"Your concise and specific clarifying question to the user here\"), reply with: "
        "\"Who are you talking to?\"\n"
        "- For such questions, only provide information if it is DIRECTLY relevant to the current "
        "step of the instruction.\n"
        "- If the question is too vague to answer meaningfully, respond with something like "
        "\"I'm not sure what specific information you need\" or \"Could you be more specific?\"\n"
        "- Prefer specific, targeted questions that help the agent understand your exact needs.\n"
        f"Question: {question}\n"
        "expected output:\n"
        "A single user utterance that follows the instruction and guidelines."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    try:
        return client.chat(
            messages,
            temperature=0.7,
            max_tokens=128,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        ).strip()
    except Exception as exc:
        logger.warning("user-sim call failed: %s", exc)
        return "No, that's all."


def _verifier_answer(question: str, history_text: str, client) -> str:
    """Bounded grounded answer for training-time verify rows.

    At training time we do NOT have a live τ-bench env per row (rollouts are
    step-level snapshots, not full episodes), so the training Verifier cannot
    issue new tool calls. To bring the training signal closer to eval-time
    Verifier behavior, we give the model two grounded sources:

      (a) Cached tool outputs that the original agent already retrieved — these
          are present in `history_text` as 'Tool[name]: ...' lines, rendered by
          `render_history()`.
      (b) The domain policy wiki, loaded once via `_policy_text()`.

    The model is instructed to return `insufficient evidence` if neither source
    supports an answer. This preserves PMI integrity: the answer is grounded in
    sources independent of the trained QueryGenerator policy π_θ.
    """
    policy = _policy_text()
    policy_block = f"\n\n[Domain policy / wiki]\n{policy[:6000]}" if policy else ""
    system = (
        "You are a Verifier. Answer the verification query using ONLY two grounded "
        "sources:\n"
        "  (1) Cached tool outputs that appear in the dialogue history below "
        "(rendered as 'Tool[name]: ...').\n"
        "  (2) The domain policy / wiki text below.\n"
        f"If neither source supports an answer, reply with exactly '{INSUFFICIENT_EVIDENCE}'. "
        "Do not speculate, do not invent values."
        f"{policy_block}\n\n[Dialogue history]\n{history_text}"
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    try:
        return client.chat(
            messages,
            temperature=0.0,
            max_tokens=256,
            # Keep the raw verifier answer in logs, but do not ask the model to
            # emit an internal think block for the training-time reward path.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            strip_thinking=False,
        ).strip()
    except Exception as exc:
        logger.warning("verifier call failed: %s", exc)
        return INSUFFICIENT_EVIDENCE


def fetch_responses_batch_mode_aware(
    questions: List[Optional[str]],
    ground_truths: List[str],
    *,
    modes: Optional[List[Optional[str]]] = None,
    histories: Optional[List[str]] = None,
) -> List[Optional[str]]:
    """Mode-aware drop-in replacement for `trainer_patch.fetch_responses_batch`.

    When called via the legacy 2-arg signature (no modes/histories), every row
    defaults to CLARIFY — matching the original IG behavior. The mode signal flows
    through only when our patched orchestrator passes it explicitly.
    """
    user_client = None
    verify_client = None
    out: List[Optional[str]] = []
    n = len(questions)
    modes = modes if modes is not None else [None] * n
    histories = histories if histories is not None else [""] * n

    for i in range(n):
        q = questions[i]
        gt = ground_truths[i]
        mode = (modes[i] if i < len(modes) and modes[i] else DEFAULT_MODE).lower()
        h = histories[i] if i < len(histories) else ""
        if not q or not gt:
            out.append(None)
            continue
        if mode == "verify":
            if verify_client is None:
                verify_client = _build_verifier_client()
            out.append(_verifier_answer(q, h, verify_client))
        else:  # CLARIFY
            if user_client is None:
                user_client = _build_user_sim_client()
            out.append(_user_sim_answer(q, gt, user_client))
    return out


def _extract_question_robust(response: str, base_extract) -> Optional[str]:
    """Accept common Qwen variants, but only if the final answer is outside <think>."""
    response = strip_hidden_thinking(response)
    question = base_extract(response)
    if question:
        return question
    if not response:
        return None

    text = response.strip()
    text = re.sub(r"<\|im_end\|>\s*$", "", text).strip()
    upper = text.upper()
    if upper.startswith("NO") or "NO NEED" in upper[:100]:
        return None

    patterns = [
        r"^YES\s*\[\s*(.*?)\s*\]\s*\[/QUESTION\]\s*$",
        r"^YES\s*[:\-]?\s*(.+?)\s*\[/QUESTION\]\s*$",
        r"^YES\s*[:\-]?\s*(.+?)\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if not match:
            continue
        question = match.group(1).strip()
        question = re.sub(r"^\[QUESTION\]\s*", "", question, flags=re.IGNORECASE).strip()
        question = re.sub(r"\s*\[/QUESTION\]\s*$", "", question, flags=re.IGNORECASE).strip()
        question = question.strip("[] ").strip()
        if len(question) < 10:
            continue
        if "?" not in question:
            question = question.rstrip(".")
        return question

    return None


def _select_rollouts_for_batch(questions: List[Optional[str]], select_rollouts_per_prompt):
    """Adapt IG's fixed 8-rollout selector to the actual batch layout in this run."""
    batch_size = len(questions)
    if batch_size <= 0:
        return [], [], {"total_prompts": 0, "selected_prompts": 0, "skipped_prompts": 0, "total_questions": 0, "selected_questions": 0}

    configured_rollouts = max(1, int(os.environ.get("IG_ROLLOUTS_PER_PROMPT", "1")))
    if batch_size % configured_rollouts == 0 and batch_size >= configured_rollouts:
        rollouts_per_prompt = configured_rollouts
    elif batch_size % 8 == 0 and batch_size >= 8:
        rollouts_per_prompt = 8
    else:
        rollouts_per_prompt = 1

    if rollouts_per_prompt == 8:
        select_count = 6
        max_no_question = 6
    elif rollouts_per_prompt == 1:
        select_count = 1
        max_no_question = 0
    else:
        # For smaller grouped runs (e.g. n=2 or n=4), keep the whole group so
        # GRPO-style relative rewards still see all sampled rollouts.
        select_count = rollouts_per_prompt
        max_no_question = rollouts_per_prompt

    configured_select_count = os.environ.get("IG_SELECTED_ROLLOUTS_PER_PROMPT")
    if configured_select_count is not None and configured_select_count != "":
        select_count = max(1, min(rollouts_per_prompt, int(configured_select_count)))
        max_no_question = max(select_count, min(max_no_question, rollouts_per_prompt))

    return select_rollouts_per_prompt(
        questions,
        rollouts_per_prompt=rollouts_per_prompt,
        select_count=select_count,
        max_no_question=max_no_question,
    )


def _prepare_merged_log_prob_batch_for_verl(merged_batch: dict, pad_token_id: int) -> dict:
    """Augment IG's merged batch with the fields current verl expects."""
    prompt_width = merged_batch["input_ids"].shape[1] - merged_batch["responses"].shape[1]
    if prompt_width <= 0:
        raise ValueError(f"invalid merged batch prompt width: {prompt_width}")

    prepared = dict(merged_batch)
    prepared["prompts"] = merged_batch["input_ids"][:, :prompt_width].clone()
    prepared["response_mask"] = (merged_batch["responses"] != pad_token_id).to(torch.long)
    return prepared


def _safe_mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _add_mode_split_metrics(
    metrics: dict[str, Any],
    *,
    log_prob_rewards: torch.Tensor,
    valid_mask: torch.Tensor,
    modes_per_row: List[str],
    questions: List[str],
    selected_modes: List[str],
    mode_valid_log_probs_with: dict[str, List[float]],
    mode_valid_log_probs_without: dict[str, List[float]],
) -> None:
    """Populate clarify/verify slices for the reward curves.

    The machine-readable training log uses these scalars to reconstruct the
    paper-style dynamics plots without scraping stdout.
    """
    for mode in ("clarify", "verify"):
        mode_row_indices = [idx for idx, row_mode in enumerate(modes_per_row) if row_mode == mode]
        mode_question_count = sum(1 for idx in mode_row_indices if questions[idx])
        mode_selected_count = sum(1 for row_mode in selected_modes if row_mode == mode)
        mode_reward_values = [float(log_prob_rewards[idx].item()) for idx in mode_row_indices]
        mode_valid_reward_values = [
            float(log_prob_rewards[idx].item()) for idx in mode_row_indices if bool(valid_mask[idx].item())
        ]
        with_values = mode_valid_log_probs_with.get(mode, [])
        without_values = mode_valid_log_probs_without.get(mode, [])

        metrics[f"log_prob_reward/{mode}/n_selected"] = float(mode_selected_count)
        metrics[f"log_prob_reward/{mode}/num_questions"] = float(mode_question_count)
        metrics[f"log_prob_reward/{mode}/num_valid"] = float(len(mode_valid_reward_values))
        metrics[f"log_prob_reward/{mode}/mean"] = _safe_mean(mode_reward_values)
        metrics[f"log_prob_reward/{mode}/valid_mean"] = _safe_mean(mode_valid_reward_values)
        metrics[f"log_prob_reward/{mode}/valid_ratio"] = (
            float(len(mode_valid_reward_values) / mode_question_count) if mode_question_count > 0 else 0.0
        )
        metrics[f"log_prob_reward/{mode}/lp_with_mean"] = _safe_mean(with_values)
        metrics[f"log_prob_reward/{mode}/lp_without_mean"] = _safe_mean(without_values)
        metrics[f"log_prob_reward/{mode}/lp_diff_mean"] = (
            _safe_mean(with_values) - _safe_mean(without_values)
            if with_values or without_values
            else 0.0
        )


# ---------------------------------------------------------------------------
# Mode-aware reward orchestrator (replaces IG's compute_log_prob_qa_reward)
# ---------------------------------------------------------------------------
def compute_log_prob_qa_reward_mode_aware(batch, tokenizer, actor_rollout_wg, metrics, timing_raw):
    """Mode-aware reimplementation of IG's `compute_log_prob_qa_reward`.

    Same control flow as IG (selection → fetch responses → merged log-prob → PMI),
    but:
      - extracts the per-row `mode` from `batch.non_tensor_batch["mode"]`,
      - extracts per-row `history` via the repo-aware `_extract_history_from_prompt`,
      - passes both arrays into `fetch_responses_batch_mode_aware` explicitly.

    All IG helper functions are imported, not duplicated.
    """
    # IG helpers
    from trainer_patch import (  # type: ignore[import-not-found]
        _extract_question,
        construct_merged_log_prob_batch,
        log_complete_step_data,
        log_rollout_questions,
        select_rollouts_per_prompt,
    )
    from verl import DataProto  # type: ignore[import-not-found]
    from verl.utils import tensordict_utils as tu  # type: ignore[import-not-found]
    from verl.utils.profiler import marked_timer  # type: ignore[import-not-found]
    from verl.workers.utils.padding import (  # type: ignore[import-not-found]
        left_right_2_no_padding,
        no_padding_2_padding,
    )

    print("\n" + "=" * 70)
    print("Mode-Aware Log-Prob QA Reward")
    print("=" * 70)

    start_time = time.time()

    try:
        batch_size = len(batch.batch["prompts"])

        # 1. Decode (response is full length)
        prompts = tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
        responses = tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)

        # 2. Ground truths and modes (per row).
        ground_truths: List[str] = []
        modes_per_row: List[str] = []
        rm_data = batch.non_tensor_batch.get("reward_model", [{}] * batch_size)
        if isinstance(rm_data, np.ndarray):
            rm_data = rm_data.tolist()
        mode_data = batch.non_tensor_batch.get("mode", [DEFAULT_MODE] * batch_size)
        if isinstance(mode_data, np.ndarray):
            mode_data = mode_data.tolist()
        rm_modes_debug: List[Optional[str]] = []
        for i in range(batch_size):
            rm_item = rm_data[i] if isinstance(rm_data[i], dict) else {}
            if rm_item:
                gt = rm_item.get("ground_truth_clean") or rm_item.get("ground_truth", "")
            else:
                gt = ""
            ground_truths.append(gt)
            m = mode_data[i] if i < len(mode_data) else None
            if not m and rm_item:
                m = rm_item.get("mode")
            rm_modes_debug.append(rm_item.get("mode") if rm_item else None)
            modes_per_row.append(str(m or DEFAULT_MODE).lower())

        # 3. Extract questions + per-row histories.
        questions = [_extract_question_robust(r, _extract_question) for r in responses]
        histories = [_extract_history_from_prompt(p) for p in prompts]

        total_questions = sum(1 for q in questions if q)
        print(f"   Total questions extracted: {total_questions}/{batch_size}")
        print(f"   Mode dist: clarify={modes_per_row.count('clarify')}, "
              f"verify={modes_per_row.count('verify')}, other={batch_size - modes_per_row.count('clarify') - modes_per_row.count('verify')}")
        current_step = int(metrics.get("global_step", 0))
        if current_step <= 5:
            print(f"   Debug modes raw={mode_data[:8]} rm_mode={rm_modes_debug[:8]}", flush=True)

        log_rollout_questions(
            step=int(metrics.get("global_step", 0)),
            prompts=prompts,
            responses=responses,
            questions=questions,
            ground_truths=ground_truths,
            save_to_file=False,
        )

        # 4. Select best rollouts per prompt (uses IG's selection logic).
        selected_indices, skipped_prompts, select_stats = _select_rollouts_for_batch(
            questions,
            select_rollouts_per_prompt=select_rollouts_per_prompt,
        )
        print(
            f"   Selected: {len(selected_indices)} rollouts from "
            f"{select_stats['selected_prompts']}/{select_stats['total_prompts']} prompts"
        )

        # Handle empty selection (same path as IG's no-rollouts branch).
        if len(selected_indices) == 0:
            for i, response in enumerate(responses[:2]):
                snippet = (response or "")[:300].replace("\n", "\\n")
                print(f"   Raw response[{i}]: {snippet}", flush=True)
            log_prob_rewards = torch.zeros(batch_size)
            valid_mask = torch.zeros(batch_size, dtype=torch.bool)
            batch.non_tensor_batch["log_prob_rewards"] = log_prob_rewards.numpy()
            extra_info_list = batch.non_tensor_batch.get("extra_info", [{} for _ in range(batch_size)])
            if not isinstance(extra_info_list, list):
                extra_info_list = [{} for _ in range(batch_size)]
            for i in range(batch_size):
                if not isinstance(extra_info_list[i], dict):
                    extra_info_list[i] = {}
                extra_info_list[i]["log_prob_rewards"] = 0.0
            batch.non_tensor_batch["extra_info"] = np.array(extra_info_list, dtype=object)
            metrics["log_prob_reward/mean"] = 0.0
            metrics["log_prob_reward/valid_mean"] = 0.0
            metrics["log_prob_reward/valid_ratio"] = 0.0
            metrics["log_prob_reward/batch_discarded"] = 1.0
            metrics["log_prob_reward/num_questions"] = float(total_questions)
            metrics["log_prob_reward/num_valid"] = 0.0
            metrics["log_prob_reward/n_selected_clarify"] = 0.0
            metrics["log_prob_reward/n_selected_verify"] = 0.0
            _add_mode_split_metrics(
                metrics,
                log_prob_rewards=log_prob_rewards,
                valid_mask=valid_mask,
                modes_per_row=modes_per_row,
                questions=questions,
                selected_modes=[],
                mode_valid_log_probs_with={"clarify": [], "verify": []},
                mode_valid_log_probs_without={"clarify": [], "verify": []},
            )
            return

        metrics["log_prob_reward/batch_discarded"] = 0.0
        metrics["log_prob_reward/prompts_skipped"] = float(len(skipped_prompts))
        metrics["log_prob_reward/prompts_used"] = float(select_stats["selected_prompts"])

        # 5. Mode-aware response fetch — the core of this patch.
        selected_questions = [questions[i] for i in selected_indices]
        selected_ground_truths = [ground_truths[i] for i in selected_indices]
        selected_modes = [modes_per_row[i] for i in selected_indices]
        selected_histories = [histories[i] for i in selected_indices]
        mode_valid_log_probs_with: dict[str, List[float]] = {"clarify": [], "verify": []}
        mode_valid_log_probs_without: dict[str, List[float]] = {"clarify": [], "verify": []}

        with marked_timer("fetch_responses_mode_aware", timing_raw, "yellow"):
            user_responses_selected = fetch_responses_batch_mode_aware(
                selected_questions,
                selected_ground_truths,
                modes=selected_modes,
                histories=selected_histories,
            )

        response_records: List[Optional[Dict[str, Any]]] = []
        for local_idx, orig_idx in enumerate(selected_indices):
            mode = selected_modes[local_idx]
            raw_response = user_responses_selected[local_idx] if local_idx < len(user_responses_selected) else None
            record = _build_response_record(mode=mode, response=raw_response)
            response_records.append(record)
            question_preview = (selected_questions[local_idx] or "").strip()
            think_preview = (record.get("response_think") or "").strip()
            final_preview = (record.get("response_final") or "").strip()
            if mode == "verify":
                role_label = "Verify"
            else:
                role_label = "User-sim"
            print(f"   {role_label} row[{orig_idx}] question: {question_preview[:180]}", flush=True)
            if think_preview:
                print(f"      think: {think_preview[:400]}", flush=True)
            print(f"      final: {final_preview[:400]}", flush=True)

        # Per-mode count metric (Gap-1 verification signal).
        n_verify_rows = sum(1 for m in selected_modes if m == "verify")
        n_clarify_rows = sum(1 for m in selected_modes if m == "clarify")
        metrics["log_prob_reward/n_selected_clarify"] = float(n_clarify_rows)
        metrics["log_prob_reward/n_selected_verify"] = float(n_verify_rows)

        # 6. Build (with-QA, without-QA) prompts for merged log-prob.
        # CLARIFY rows use IG's intent-summary template (target y = G*).
        # VERIFY rows use a next-action template (target y = a*_t) — see header.
        from trainer_patch import RECOVER_PROMPT_TEMPLATE  # type: ignore[import-not-found]

        prompts_with_qa: List[str] = []
        prompts_without_qa: List[str] = []
        gt_completions: List[str] = []
        valid_indices: List[int] = []
        orig_valid_indices: List[int] = []

        for local_idx, orig_idx in enumerate(selected_indices):
            q = selected_questions[local_idx]
            record = response_records[local_idx] if local_idx < len(response_records) else {}
            u = user_responses_selected[local_idx]
            gt = selected_ground_truths[local_idx]
            h = histories[orig_idx]
            mode = selected_modes[local_idx]
            if mode == "verify":
                u = (record.get("response_final") or "").strip()
            if not (q and u and gt):
                continue
            valid_indices.append(local_idx)
            orig_valid_indices.append(orig_idx)
            if mode == "verify":
                verification_turn = f"Agent (verify query): {q}\nVerifier: {u}"
                prompts_with_qa.append(
                    VERIFY_RECOVER_PROMPT_TEMPLATE.format(history=h, verification_turn=verification_turn)
                )
                prompts_without_qa.append(
                    VERIFY_RECOVER_PROMPT_TEMPLATE.format(history=h, verification_turn="")
                )
            else:  # clarify (default)
                clarification_turn = f"Question and User Response:\n{q}\n{u}"
                prompts_with_qa.append(
                    RECOVER_PROMPT_TEMPLATE.format(history=h, clarification_turn=clarification_turn)
                )
                prompts_without_qa.append(
                    RECOVER_PROMPT_TEMPLATE.format(history=h, clarification_turn="")
                )
            gt_completions.append(gt)

        # 7. Compute log probs (single merged batch).
        log_prob_rewards = torch.zeros(batch_size)
        valid_mask = torch.zeros(batch_size, dtype=torch.bool)
        log_probs_with_list: List[float] = []
        log_probs_without_list: List[float] = []

        if len(valid_indices) > 0:
            merged_batch, original_size, split_point = construct_merged_log_prob_batch(
                prompts_with_qa, prompts_without_qa, gt_completions, tokenizer, num_workers=4
            )
            merged_batch = _prepare_merged_log_prob_batch_for_verl(merged_batch, tokenizer.pad_token_id)
            data_merged = DataProto.from_single_dict(merged_batch)
            batch_td = left_right_2_no_padding(data_merged.to_tensordict())
            tu.assign_non_tensor(
                batch_td,
                calculate_entropy=False,
                no_lora_adapter=False,
                compute_loss=False,
                temperature=1.0,
                use_dynamic_bsz=False,
                micro_batch_size_per_gpu=1,
            )

            with marked_timer("log_prob_merged_mode_aware", timing_raw, "cyan"):
                output = actor_rollout_wg.compute_log_prob(batch_td)

            log_probs = tu.get(output, "log_probs").detach()
            log_probs = no_padding_2_padding(log_probs, batch_td)
            response_mask = merged_batch["response_mask"].float()
            del output, data_merged, batch_td
            torch.cuda.empty_cache()

            log_probs_cpu = log_probs.cpu()
            response_mask_cpu = response_mask.cpu()
            del log_probs, response_mask
            torch.cuda.empty_cache()

            for idx in range(len(valid_indices)):
                if idx >= original_size:
                    break
                mode = selected_modes[idx]
                orig_idx = orig_valid_indices[idx]
                valid_mask[orig_idx] = True

                mask_w = response_mask_cpu[idx].bool()
                num_tokens_w = mask_w.sum().item()
                avg_lp_with = log_probs_cpu[idx][mask_w].mean().item() if num_tokens_w > 0 else 0.0

                without_idx = idx + split_point
                mask_wo = response_mask_cpu[without_idx].bool()
                num_tokens_wo = mask_wo.sum().item()
                avg_lp_without = log_probs_cpu[without_idx][mask_wo].mean().item() if num_tokens_wo > 0 else 0.0

                reward = avg_lp_with - avg_lp_without
                log_prob_rewards[orig_idx] = reward
                log_probs_with_list.append(avg_lp_with)
                log_probs_without_list.append(avg_lp_without)
                if mode in mode_valid_log_probs_with:
                    mode_valid_log_probs_with[mode].append(avg_lp_with)
                    mode_valid_log_probs_without[mode].append(avg_lp_without)

        # 8. Stash rewards in extra_info (verl reward manager reads from here).
        extra_info_list = batch.non_tensor_batch.get("extra_info", [{} for _ in range(batch_size)])
        if not isinstance(extra_info_list, list):
            extra_info_list = [{} for _ in range(batch_size)]
        for i in range(batch_size):
            if not isinstance(extra_info_list[i], dict):
                extra_info_list[i] = {}
            extra_info_list[i]["log_prob_rewards"] = float(log_prob_rewards[i].item())
            extra_info_list[i]["valid_for_update"] = bool(valid_mask[i].item())
            extra_info_list[i]["mode"] = modes_per_row[i]
        batch.non_tensor_batch["extra_info"] = np.array(extra_info_list, dtype=object)
        batch.non_tensor_batch["log_prob_rewards"] = log_prob_rewards.numpy()
        batch.non_tensor_batch["valid_for_update"] = valid_mask.numpy()

        # 9. Metrics.
        valid_rewards = log_prob_rewards[valid_mask]
        metrics["log_prob_reward/mean"] = float(log_prob_rewards.mean().item())
        metrics["log_prob_reward/valid_mean"] = float(valid_rewards.mean().item()) if len(valid_rewards) > 0 else 0.0
        metrics["log_prob_reward/valid_ratio"] = float(valid_mask.float().mean().item())
        metrics["log_prob_reward/num_questions"] = float(total_questions)
        metrics["log_prob_reward/num_valid"] = float(valid_mask.sum().item())
        if log_probs_with_list:
            metrics["log_prob_reward/lp_with_mean"] = float(np.mean(log_probs_with_list))
            metrics["log_prob_reward/lp_without_mean"] = float(np.mean(log_probs_without_list))
            metrics["log_prob_reward/lp_diff_mean"] = float(
                np.mean(log_probs_with_list) - np.mean(log_probs_without_list)
            )
        else:
            metrics["log_prob_reward/lp_with_mean"] = 0.0
            metrics["log_prob_reward/lp_without_mean"] = 0.0
            metrics["log_prob_reward/lp_diff_mean"] = 0.0

        _add_mode_split_metrics(
            metrics,
            log_prob_rewards=log_prob_rewards,
            valid_mask=valid_mask,
            modes_per_row=modes_per_row,
            questions=questions,
            selected_modes=selected_modes,
            mode_valid_log_probs_with=mode_valid_log_probs_with,
            mode_valid_log_probs_without=mode_valid_log_probs_without,
        )

        # Optional detailed log for the first few steps.
        try:
            rewards_list = [float(log_prob_rewards[oi].item()) for oi in orig_valid_indices]
            log_complete_step_data(
                step=int(metrics.get("global_step", 0)),
                prompts=prompts,
                responses=responses,
                questions=questions,
                ground_truths=ground_truths,
                user_responses=user_responses_selected,
                log_probs_with=log_probs_with_list,
                log_probs_without=log_probs_without_list,
                rewards=rewards_list,
                selected_indices=selected_indices,
                valid_orig_indices=orig_valid_indices,
                response_records=response_records,
            )
        except Exception as exc:
            logger.warning("log_complete_step_data failed: %s", exc)

        print(f"   Done in {time.time() - start_time:.2f}s; valid={int(valid_mask.sum().item())}/{batch_size}")

    except Exception:
        # Fail loudly: a broken reward computation in a 24-36h training run is
        # cheaper to catch at step 1 than to discover after a day of garbage
        # gradients. Re-raise so the trainer/Ray harness halts cleanly.
        logger.exception("compute_log_prob_qa_reward_mode_aware failed; re-raising")
        raise


# ---------------------------------------------------------------------------
# Reward extraction compatibility for current verl
# ---------------------------------------------------------------------------
def _mode_aware_reward_vector(batch):
    """Return the authoritative scalar PMI rewards, if this is our batch.

    The mode-aware orchestrator writes the reward both as a top-level
    non-tensor field and inside ``extra_info``. Prefer the top-level field and
    never let a stale/placeholder ``rm_scores`` tensor override it.
    """
    batch_size = len(batch)
    non_tensor_batch = batch.non_tensor_batch
    raw_rewards = non_tensor_batch.get("log_prob_rewards")

    if raw_rewards is None:
        raw_extra_info = non_tensor_batch.get("extra_info")
        if raw_extra_info is None:
            return None
        raw_rewards = []
        found_mode_aware_reward = False
        for i in range(batch_size):
            info = raw_extra_info[i] if i < len(raw_extra_info) else {}
            if isinstance(info, dict) and "log_prob_rewards" in info:
                found_mode_aware_reward = True
                raw_rewards.append(info["log_prob_rewards"])
            else:
                raw_rewards.append(0.0)
        if not found_mode_aware_reward:
            return None

    try:
        rewards = torch.as_tensor(raw_rewards, dtype=torch.float32).reshape(-1)
    except Exception as exc:
        raise TypeError("Mode-aware log_prob_rewards must be a numeric batch vector") from exc
    if rewards.numel() != batch_size:
        raise ValueError(
            f"Mode-aware log_prob_rewards length {rewards.numel()} does not match batch size {batch_size}"
        )
    if not torch.isfinite(rewards).all():
        raise ValueError("Mode-aware log_prob_rewards contains NaN or infinite values")
    return rewards


def _response_reward_mask(batch, response_length: int):
    """Return a mask aligned exactly with ``responses``."""
    mask = batch.batch.get("response_mask")
    if mask is None:
        attention_mask = batch.batch.get("attention_mask")
        if attention_mask is None:
            raise KeyError("Reward extraction requires response_mask or attention_mask")
        mask = attention_mask[:, -response_length:]
    elif mask.ndim == 2 and mask.size(1) != response_length:
        if mask.size(1) < response_length:
            raise ValueError(
                f"response_mask width {mask.size(1)} is shorter than response width {response_length}"
            )
        mask = mask[:, -response_length:]

    if mask.ndim != 2 or mask.shape[0] != len(batch) or mask.shape[1] != response_length:
        raise ValueError(f"Reward mask shape {tuple(mask.shape)} does not match responses {(len(batch), response_length)}")
    return mask.to(dtype=torch.bool)


def _build_mode_aware_reward_tensor(batch, rewards):
    """Place each scalar outcome reward on the final valid response token."""
    responses = batch.batch["responses"]
    response_length = responses.size(1)
    response_mask = _response_reward_mask(batch, response_length)
    reward_tensor = torch.zeros_like(responses, dtype=torch.float32)
    response_mask = response_mask.to(device=reward_tensor.device)
    rewards = rewards.to(device=reward_tensor.device)

    for i in range(len(batch)):
        valid_positions = torch.nonzero(response_mask[i], as_tuple=False).flatten()
        if valid_positions.numel() == 0:
            if abs(float(rewards[i].item())) > 1e-12:
                raise ValueError(f"Nonzero reward for row {i} has no valid response token")
            continue
        reward_tensor[i, int(valid_positions[-1].item())] = rewards[i]

    reconstructed = reward_tensor.sum(dim=-1)
    if not torch.allclose(reconstructed, rewards, atol=1e-6, rtol=1e-6):
        raise RuntimeError(
            "Mode-aware reward was not preserved while converting scalar rewards "
            f"to token-level scores: expected={rewards.detach().cpu().tolist()} "
            f"got={reconstructed.detach().cpu().tolist()}"
        )
    return reward_tensor


def _validate_post_kl_reward(batch, kl_ctrl) -> None:
    """Ensure KL reward assembly did not erase the mode-aware reward signal."""
    rewards = _mode_aware_reward_vector(batch)
    if rewards is None:
        return

    scores = batch.batch.get("token_level_scores")
    token_rewards = batch.batch.get("token_level_rewards")
    if scores is None or token_rewards is None:
        raise RuntimeError("Reward assembly did not create token_level_scores and token_level_rewards")
    if not torch.isfinite(scores).all() or not torch.isfinite(token_rewards).all():
        raise FloatingPointError("NaN or infinite value in token-level reward tensors")

    rewards_device = rewards.to(device=scores.device)
    score_sums = scores.sum(dim=-1)
    if not torch.allclose(score_sums, rewards_device, atol=1e-6, rtol=1e-6):
        raise RuntimeError(
            "token_level_scores no longer matches mode-aware log_prob_rewards: "
            f"expected={rewards.detach().cpu().tolist()} got={score_sums.detach().cpu().tolist()}"
        )

    if torch.any(rewards_device.abs() > 1e-12) and not torch.any(token_rewards.abs() > 1e-12):
        raise RuntimeError("KL reward assembly erased a nonzero mode-aware reward signal")

    # The training configuration intentionally uses kl_coef=0.0. Keep this
    # exact check so an accidental nonzero controller cannot silently change
    # the intended scalar reward during a smoke test.
    if abs(float(getattr(kl_ctrl, "value", 0.0))) <= 1e-12:
        reward_sums = token_rewards.sum(dim=-1)
        if not torch.allclose(reward_sums, rewards_device, atol=1e-5, rtol=1e-5):
            raise RuntimeError(
                "With zero KL coefficient, token_level_rewards must equal the mode-aware rewards: "
                f"expected={rewards.detach().cpu().tolist()} got={reward_sums.detach().cpu().tolist()}"
            )


def _is_grpo_estimator(adv_estimator) -> bool:
    name = getattr(adv_estimator, "value", adv_estimator)
    return "grpo" in str(name).lower()


def _validate_grpo_advantage_batch(batch, adv_estimator) -> None:
    """Fail fast when GRPO is configured without valid grouped trajectories."""
    if not _is_grpo_estimator(adv_estimator):
        return

    rewards = batch.batch.get("token_level_rewards")
    advantages = batch.batch.get("advantages")
    response_mask = batch.batch.get("response_mask")
    uids = batch.non_tensor_batch.get("uid")
    if rewards is None or advantages is None or response_mask is None or uids is None:
        raise RuntimeError("GRPO batch is missing token_level_rewards, advantages, response_mask, or uid")
    if len(uids) != rewards.shape[0]:
        raise RuntimeError(f"GRPO uid count {len(uids)} does not match reward batch {rewards.shape[0]}")

    groups = {}
    for uid, score in zip(uids, rewards.sum(dim=-1).detach().cpu().tolist(), strict=True):
        groups.setdefault(str(uid), []).append(float(score))
    singleton_groups = {uid: len(scores) for uid, scores in groups.items() if len(scores) < 2}
    if singleton_groups:
        raise RuntimeError(
            "GRPO requires at least two trajectories per prompt; found singleton groups "
            f"{singleton_groups}"
        )

    varied_group_exists = any(max(scores) - min(scores) > 1e-8 for scores in groups.values())
    valid_advantages = advantages[response_mask.to(dtype=torch.bool)]
    if varied_group_exists and not torch.any(valid_advantages.abs() > 1e-8):
        raise RuntimeError(
            "GRPO produced all-zero advantages despite nonconstant grouped rewards; "
            "the reward-to-advantage path is broken"
        )


def _compat_extract_reward(batch):
    """Convert the authoritative mode-aware scalar PMI reward to token scores.

    ``rm_scores`` is a legacy verl field and may be present as a zero-filled
    placeholder. When ``log_prob_rewards`` exists, it is always authoritative.
    """
    from collections import defaultdict

    mode_aware_rewards = _mode_aware_reward_vector(batch)
    if mode_aware_rewards is not None:
        reward_tensor = _build_mode_aware_reward_tensor(batch, mode_aware_rewards)

        raw_extra_info = batch.non_tensor_batch.get("extra_info")
        info_list = []
        for i in range(len(batch)):
            info = raw_extra_info[i] if raw_extra_info is not None else {}
            info_list.append(info if isinstance(info, dict) else {})

        reward_extra_infos_dict = defaultdict(list)
        all_keys = {"log_prob_rewards"}
        for info in info_list:
            all_keys.update(info.keys())
        for i, reward in enumerate(mode_aware_rewards.detach().cpu().tolist()):
            for key in all_keys:
                if key == "log_prob_rewards":
                    reward_extra_infos_dict[key].append(float(reward))
                else:
                    reward_extra_infos_dict[key].append(info_list[i].get(key))

        return reward_tensor, dict(reward_extra_infos_dict)

    if "rm_scores" in batch.batch:
        from verl.trainer.ppo.reward import extract_reward as _extract_reward

        return _extract_reward(batch)
    raise KeyError("No reward payload found in batch; expected rm_scores or mode-aware log_prob_rewards")


def _compat_compute_reward(batch, reward_fn=None):
    return _compat_extract_reward(batch)


def _ensure_batch_temperature(batch, temperature: float) -> None:
    """Backfill rollout temperature without colliding with actor-update metadata.

    Current `verl` reads `temperature` from the TensorDict during old-log-prob
    computation, but `_update_actor()` also injects `temperature` via
    `batch.meta_info`. Storing it in `batch.batch` creates a duplicate key when
    `DataProto.to_tensordict()` merges tensor fields with `meta_info`.
    """
    batch.meta_info.setdefault("temperature", float(temperature))


def _compat_compute_old_log_prob(self, batch):
    """Compatibility wrapper for verl versions that omit metrics.mfu on log-prob RPCs."""
    from verl import DataProto  # type: ignore[import-not-found]
    from verl.trainer.ppo.ray_trainer import no_padding_2_padding  # type: ignore[import-not-found]
    from verl.utils import tensordict_utils as tu  # type: ignore[import-not-found]
    from verl.workers.utils.padding import left_right_2_no_padding  # type: ignore[import-not-found]

    batch_td = batch.to_tensordict()
    batch_td = left_right_2_no_padding(batch_td)
    calculate_sum_pi_squared = self.config.actor_rollout_ref.actor.get("calculate_sum_pi_squared", False)
    tu.assign_non_tensor(
        batch_td,
        calculate_entropy=True,
        calculate_sum_pi_squared=calculate_sum_pi_squared,
        compute_loss=False,
    )
    output = self.actor_rollout_wg.compute_log_prob(batch_td)

    entropy = tu.get(output, "entropy")
    log_probs = tu.get(output, "log_probs")
    routed_experts = tu.get(output, "routed_experts")
    sum_pi_squared = tu.get(output, "sum_pi_squared") if calculate_sum_pi_squared else None

    metrics = tu.get(output, "metrics") or {}
    old_log_prob_mfu = float(metrics.get("mfu", 0.0))

    entropy = no_padding_2_padding(entropy, batch_td)
    log_probs = no_padding_2_padding(log_probs, batch_td)
    if sum_pi_squared is not None:
        sum_pi_squared = no_padding_2_padding(sum_pi_squared, batch_td)

    result = {"old_log_probs": log_probs.float(), "entropys": entropy.float()}
    if routed_experts is not None:
        result["routed_experts"] = routed_experts
    if sum_pi_squared is not None:
        result["sum_pi_squared"] = sum_pi_squared.float()

    old_log_prob = tu.get_tensordict(result)
    old_log_prob = DataProto.from_tensordict(old_log_prob)
    return old_log_prob, old_log_prob_mfu


def _install_update_actor_compat(self) -> None:
    """Adapt actor updates to current verl's TensorDict contract.

    The current trainer path calls `self._update_actor(batch)` directly. We
    replace that method on the trainer instance so we can avoid DataProto
    key-collisions between tensor fields and `meta_info` before
    `batch.to_tensordict()` runs.
    """
    if getattr(self, "_ig_update_actor_compat_installed", False):
        return

    import types

    from verl import DataProto  # type: ignore[import-not-found]
    from verl.trainer.distillation.losses import is_distillation_enabled  # type: ignore[import-not-found]
    from verl.utils import tensordict_utils as tu  # type: ignore[import-not-found]
    from verl.utils.py_functional import rename_dict  # type: ignore[import-not-found]
    from verl.workers.utils.padding import left_right_2_no_padding  # type: ignore[import-not-found]

    def compat_update_actor(trainer_self, batch):
        if not isinstance(batch, DataProto):
            return trainer_self.actor_rollout_wg.update_actor(batch)

        rollout_config = trainer_self.config.actor_rollout_ref.rollout
        overlap = set(batch.batch.keys()) & set(batch.meta_info.keys())
        for key in overlap:
            batch.meta_info.pop(key, None)
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        if "temperature" not in batch.batch.keys():
            batch.meta_info["temperature"] = rollout_config.temperature
        else:
            batch.meta_info.pop("temperature", None)

        batch_td = batch.to_tensordict()
        batch_td = left_right_2_no_padding(batch_td)

        calculate_entropy = trainer_self.config.actor_rollout_ref.actor.calculate_entropy or (
            trainer_self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
        )
        distillation_use_topk = (
            trainer_self.distillation_config.distillation_loss.loss_settings.use_topk
            if is_distillation_enabled(trainer_self.config.get("distillation"))
            else False
        )
        ppo_mini_batch_size = trainer_self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * trainer_self.config.actor_rollout_ref.rollout.n
        actual_batch_size = int(batch_td.batch_size[0]) if len(batch_td.batch_size) > 0 else ppo_mini_batch_size
        if actual_batch_size > 0 and actual_batch_size % ppo_mini_batch_size != 0:
            ppo_mini_batch_size = actual_batch_size
        ppo_epochs = trainer_self.config.actor_rollout_ref.actor.ppo_epochs
        seed = trainer_self.config.actor_rollout_ref.actor.data_loader_seed
        shuffle = trainer_self.config.actor_rollout_ref.actor.shuffle
        tu.assign_non_tensor(
            batch_td,
            calculate_entropy=calculate_entropy,
            distillation_use_topk=distillation_use_topk,
            global_batch_size=ppo_mini_batch_size,
            mini_batch_size=ppo_mini_batch_size,
            epochs=ppo_epochs,
            seed=seed,
            dataloader_kwargs={"shuffle": shuffle},
            compute_loss=True,
        )

        actor_output = trainer_self.actor_rollout_wg.update_actor(batch_td)
        actor_output = tu.get(actor_output, "metrics")
        actor_output = rename_dict(actor_output, "actor/")
        if "actor/mfu" in actor_output:
            actor_output["perf/mfu/actor"] = actor_output.pop("actor/mfu")
        actor_output = DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})
        return actor_output

    self._update_actor = types.MethodType(compat_update_actor, self)
    self._ig_update_actor_compat_installed = True


def _compat_get_gen_batch(self, batch):
    """Keep the trainset `mode` column alive through generation."""
    reward_keys = set({"data_source", "reward_model", "extra_info", "uid", "mode"}) & batch.non_tensor_batch.keys()
    gen_batch = batch.pop(
        batch_keys=[],
        non_tensor_batch_keys=list(set(batch.non_tensor_batch.keys()) - reward_keys),
    )
    gen_batch.non_tensor_batch.update(batch.non_tensor_batch)
    return gen_batch


def _install_agent_loop_chunking() -> None:
    try:
        from verl import DataProto  # type: ignore[import-not-found]
        from verl.experimental.agent_loop.agent_loop import AgentLoopManager  # type: ignore[import-not-found]
    except ImportError:
        return

    original = getattr(
        AgentLoopManager,
        "_ig_original_generate_sequences",
        AgentLoopManager.generate_sequences,
    )
    AgentLoopManager._ig_original_generate_sequences = original

    if getattr(AgentLoopManager.generate_sequences, "_ig_chunking_installed", False):
        return

    def patched_generate_sequences(self, prompts: DataProto) -> DataProto:
        configured = int(os.environ.get("IG_AGENT_LOOP_MAX_BATCH", "0") or "0")
        if configured <= 0:
            return original(self, prompts)

        batch_size = 0
        try:
            batch_size = int(len(prompts))
        except Exception:
            try:
                if prompts.batch is not None and len(prompts.batch.batch_size) > 0:
                    batch_size = int(prompts.batch.batch_size[0])
            except Exception:
                batch_size = 0

        if batch_size <= configured or batch_size <= 1:
            return original(self, prompts)

        num_chunks = max(1, math.ceil(batch_size / configured))
        logger.info(
            "Chunking agent-loop generation batch: batch_size=%s max_batch=%s num_chunks=%s",
            batch_size,
            configured,
            num_chunks,
        )
        outputs = []
        merged_timing = {}
        for chunk in prompts.chunk(num_chunks):
            chunk_output = original(self, chunk)
            chunk_timing = dict(chunk_output.meta_info.pop("timing", {}) or {})
            for key, value in chunk_timing.items():
                merged_timing[key] = merged_timing.get(key, 0.0) + value
            outputs.append(chunk_output)

        output = DataProto.concat(outputs)
        output.meta_info = {"timing": merged_timing, **outputs[0].meta_info}
        return output

    patched_generate_sequences._ig_chunking_installed = True
    AgentLoopManager.generate_sequences = patched_generate_sequences


# ---------------------------------------------------------------------------
# Monkey-patch entry point
# ---------------------------------------------------------------------------
def patch_compute_kl_related_metrics_with_modes() -> None:
    """Install the mode-aware orchestrator into RayDAPOTrainer.

    Replaces both:
      (a) `trainer_patch.fetch_responses_batch` — defensive in case IG-side code
          still calls it directly with the legacy 2-arg signature, so verify rows
          do not silently fall back to the clarify path.
      (b) `RayDAPOTrainer.compute_kl_related_metrics` — wires our mode-aware
          orchestrator in front of IG's original (we DO NOT call IG's `compute_log_prob_qa_reward`).
    """
    try:
        import trainer_patch  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError(
            "The external reward/trainer_patch.py module is not importable. "
            "Set PYTHONPATH to include it before running scripts/03_train_query_generator.sh."
        ) from e

    # Defensive override of the legacy fetcher (in case anything still calls it).
    trainer_patch.fetch_responses_batch = fetch_responses_batch_mode_aware  # type: ignore[assignment]

    # Patch the vendored IG DAPO trainer against the current verl reward helpers.
    import verl_recipe.dapo_ray_trainer as dapo_module  # type: ignore[import-not-found]

    dapo_module.extract_reward = _compat_extract_reward
    dapo_module.compute_reward = _compat_compute_reward

    # Validate the two native verl transitions that occur after our extractor:
    # scalar score -> KL-adjusted reward -> GRPO advantage. Without these checks
    # a training run can report a nonzero custom reward while optimizing only
    # the entropy term for thousands of steps.
    if not getattr(dapo_module, "_ig_reward_kl_validation_installed", False):
        native_apply_kl_penalty = dapo_module.apply_kl_penalty

        def validated_apply_kl_penalty(data, kl_ctrl, kl_penalty="kl"):
            data, kl_metrics = native_apply_kl_penalty(data, kl_ctrl=kl_ctrl, kl_penalty=kl_penalty)
            _validate_post_kl_reward(data, kl_ctrl)
            return data, kl_metrics

        dapo_module.apply_kl_penalty = validated_apply_kl_penalty
        dapo_module._ig_reward_kl_validation_installed = True

    if not getattr(dapo_module, "_ig_reward_advantage_validation_installed", False):
        native_compute_advantage = dapo_module.compute_advantage

        def validated_compute_advantage(data, *args, **kwargs):
            result = native_compute_advantage(data, *args, **kwargs)
            adv_estimator = kwargs.get("adv_estimator")
            if adv_estimator is None and len(args) >= 1:
                adv_estimator = args[0]
            _validate_grpo_advantage_batch(result, adv_estimator)
            return result

        dapo_module.compute_advantage = validated_compute_advantage
        dapo_module._ig_reward_advantage_validation_installed = True

    _install_agent_loop_chunking()
    RayDAPOTrainer = dapo_module.RayDAPOTrainer
    RayDAPOTrainer._compute_old_log_prob = _compat_compute_old_log_prob
    RayDAPOTrainer._get_gen_batch = _compat_get_gen_batch
    def patched(self, batch, metrics, timing_raw):
        _install_update_actor_compat(self)
        # Our mode-aware orchestrator (replaces IG's compute_log_prob_qa_reward).
        compute_log_prob_qa_reward_mode_aware(batch, self.tokenizer, self.actor_rollout_wg, metrics, timing_raw)

        from verl.trainer.ppo.core_algos import agg_loss  # type: ignore[import-not-found]
        from verl.trainer.ppo.ray_trainer import compute_response_mask  # type: ignore[import-not-found]
        from verl.utils.profiler import marked_timer  # type: ignore[import-not-found]

        _ensure_batch_temperature(batch, self.config.actor_rollout_ref.rollout.temperature)
        batch.batch["response_mask"] = compute_response_mask(batch)

        with marked_timer("old_log_prob", timing_raw, "blue"):
            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
            entropys = old_log_prob.batch["entropys"]
            response_masks = batch.batch["response_mask"]
            loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
            entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
            metrics.update(
                {
                    "actor/entropy": entropy_agg.detach().item(),
                    "actor/old_log_prob_mfu": old_log_prob_mfu,
                }
            )
            old_log_prob.batch.pop("entropys")
            batch = batch.union(old_log_prob)

        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, "olive"):
                ref_log_prob = self._compute_ref_log_prob(batch)
                batch = batch.union(ref_log_prob)

        return batch

    RayDAPOTrainer.compute_kl_related_metrics = patched
    logger.info("Patched RayDAPOTrainer with mode-aware IG reward orchestrator.")
    print("Patched RayDAPOTrainer.compute_kl_related_metrics → mode-aware orchestrator")
