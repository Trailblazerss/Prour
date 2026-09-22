"""Convert a list of per-tool sum-logprobs into a softmax distribution.

The Decomposer scores each tool's name as a continuation under each candidate goal,
yielding N_tools sum-logprob scores. We softmax across tools to get a per-goal action
distribution, which BALD then operates on.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence


def softmax_from_logprobs(logprobs: Sequence[float]) -> List[float]:
    """Numerically-stable softmax of a logprob vector."""
    if not logprobs:
        return []
    m = max(logprobs)
    exps = [math.exp(lp - m) for lp in logprobs]
    z = sum(exps)
    if z == 0.0:
        n = len(logprobs)
        return [1.0 / n] * n
    return [e / z for e in exps]


def distribution_over_tools(tool_names: Sequence[str], logprobs: Sequence[float]) -> Dict[str, float]:
    """Pair tool names with softmax probabilities; result sums to 1."""
    if len(tool_names) != len(logprobs):
        raise ValueError(f"tool_names ({len(tool_names)}) and logprobs ({len(logprobs)}) length mismatch")
    probs = softmax_from_logprobs(list(logprobs))
    return dict(zip(tool_names, probs))  # noqa: B905 — strict=True is Py3.10+


def entropy(probs: Iterable[float]) -> float:
    """Shannon entropy in nats. Treats 0-probability terms as 0 contribution."""
    h = 0.0
    for p in probs:
        if p > 0.0:
            h -= p * math.log(p)
    return h


def mean_distribution(dists: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Pointwise average of per-goal distributions (assumes identical key sets)."""
    if not dists:
        return {}
    keys = list(dists[0].keys())
    n = len(dists)
    out: Dict[str, float] = {k: 0.0 for k in keys}
    for d in dists:
        for k in keys:
            out[k] += d.get(k, 0.0)
    for k in keys:
        out[k] /= n
    return out


def bald_au_eu(per_goal_dists: Sequence[Dict[str, float]]) -> tuple[float, float, Dict[str, float]]:
    """Compute BALD decomposition: (AU, EU, marginal_distribution).

    - EU = mean_k H[π(·|h, g_k)]                  (residual entropy per goal)
    - H_total = H[mean_k π(·|h, g_k)]              (entropy of marginal distribution)
    - AU = max(0, H_total - EU)                    (mutual information; clamp to handle FP noise)
    """
    if not per_goal_dists:
        return 0.0, 0.0, {}
    eu = sum(entropy(d.values()) for d in per_goal_dists) / len(per_goal_dists)
    marginal = mean_distribution(per_goal_dists)
    h_total = entropy(marginal.values())
    au = max(0.0, h_total - eu)
    return au, eu, marginal
