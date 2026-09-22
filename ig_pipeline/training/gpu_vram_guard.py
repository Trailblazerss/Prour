"""Dynamic VRAM ballast for keeping a GPU near a target usage.

The guard allocates a pool of ``uint8`` tensors on a single visible CUDA
device. It keeps the *total* used memory near a requested target while always
preserving a safety floor for the training job that shares the GPU.

The safety policy is intentionally conservative:

- The guard keeps an extra transient headroom beyond the base safety floor so
  it does not refill the GPU all the way up to the edge of the next training
  spike.
- It releases ballast immediately when the trainer grows and only refills once
  usage has been stable for a short cooldown window.

That makes the ballast useful for crowding out opportunistic allocations while
reducing the chance that the ballast itself starves the trainer.
"""

from __future__ import annotations

import argparse
import gc
import signal
import time
from dataclasses import dataclass
from typing import Callable

import torch

_MIB = 1024 * 1024


@dataclass
class _Chunk:
    size_bytes: int
    tensor: torch.Tensor


def _mib(value: int) -> int:
    return value // _MIB


def compute_desired_hold_bytes(
    *,
    total_bytes: int,
    trainer_used_bytes: int,
    target_total_bytes: int,
    safety_free_bytes: int,
    extra_free_bytes: int = 0,
) -> int:
    """Return how many bytes of ballast the guard should hold right now.

    The hold target is derived from the trainer's non-ballast usage, not from
    the current total used memory. That keeps the ballast from chasing its own
    footprint and lets it settle at a stable level.
    """
    trainer_used_bytes = max(trainer_used_bytes, 0)
    target_hold_bytes = max(target_total_bytes - trainer_used_bytes, 0)
    safe_hold_bytes = max(
        total_bytes - trainer_used_bytes - safety_free_bytes - extra_free_bytes,
        0,
    )
    return min(target_hold_bytes, safe_hold_bytes)


def compute_effective_safety_free_bytes(
    *,
    base_safety_free_bytes: int,
    recent_used_growth_bytes: int,
    growth_multiplier: float = 2.0,
) -> int:
    """Return the reserve to keep free for the trainer.

    ``base_safety_free_bytes`` is the floor we always preserve. If the trainer's
    used memory is growing quickly, we widen the reserve so the ballast reacts
    sooner on the next loop.

    Set ``growth_multiplier`` to ``0`` to disable this adaptive widening and
    keep the reserve fixed at ``base_safety_free_bytes``.
    """
    if growth_multiplier <= 0:
        return base_safety_free_bytes
    growth_reserve_bytes = int(max(recent_used_growth_bytes, 0) * growth_multiplier)
    return max(base_safety_free_bytes, growth_reserve_bytes)


def should_refill(
    *,
    now: float,
    last_growth_at: float | None,
    refill_cooldown_seconds: float,
) -> bool:
    """Return whether the ballast may refill after the latest growth event."""
    if last_growth_at is None:
        return True
    return (now - last_growth_at) >= refill_cooldown_seconds


def _release_chunks(
    held: list[_Chunk],
    *,
    target_bytes: int,
    on_status: Callable[[], None],
) -> int:
    released = 0
    held_bytes = sum(chunk.size_bytes for chunk in held)
    while held and held_bytes > target_bytes:
        chunk = held.pop()
        released += chunk.size_bytes
        held_bytes -= chunk.size_bytes
        del chunk.tensor
    if released:
        gc.collect()
        torch.cuda.empty_cache()
        on_status()
    return released


def _allocate_chunks(
    held: list[_Chunk],
    *,
    device: torch.device,
    target_bytes: int,
    chunk_bytes: int,
    safety_free_bytes: int,
    on_status: Callable[[], None],
) -> int:
    allocated = 0
    held_bytes = sum(chunk.size_bytes for chunk in held)
    while held_bytes < target_bytes:
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes <= safety_free_bytes:
            break
        remaining = target_bytes - held_bytes
        alloc_bytes = min(chunk_bytes, remaining, free_bytes - safety_free_bytes)
        if alloc_bytes < 1 * _MIB:
            break
        try:
            held.append(_Chunk(alloc_bytes, torch.empty(alloc_bytes, dtype=torch.uint8, device=device)))
            allocated += alloc_bytes
            held_bytes += alloc_bytes
            on_status()
        except torch.cuda.OutOfMemoryError:
            if chunk_bytes <= 1 * _MIB:
                break
            gc.collect()
            torch.cuda.empty_cache()
            chunk_bytes = max(chunk_bytes // 2, 1 * _MIB)
    return allocated


def run_guard(
    *,
    device_index: int,
    target_total_mib: int,
    safety_free_mib: int,
    extra_free_mib: int,
    growth_safety_multiplier: float,
    chunk_mib: int,
    poll_seconds: float,
    refill_cooldown_seconds: float,
    growth_reset_mib: int,
    wait_until_used_mib: int,
    idle_release_mib: int,
    label: str,
) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")

    torch.cuda.set_device(device_index)
    device = torch.device(f"cuda:{device_index}")

    target_total_bytes = target_total_mib * _MIB
    safety_free_bytes = safety_free_mib * _MIB
    extra_free_bytes = extra_free_mib * _MIB
    chunk_bytes = max(chunk_mib, 1) * _MIB
    growth_reset_bytes = max(growth_reset_mib, 0) * _MIB
    wait_until_used_bytes = max(wait_until_used_mib, 0) * _MIB
    idle_release_bytes = max(idle_release_mib, 0) * _MIB
    held: list[_Chunk] = []
    stop = False
    last_report = 0.0
    last_trainer_used_bytes: int | None = None
    last_growth_at: float | None = None
    started = wait_until_used_bytes <= 0

    def report() -> None:
        nonlocal last_report
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        used_bytes = max(total_bytes - free_bytes, 0)
        held_bytes = sum(chunk.size_bytes for chunk in held)
        trainer_used_bytes = max(used_bytes - held_bytes, 0)
        recent_growth_bytes = (
            0 if last_trainer_used_bytes is None else max(trainer_used_bytes - last_trainer_used_bytes, 0)
        )
        effective_safety_free_bytes = compute_effective_safety_free_bytes(
            base_safety_free_bytes=safety_free_bytes,
            recent_used_growth_bytes=recent_growth_bytes,
            growth_multiplier=growth_safety_multiplier,
        )
        desired_bytes = compute_desired_hold_bytes(
            total_bytes=total_bytes,
            trainer_used_bytes=trainer_used_bytes,
            target_total_bytes=target_total_bytes,
            safety_free_bytes=effective_safety_free_bytes,
            extra_free_bytes=extra_free_bytes,
        )
        now = time.monotonic()
        if now - last_report < 5.0 and held_bytes == desired_bytes:
            return
        last_report = now
        state = "active" if started else "waiting"
        print(
            f"[{label}] state={state} total={_mib(total_bytes)} MiB free={_mib(free_bytes)} MiB "
            f"used={_mib(used_bytes)} MiB trainer_used={_mib(trainer_used_bytes)} MiB "
            f"held={_mib(held_bytes)} MiB "
            f"target_hold={_mib(desired_bytes)} MiB target_total={target_total_mib} MiB "
            f"safety_free={_mib(effective_safety_free_bytes)} MiB base_safety={safety_free_mib} MiB "
            f"extra_free={extra_free_mib} MiB "
            f"start_after={wait_until_used_mib} MiB idle_release={idle_release_mib} MiB",
            flush=True,
        )

    def stop_handler(_sig: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)

    report()
    while not stop:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        used_bytes = max(total_bytes - free_bytes, 0)
        held_bytes = sum(chunk.size_bytes for chunk in held)
        trainer_used_bytes = max(used_bytes - held_bytes, 0)
        now = time.monotonic()
        if last_trainer_used_bytes is not None and trainer_used_bytes >= last_trainer_used_bytes + growth_reset_bytes:
            last_growth_at = now
        if not started and trainer_used_bytes < wait_until_used_bytes:
            last_trainer_used_bytes = trainer_used_bytes
            report()
            time.sleep(poll_seconds)
            continue
        if started and held and trainer_used_bytes < idle_release_bytes:
            _release_chunks(held, target_bytes=0, on_status=report)
            started = False
            last_trainer_used_bytes = trainer_used_bytes
            last_growth_at = None
            time.sleep(poll_seconds)
            continue
        started = True
        recent_growth_bytes = (
            0 if last_trainer_used_bytes is None else max(trainer_used_bytes - last_trainer_used_bytes, 0)
        )
        effective_safety_free_bytes = compute_effective_safety_free_bytes(
            base_safety_free_bytes=safety_free_bytes,
            recent_used_growth_bytes=recent_growth_bytes,
            growth_multiplier=growth_safety_multiplier,
        )
        desired_bytes = compute_desired_hold_bytes(
            total_bytes=total_bytes,
            trainer_used_bytes=trainer_used_bytes,
            target_total_bytes=target_total_bytes,
            safety_free_bytes=effective_safety_free_bytes,
        )
        last_trainer_used_bytes = trainer_used_bytes
        held_bytes = sum(chunk.size_bytes for chunk in held)
        may_refill = should_refill(
            now=now,
            last_growth_at=last_growth_at,
            refill_cooldown_seconds=refill_cooldown_seconds,
        )

        if held_bytes > desired_bytes:
            _release_chunks(held, target_bytes=desired_bytes, on_status=report)
        elif held_bytes < desired_bytes and may_refill:
            _allocate_chunks(
                held,
                device=device,
                target_bytes=desired_bytes,
                chunk_bytes=chunk_bytes,
                safety_free_bytes=safety_free_bytes,
                on_status=report,
            )
        else:
            report()
            time.sleep(poll_seconds)
            continue

        time.sleep(poll_seconds)

    _release_chunks(held, target_bytes=0, on_status=report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hold GPU VRAM near a target without starving the trainer")
    parser.add_argument("--device-index", type=int, default=0, help="CUDA device index visible to this process")
    parser.add_argument("--target-total-mib", type=int, default=71680, help="Desired total used VRAM in MiB")
    parser.add_argument("--safety-free-mib", type=int, default=16384, help="Minimum free VRAM to preserve in MiB")
    parser.add_argument(
        "--extra-free-mib",
        type=int,
        default=8192,
        help="Additional transient headroom to keep free beyond the base safety floor",
    )
    parser.add_argument("--chunk-mib", type=int, default=32, help="Allocation chunk size in MiB")
    parser.add_argument("--poll-seconds", type=float, default=0.25, help="How often to re-evaluate the target")
    parser.add_argument(
        "--refill-cooldown-seconds",
        type=float,
        default=2.0,
        help="Minimum time after a growth event before the ballast refills",
    )
    parser.add_argument(
        "--growth-reset-mib",
        type=int,
        default=1024,
        help="Treat a usage increase of at least this many MiB as a real growth event",
    )
    parser.add_argument(
        "--growth-safety-multiplier",
        type=float,
        default=2.0,
        help="How strongly to widen the free-memory safety reserve when usage grows; set to 0 to disable",
    )
    parser.add_argument(
        "--wait-until-used-mib",
        type=int,
        default=0,
        help="Do not start filling until the trainer is already using at least this much VRAM",
    )
    parser.add_argument(
        "--idle-release-mib",
        type=int,
        default=8192,
        help="Release ballast and re-arm waiting if used VRAM drops below this level",
    )
    parser.add_argument("--label", default="gpu_vram_guard", help="Prefix for status lines")
    args = parser.parse_args()
    run_guard(
        device_index=args.device_index,
        target_total_mib=args.target_total_mib,
        safety_free_mib=args.safety_free_mib,
        extra_free_mib=args.extra_free_mib,
        growth_safety_multiplier=args.growth_safety_multiplier,
        chunk_mib=args.chunk_mib,
        poll_seconds=args.poll_seconds,
        refill_cooldown_seconds=args.refill_cooldown_seconds,
        growth_reset_mib=args.growth_reset_mib,
        wait_until_used_mib=args.wait_until_used_mib,
        idle_release_mib=args.idle_release_mib,
        label=args.label,
    )


if __name__ == "__main__":
    main()
