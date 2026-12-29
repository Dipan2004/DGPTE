# Training Failure Recovery

## Purpose
What the trainer and the operator do for each kind of failure.

| Failure | Detection | Automatic response | Operator action |
|---|---|---|---|
| Non-finite gradients (fp16 overflow) | GradScaler finds inf/NaN | Step skipped; scale halved; event logged | None unless > 1% of steps skip |
| Loss spike | Loss > 3x running mean of last 100 steps | Log event | Inspect if repeated |
| Divergence | 3 spikes within 100 steps, or NaN loss after a successful scaler step | Stop; roll back to last verified checkpoint; halve LR; resume; log | Record in experiment record; a run needing > 2 rollbacks is reported as unstable at that LR |
| Session ends (12 h limit or disconnect) | — | Watchdog saves 20 minutes before the limit; SIGTERM handler saves | Restart notebook; `--resume auto` |
| Out of memory | CUDA OOM | Exit with message | Halve micro-batch, double accumulation (same global batch); or enable activation checkpointing |
| Corrupt checkpoint | Manifest hash mismatch | Fall back to previous step | None |
| Lost local disk | No local run dir | Pull from mirror | Verify mirror upload succeeded earlier |
| Data shard mismatch | Manifest hash differs from config | Refuse to start | Fix dataset version |
| Slower than estimated | tokens/s below low estimate | — | Re-plan arms (drop Tier 2) |

## Rollback rules
- Roll back only to a checkpoint whose manifest verifies.
- After a rollback the data position resumes from that checkpoint (the same windows are seen again by the same model state; this is the only time data repeats, and it is logged).
- LR halving after divergence changes the schedule; the event is part of the result.

## What is never done silently
Changing LR, batch size, data or model mid-run without an event in `logs/events.log` and the experiment record.
