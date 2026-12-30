# Keel: running report

Results log for cross-session decoding on FALCON H1. Newest entry at the bottom.
Each entry gives the command and commit, so the numbers can be reproduced.

All $R^2$ values are variance-weighted across the 7 velocity dims, computed per
session on scored bins (`eval_mask`), then averaged across sessions. This is the
FALCON metric.

## Summary

| Model | Held-in minival $R^2$ | Held-out zero-shot $R^2$ | Gap |
|---|---|---|---|
| Ridge / Wiener filter, 20 lags | 0.324 | -0.016 | 0.340 |

---

## 2026-12-30: Phase 0, data inspection

Command: `python scripts/inspect_h1.py` (commit `52e1142`)

**Data**

| Split | Sessions | Files | Length per file | Role |
|---|---|---|---|---|
| `held-in-calib` | S0–S5 | 13 | 2.2–4.1 min | training |
| `held-in-minival` | S0–S5 | 13 | 0.5–0.6 min | validation |
| `held-out-calib` | S6–S12 | 14 | 0.8–0.9 min | few-shot calibration, zero-shot scoring |

- 176 channels, 7 velocity dims, 20 ms bins.
- One silent channel in every file.
- 94–99% of bins are scored.
- Label std is about 0.001 for dims 0–2 and 0.003–0.006 for dims 3–6, so the
  variance-weighted metric is dominated by dims 3–6.

**First look at drift**

Per-channel mean firing rate of each session compared with S0 (`held-in-calib`).

| Session | Split | Mean abs. diff (Hz) | Correlation with S0 |
|---|---|---|---|
| S0 | held-in-minival | 1.03 | 0.995 |
| S1 | held-in-calib | 5.71 | 0.740 |
| S2 | held-in-calib | 5.94 | 0.760 |
| S3 | held-in-calib | 7.49 | 0.748 |
| S4 | held-in-calib | 6.35 | 0.754 |
| S5 | held-in-calib | 6.95 | 0.747 |
| S6 | held-out-calib | 7.25 | 0.708 |
| S7 | held-out-calib | 7.03 | 0.715 |
| S8 | held-out-calib | 7.02 | 0.627 |
| S9 | held-out-calib | 7.50 | 0.625 |
| S10 | held-out-calib | 7.27 | 0.619 |
| S11 | held-out-calib | 7.25 | 0.649 |
| S12 | held-out-calib | 9.27 | 0.480 |

- Same-day noise floor is 0.995 (S0 calib vs S0 minival).
- Most of the change appears between any two days (0.74 by S1), with a slower
  decline across the held-out days (0.48 by S12).
- Mean firing rate is about 13 Hz, so a 6–7 Hz shift per channel is large.

---

## 2026-12-30: Phase 1, ridge / Wiener filter baseline

Command: `python scripts/ridge_baseline.py` (commit `33ffb9c`)

**Setup**

- Features: raw spike counts for the current bin and the 19 before it
  (20 lags = 400 ms), 176 × 20 = 3,520 features. Causal.
- Model: ridge regression, closed form, bias not penalised.
- Train on `held-in-calib` (13 recordings). Pick `alpha` on `held-in-minival`.
- Held-out sessions are scored with no adaptation (zero-shot).

**Alpha sweep**

| `alpha` | Held-in minival $R^2$ |
|---|---|
| 1e1 | 0.324 |
| 1e2 | 0.324 (selected) |
| 1e3 | 0.324 |
| 1e4 | 0.318 |
| 1e5 | 0.271 |

**Results**

| Held-in session | $R^2$ | Held-out session | $R^2$ |
|---|---|---|---|
| S0 | 0.401 | S6 | 0.131 |
| S1 | 0.341 | S7 | -0.004 |
| S2 | 0.354 | S8 | 0.036 |
| S3 | 0.256 | S9 | -0.193 |
| S4 | 0.323 | S10 | -0.098 |
| S5 | 0.270 | S11 | 0.053 |
| | | S12 | -0.035 |
| **Mean** | **0.324** | **Mean** | **-0.016** |

Drift gap (held-in minus held-out): **0.340**

**Reading**

- Zero-shot $R^2$ is about zero: on later days the frozen linear decoder is no
  better than predicting the mean velocity. This is the gap the rest of Keel
  has to close.
- S6, the first held-out day, keeps the most signal (0.131). After that the
  scores are noisy around zero and are not monotonic in time; S9 is the worst
  at -0.193, not S12.
- Held-in performance is modest (0.324), so there is headroom on the days the
  model trained on as well.
- The sweep is flat from 1e1 to 1e3, so regularisation is not the limiting
  factor at this feature size.

**Next**

- Few-shot ridge: refit or adapt on `held-out-calib` to see how much 1.6 min of
  calibration per day recovers.
- GRU baseline, then GRU with per-session read-in layers.
