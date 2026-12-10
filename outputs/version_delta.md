# Version delta — current model vs earlier revision

*Base `4a78703` · current `main` · 2026 Weeks 1–12 · 179 games aligned by `game_id`.*

Training windows are identical on both sides (`gameday < slate date`), so
this isolates model changes from the backtest-alignment fix. For error
metrics a negative Δ means the current model is better.

**Summary:** none of the 6 tested metrics moved beyond noise.

| Metric | Before | After | Δ | 95% CI | p | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Margin MAE | 9.307 | 9.285 | -0.022 | [-0.060, +0.016] | 0.266 | no detectable change |
| Total MAE | 10.455 | 10.455 | +0.000 | [+0.000, +0.000] | 1.000 | unchanged |
| Score MAE | 7.254 | 7.246 | -0.008 | [-0.021, +0.006] | 0.260 | no detectable change |
| Winner accuracy | 69.7% | 69.1% | -0.56 pp | — | 1.000 | no detectable change |
| Brier (win prob) | 21.0% | 21.0% | -0.03 pp | [-0.001, +0.000] | 0.274 | no detectable change |
| Log loss (win prob) | 61.0% | 60.9% | -0.07 pp | [-0.002, +0.001] | 0.284 | no detectable change |
| 80% interval coverage (home) | 86.6% | 88.8% | +2.23 pp | — | — | further from 80% |

## Betting diagnostics

- ATS win rate: 52.3% → 53.5% (n = 172/172). pushes after/before: 7/7.
- ATS ROI (before): -0.1% [-14.5%, 14.3%] over 172 bets.
- ATS ROI (after): 2.1% [-12.3%, 15.4%] over 172 bets.

## What a delta does and does not prove

- **It does** isolate the model change: same games, same training windows,
  same evaluation code on both sides.
- **It does not** prove the change generalises. One season is a small
  sample; a 0.05-point MAE move can be smaller than the seed-to-seed
  variation of the bootstrap. Re-run on 2021–2025 before believing a small win.
- **It does not** capture harness improvements. The Tier-1 release mostly
  changed *measurement* (honest fallback labels, paired intervals,
  bootstrap score ranges), which by construction cannot appear as a
  prediction delta.
