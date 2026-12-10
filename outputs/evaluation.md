# Evaluation — paired, out-of-sample

*Generated 2026-12-02 19:11. Bootstrap intervals resample games, so paired predictions keep their dependence.*

**How to read this:** a negative Δ for MAE/Brier means the first model is better. A result is only called detectable when the 95% interval excludes zero and the paired test agrees. Everything else is noise.

## 2026 (179 games)

| Model | n | Winner acc. | Margin MAE | Total MAE | Score MAE | Brier | Log loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Market closing line | 179 | 68.5% | 9.31 | 10.46 | 7.26 | 0.210 | 0.609 |
| Pure stats ridge | 179 | 68.5% | 9.72 | 12.09 | 7.81 | 0.209 | 0.606 |
| Hybrid market+stats | 179 | 69.1% | 9.29 | 10.46 | 7.25 | 0.210 | 0.609 |

### Paired comparisons

| Comparison | Metric | Δ (A−B) | 95% CI | p | Verdict |
| :--- | :--- | ---: | ---: | ---: | :--- |
| hybrid vs market | margin MAE | -0.025 | [-0.136, +0.088] | 0.664 | no detectable difference |
| hybrid vs market | total MAE | +0.000 | [+0.000, +0.000] | 1.000 | identical by design |
| hybrid vs market | score MAE | -0.014 | [-0.055, +0.028] | 0.501 | no detectable difference |
| hybrid vs market | winner accuracy (pp) | +0.562 | — | 1.000 | no detectable difference |
| hybrid vs market | Brier | -0.000 | [-0.003, +0.002] | 0.745 | no detectable difference |
| hybrid vs pure | margin MAE | -0.436 | [-1.014, +0.143] | 0.149 | no detectable difference |
| hybrid vs pure | total MAE | -1.637 | [-2.387, -0.879] | 0.000 | detectable |
| hybrid vs pure | score MAE | -0.569 | [-0.903, -0.230] | 0.001 | detectable |
| hybrid vs pure | winner accuracy (pp) | +0.562 | — | 1.000 | no detectable difference |
| hybrid vs pure | Brier | +0.001 | [-0.016, +0.018] | 0.897 | no detectable difference |
| pure vs market | margin MAE | +0.411 | [-0.231, +1.054] | 0.214 | no detectable difference |
| pure vs market | total MAE | +1.637 | [+0.879, +2.387] | 0.000 | detectable |
| pure vs market | score MAE | +0.555 | [+0.201, +0.905] | 0.001 | detectable |
| pure vs market | winner accuracy (pp) | +0.000 | — | 1.000 | no detectable difference |
| pure vs market | Brier | -0.001 | [-0.020, +0.017] | 0.870 | no detectable difference |

### Betting diagnostics (flat 1-unit bets at −110)

| Strategy | n | W–L–P | Win rate (95% CI) | ROI (95% CI) |
| :--- | ---: | ---: | ---: | ---: |
| ATS — every lean | 172 | 92–80–7 | 53.5% [46.0%, 60.8%] | 2.1% [-12.3%, 16.5%] |
| ATS — plays only (edge ≥ 1) | 34 | 21–13–0 | 61.8% [45.0%, 76.1%] | 17.9% [-15.8%, 46.0%] |

**ATS by model edge:**

| Min |edge| | n | W–L–P | Win rate (95% CI) | ROI (95% CI) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 172 | 92–80–7 | 53.5% [46.0%, 60.8%] | 2.1% [-12.3%, 16.5%] |
| 0.5 | 100 | 56–44–1 | 56.0% [46.2%, 65.3%] | 6.9% [-10.3%, 24.1%] |
| 1 | 34 | 21–13–0 | 61.8% [45.0%, 76.1%] | 17.9% [-15.8%, 46.0%] |
| 1.5 | 11 | 8–3–0 | 72.7% [43.4%, 90.3%] | 38.8% [-13.2%, 90.9%] |
| 2 | 3 | 2–1–0 | 66.7% [20.8%, 93.9%] | 27.3% [-100.0%, 90.9%] |

### Calibration

| Probability | Bin | n | Predicted | Actual | 95% CI |
| :--- | :--- | ---: | ---: | ---: | :--- |
| blend | (0.125, 0.25] | 6 | 21.4% | 16.7% | [3.0%, 56.4%] |
| blend | (0.25, 0.375] | 28 | 32.8% | 21.4% | [10.2%, 39.5%] |
| blend | (0.375, 0.5] | 37 | 42.4% | 35.1% | [21.8%, 51.2%] |
| blend | (0.5, 0.625] | 45 | 57.7% | 55.6% | [41.2%, 69.1%] |
| blend | (0.625, 0.75] | 37 | 68.7% | 73.0% | [57.0%, 84.6%] |
| blend | (0.75, 0.875] | 23 | 80.0% | 73.9% | [53.5%, 87.5%] |
| blend | (0.875, 1.0] | 2 | 89.8% | 100.0% | [34.2%, 100.0%] |
| model | (0.125, 0.25] | 5 | 21.8% | 20.0% | [3.6%, 62.4%] |
| model | (0.25, 0.375] | 29 | 33.3% | 27.6% | [14.7%, 45.7%] |
| model | (0.375, 0.5] | 36 | 42.2% | 27.8% | [15.8%, 44.0%] |
| model | (0.5, 0.625] | 50 | 57.7% | 58.0% | [44.2%, 70.6%] |
| model | (0.625, 0.75] | 38 | 69.0% | 73.7% | [58.0%, 85.0%] |
| model | (0.75, 0.875] | 19 | 80.8% | 73.7% | [51.2%, 88.2%] |
| model | (0.875, 1.0] | 1 | 90.9% | 100.0% | [20.7%, 100.0%] |
| market | (0.125, 0.25] | 6 | 19.7% | 16.7% | [3.0%, 56.4%] |
| market | (0.25, 0.375] | 29 | 31.8% | 24.1% | [12.2%, 42.1%] |
| market | (0.375, 0.5] | 36 | 42.8% | 33.3% | [20.2%, 49.7%] |
| market | (0.5, 0.625] | 39 | 57.2% | 56.4% | [41.0%, 70.7%] |
| market | (0.625, 0.75] | 40 | 68.7% | 70.0% | [54.6%, 81.9%] |
| market | (0.75, 0.875] | 25 | 80.2% | 72.0% | [52.4%, 85.7%] |
| market | (0.875, 1.0] | 3 | 89.5% | 100.0% | [43.9%, 100.0%] |

### Model edge over the market

Mean absolute edge **0.65 pts** (median 0.56, p90 1.40). 19.0% of games have an edge above 1 point; 1.7% above 2.

## 2021-2025 (1359 games)

| Model | n | Winner acc. | Margin MAE | Total MAE | Score MAE | Brier | Log loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Market closing line | 1359 | 66.6% | 9.75 | 10.31 | 7.24 | 0.212 | 0.611 |
| Pure stats ridge | 1359 | 63.4% | 10.45 | 10.83 | 7.59 | 0.228 | 0.648 |
| Hybrid market+stats | 1359 | 66.6% | 9.74 | 10.31 | 7.23 | 0.211 | 0.610 |

### Paired comparisons

| Comparison | Metric | Δ (A−B) | 95% CI | p | Verdict |
| :--- | :--- | ---: | ---: | ---: | :--- |
| hybrid vs market | margin MAE | -0.013 | [-0.046, +0.020] | 0.452 | no detectable difference |
| hybrid vs market | total MAE | +0.000 | [+0.000, +0.000] | 1.000 | identical by design |
| hybrid vs market | score MAE | -0.010 | [-0.022, +0.002] | 0.094 | no detectable difference |
| hybrid vs market | winner accuracy (pp) | +0.000 | — | 1.000 | no detectable difference |
| hybrid vs market | Brier | -0.000 | [-0.001, +0.001] | 0.494 | no detectable difference |
| hybrid vs pure | margin MAE | -0.709 | [-0.909, -0.514] | 0.000 | detectable |
| hybrid vs pure | total MAE | -0.517 | [-0.770, -0.261] | 0.000 | detectable |
| hybrid vs pure | score MAE | -0.353 | [-0.466, -0.236] | 0.000 | detectable |
| hybrid vs pure | winner accuracy (pp) | +3.247 | — | 0.013 | detectable |
| hybrid vs pure | Brier | -0.016 | [-0.022, -0.010] | 0.000 | detectable |
| pure vs market | margin MAE | +0.697 | [+0.483, +0.916] | 0.000 | detectable |
| pure vs market | total MAE | +0.517 | [+0.261, +0.770] | 0.000 | detectable |
| pure vs market | score MAE | +0.343 | [+0.222, +0.461] | 0.000 | detectable |
| pure vs market | winner accuracy (pp) | -3.247 | — | 0.014 | detectable |
| pure vs market | Brier | +0.016 | [+0.009, +0.022] | 0.000 | detectable |

### Betting diagnostics (flat 1-unit bets at −110)

| Strategy | n | W–L–P | Win rate (95% CI) | ROI (95% CI) |
| :--- | ---: | ---: | ---: | ---: |
| ATS — every lean | 1326 | 708–618–33 | 53.4% [50.7%, 56.1%] | 1.9% [-3.2%, 7.1%] |
| ATS — plays only (edge ≥ 1) | 142 | 75–67–1 | 52.8% [44.6%, 60.8%] | 0.8% [-14.0%, 17.0%] |

**ATS by model edge:**

| Min |edge| | n | W–L–P | Win rate (95% CI) | ROI (95% CI) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1326 | 708–618–33 | 53.4% [50.7%, 56.1%] | 1.9% [-3.2%, 7.1%] |
| 0.5 | 529 | 277–252–13 | 52.4% [48.1%, 56.6%] | -0.0% [-8.0%, 8.3%] |
| 1 | 142 | 75–67–1 | 52.8% [44.6%, 60.8%] | 0.8% [-14.0%, 17.0%] |
| 1.5 | 28 | 18–10–0 | 64.3% [45.8%, 79.3%] | 22.7% [-11.4%, 56.8%] |
| 2 | 8 | 5–3–0 | 62.5% [30.6%, 86.3%] | 19.3% [-52.3%, 90.9%] |

### Calibration

| Probability | Bin | n | Predicted | Actual | 95% CI |
| :--- | :--- | ---: | ---: | ---: | :--- |
| blend | (-0.001, 0.125] | 3 | 11.0% | 33.3% | [6.1%, 79.2%] |
| blend | (0.125, 0.25] | 61 | 19.9% | 19.7% | [11.6%, 31.3%] |
| blend | (0.25, 0.375] | 189 | 31.7% | 30.7% | [24.6%, 37.6%] |
| blend | (0.375, 0.5] | 287 | 42.8% | 39.7% | [34.2%, 45.5%] |
| blend | (0.5, 0.625] | 342 | 57.7% | 57.3% | [52.0%, 62.4%] |
| blend | (0.625, 0.75] | 290 | 68.4% | 66.6% | [60.9%, 71.7%] |
| blend | (0.75, 0.875] | 161 | 80.2% | 85.1% | [78.8%, 89.8%] |
| blend | (0.875, 1.0] | 22 | 89.2% | 100.0% | [85.1%, 100.0%] |
| model | (-0.001, 0.125] | 2 | 9.9% | 0.0% | [0.0%, 65.8%] |
| model | (0.125, 0.25] | 54 | 19.5% | 22.2% | [13.2%, 34.9%] |
| model | (0.25, 0.375] | 181 | 31.7% | 26.5% | [20.6%, 33.4%] |
| model | (0.375, 0.5] | 309 | 42.3% | 41.4% | [36.1%, 47.0%] |
| model | (0.5, 0.625] | 377 | 58.1% | 57.8% | [52.8%, 62.7%] |
| model | (0.625, 0.75] | 284 | 68.5% | 68.3% | [62.7%, 73.4%] |
| model | (0.75, 0.875] | 129 | 80.8% | 88.4% | [81.7%, 92.8%] |
| model | (0.875, 1.0] | 19 | 89.7% | 100.0% | [83.2%, 100.0%] |
| market | (-0.001, 0.125] | 5 | 11.2% | 20.0% | [3.6%, 62.4%] |
| market | (0.125, 0.25] | 80 | 20.3% | 25.0% | [16.8%, 35.5%] |
| market | (0.25, 0.375] | 185 | 31.9% | 29.2% | [23.1%, 36.1%] |
| market | (0.375, 0.5] | 271 | 43.5% | 40.6% | [34.9%, 46.5%] |
| market | (0.5, 0.625] | 317 | 57.2% | 56.2% | [50.6%, 61.5%] |
| market | (0.625, 0.75] | 282 | 68.4% | 67.4% | [61.7%, 72.6%] |
| market | (0.75, 0.875] | 187 | 80.1% | 81.3% | [75.1%, 86.2%] |
| market | (0.875, 1.0] | 28 | 89.3% | 100.0% | [87.9%, 100.0%] |

### Model edge over the market

Mean absolute edge **0.49 pts** (median 0.40, p90 1.01). 10.5% of games have an edge above 1 point; 0.6% above 2.

## What this means

- The hybrid model is **not detectably better than the closing line** on margin, score, or Brier. Its total is the market total by construction (`total_shrink = 0`), so the total comparison is an identity, not a result.
- Winner accuracy is the easiest metric to over-read. A two- or three-game difference is a McNemar coin flip, not evidence.
- ATS/over ROI intervals are wide enough to contain any plausible edge. Do not treat a positive point estimate as a strategy.
- The useful product is the calibrated score distribution and the honest market comparison, not a claim of a betting edge.
