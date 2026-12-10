# 2026 Week 13 — NFL predictions

*Generated 2026-12-01 20:20. Model trained on 2306 completed games (2018+); margin σ = 12.71. This card covers 14 unplayed games.*

The model agrees with the market favorite in **14 of 14** games with a posted line (5 home favorites). Win probabilities are the model's estimate; the market's no-vig probability is shown beside it for comparison. The CSV's `win_prob` is a log-odds blend whose market/model weight is fitted on out-of-fold data.

**Backtest (136 games):** the hybrid model picks 70.4% of decisive winners vs 68.9% for the closing line; margin MAE 9.49 vs 9.49. A gap this small is within sampling noise, not a proven edge.

## The card

| Game | Pick | Model win % | Market win % | Projected score (away–home) | Pick's 80% score range | Line | Pick cover % |
| :--- | :--- | ---: | ---: | :--- | :---: | :--- | ---: |
| Thu 12/03 · KC @ LA | **KC** | 54% | 54% | KC 22–21 LA | 10–34 | KC -2.5 | 54% |
| Sun 12/06 · BUF @ NE | **BUF** | 78% | 80% | BUF 26–16 NE | 14–38 | BUF -9.5 | 50% |
| Sun 12/06 · CAR @ MIN | **MIN** | 70% | 71% | CAR 18–25 MIN | 14–37 | MIN -6.5 | 50% |
| Sun 12/06 · CIN @ CLE | **CIN** | 72% | 72% | CIN 25–18 CLE | 14–38 | CIN -6.5 | 55% |
| Sun 12/06 · DET @ ATL | **DET** | 66% | 70% | DET 30–25 ATL | 18–42 | DET -5.5 | 51% |
| Sun 12/06 · GB @ NO | **GB** | 70% | 72% | GB 25–18 NO | 13–37 | GB -6.5 | 51% |
| Sun 12/06 · HOU @ PIT | **HOU** | 57% | 56% | HOU 21–19 PIT | 9–33 | HOU -2.5 | 52% |
| Sun 12/06 · JAX @ CHI | **CHI** | 61% | 63% | JAX 22–25 CHI | 14–37 | CHI -3.5 | 51% |
| Sun 12/06 · LAC @ TB | **TB** | 73% | 76% | LAC 16–24 TB | 13–37 | TB -7 | 52% |
| Sun 12/06 · MIA @ DEN | **DEN** | 90% | 92% | MIA 10–27 DEN | 15–39 | DEN -16.5 | 51% |
| Sun 12/06 · PHI @ ARI | **PHI** | 61% | 65% | PHI 21–17 ARI | 9–33 | PHI -4.5 | 53% |
| Sun 12/06 · SF @ NYG | **SF** | 70% | 71% | SF 27–20 NYG | 15–38 | SF -6.5 | 52% |
| Sun 12/06 · WAS @ TEN | **WAS** | 67% | 69% | WAS 26–20 TEN | 14–38 | WAS -5.5 | 52% |
| Mon 12/07 · DAL @ SEA | **SEA** | 70% | 72% | DAL 22–29 SEA | 18–41 | SEA -6.5 | 51% |

Cover probabilities come from a joint residual bootstrap (margin and total errors resampled together), so they are consistent with the projected score. The model does not publish over/under leans: its total model has not beaten the closing total out of sample, so the projected total is the market total.

## Confidence tiers

| Tier | Model win prob | Picks |
| :--- | :--- | :--- |
| High | ≥ 75% | BUF (78%), DEN (90%) |
| Medium | 65–75% | MIN (70%), CIN (72%), DET (66%), GB (70%), TB (73%), SF (70%), WAS (67%), SEA (70%) |
| Slight | 55–65% | HOU (57%), CHI (61%), PHI (61%) |
| Coin flip | < 55% | KC (54%) |

## Where the model differs from the market

| Game | Edge vs line | Value side | Line | Play? |
| :--- | ---: | :--- | :--- | :--- |
| KC @ LA | 1.3 pts | LA | LA +2.5 | yes |
| CIN @ CLE | 0.9 pts | CIN | CIN -6.5 | lean only |
| LAC @ TB | 0.8 pts | TB | TB -7 | lean only |
| PHI @ ARI | 0.8 pts | ARI | ARI +4.5 | lean only |
| DET @ ATL | 0.4 pts | ATL | ATL +5.5 | lean only |

The value side is where the model is higher than the market, in points. It is not always the same as the pick: the model can project a team to win without covering. A side is labelled a play only when the edge is at least 1 point; smaller edges are noise. There is no demonstrated betting edge.

## Availability and weather notes

- **KC @ LA** — LA QB: Matthew Stafford; KC QB: Patrick Mahomes; dome
- **BUF @ NE** — NE QB: Tommy DeVito; BUF QB: Josh Allen
- **CAR @ MIN** — MIN QB: Kirk Cousins; CAR QB: Bryce Young; dome
- **CIN @ CLE** — CLE QB: Shedeur Sanders in for Deshaun Watson; CIN QB: Joe Burrow
- **DET @ ATL** — ATL QB: Michael Penix Jr.; DET QB: Jared Goff
- **GB @ NO** — NO QB: Spencer Rattler in for Tyler Shough; GB QB: Jordan Love; dome
- **HOU @ PIT** — PIT QB: Mason Rudolph; HOU QB: C.J. Stroud
- **JAX @ CHI** — CHI QB: Caleb Williams; JAX QB: Trevor Lawrence
- **LAC @ TB** — TB QB: Baker Mayfield; LAC QB: DJ Uiagalelei
- **MIA @ DEN** — DEN QB: Bo Nix; MIA QB: Kyle McCord
- **PHI @ ARI** — ARI QB: Carson Beck in for Josh Johnson; PHI QB: Joe Milton III
- **SF @ NYG** — NYG QB: J.J. McCarthy; SF QB: Brock Purdy in for Mac Jones
- **WAS @ TEN** — TEN QB: Cam Ward; WAS QB: Jayden Daniels
- **DAL @ SEA** — SEA QB: Sam Darnold; DAL QB: Dak Prescott

## How to read this card

- **Pick** is the team with the higher projected score. **Model win %** is the probability the model assigns to that pick; **market win %** is the no-vig implied probability for the same side. When they disagree, the market is the better-calibrated number.
- **Projected score** is a continuous estimate, not a final-score promise. The 80% range is this game's 10th–90th percentile from the joint residual bootstrap; exact NFL scores are inherently noisy.
- **Line / cover %** use the market snapshot in the data. A cover probability above 50% is the model's lean against the spread, not a recommendation. Only edges ≥ 1 point are labelled plays, and the backtest has not shown a profitable ATS strategy.
- **No over/under lean is published.** The total model did not beat the closing total out of sample, so the projected total is the market total.
- **Availability** reflects the injury report and depth chart at build time. Late scratches and line movement are not captured; rebuild if either changes.

*CSV: `outputs/week13_predictions.csv`*
