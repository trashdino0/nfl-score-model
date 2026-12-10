# 2026 Week 14 — NFL predictions

*Generated 2026-12-08 19:46. Model trained on 2320 completed games (2018+); margin σ = 12.69. This card covers 15 unplayed games.*

The model agrees with the market favorite in **15 of 15** games with a posted line (9 home favorites). Win probabilities are the model's estimate; the market's no-vig probability is shown beside it for comparison. The CSV's `win_prob` is a log-odds blend whose market/model weight is fitted on out-of-fold data.

**Backtest (179 games):** the hybrid model picks 69.1% of decisive winners vs 68.5% for the closing line; margin MAE 9.29 vs 9.31. A gap this small is within sampling noise, not a proven edge.

## The card

| Game | Pick | Model win % | Market win % | Projected score (away–home) | Pick's 80% score range | Line | Pick cover % |
| :--- | :--- | ---: | ---: | :--- | :---: | :--- | ---: |
| Thu 12/10 · MIN @ NE | **MIN** | 64% | 67% | MIN 22–18 NE | 10–34 | MIN -4.5 | 49% |
| Sun 12/13 · ATL @ CLE | **CLE** | 62% | 67% | ATL 16–20 CLE | 9–32 | CLE -4.5 | 53% |
| Sun 12/13 · BUF @ GB | **BUF** | 56% | 57% | BUF 26–24 GB | 14–38 | BUF -2.5 | 51% |
| Sun 12/13 · CHI @ MIA | **CHI** | 91% | 92% | CHI 30–13 MIA | 18–42 | CHI -16.5 | 53% |
| Sun 12/13 · DEN @ NYJ | **DEN** | 59% | 58% | DEN 23–20 NYJ | 11–35 | DEN -3 | 51% |
| Sun 12/13 · HOU @ WAS | **HOU** | 57% | 57% | HOU 23–21 WAS | 12–35 | HOU -2.5 | 49% |
| Sun 12/13 · IND @ PHI | **PHI** | 56% | 58% | IND 20–22 PHI | 10–34 | PHI -3 | 56% |
| Sun 12/13 · KC @ CIN | **KC** | 57% | 57% | KC 25–23 CIN | 13–37 | KC -2.5 | 51% |
| Sun 12/13 · LAC @ LV | **LV** | 59% | 59% | LAC 20–23 LV | 12–35 | LV -3 | 53% |
| Sun 12/13 · LA @ SF | **SF** | 66% | 70% | LA 21–26 SF | 14–37 | SF -5.5 | 54% |
| Sun 12/13 · NO @ CAR | **CAR** | 68% | 69% | NO 20–26 CAR | 14–38 | CAR -5.5 | 50% |
| Sun 12/13 · NYG @ SEA | **SEA** | 71% | 75% | NYG 17–24 SEA | 12–36 | SEA -7 | 51% |
| Sun 12/13 · TB @ BAL | **BAL** | 57% | 55% | TB 21–23 BAL | 11–35 | BAL -2.5 | 52% |
| Sun 12/13 · TEN @ DET | **DET** | 71% | 78% | TEN 24–31 DET | 19–44 | DET -7.5 | 54% |
| Mon 12/14 · PIT @ JAX | **JAX** | 69% | 72% | PIT 17–23 JAX | 11–35 | JAX -6.5 | 52% |

Cover probabilities come from a joint residual bootstrap (margin and total errors resampled together), so they are consistent with the projected score. The model does not publish over/under leans: its total model has not beaten the closing total out of sample, so the projected total is the market total.

## Confidence tiers

| Tier | Model win prob | Picks |
| :--- | :--- | :--- |
| High | ≥ 75% | CHI (91%) |
| Medium | 65–75% | SF (66%), CAR (68%), SEA (71%), DET (71%), JAX (69%) |
| Slight | 55–65% | MIN (64%), CLE (62%), BUF (56%), DEN (59%), HOU (57%), PHI (56%), KC (57%), LV (59%), BAL (57%) |
| Coin flip | < 55% | — |

## Where the model differs from the market

| Game | Edge vs line | Value side | Line | Play? |
| :--- | ---: | :--- | :--- | :--- |
| IND @ PHI | 0.9 pts | IND | IND +3 | lean only |
| ATL @ CLE | 0.6 pts | ATL | ATL +4.5 | lean only |
| BUF @ GB | 0.5 pts | GB | GB +2.5 | lean only |
| TEN @ DET | 0.5 pts | TEN | TEN +7.5 | lean only |
| LA @ SF | 0.4 pts | LA | LA +5.5 | lean only |

The value side is where the model is higher than the market, in points. It is not always the same as the pick: the model can project a team to win without covering. A side is labelled a play only when the edge is at least 1 point; smaller edges are noise. There is no demonstrated betting edge.

## Availability and weather notes

- **MIN @ NE** — NE QB: Tommy DeVito; MIN QB: Kirk Cousins
- **ATL @ CLE** — CLE QB: Shedeur Sanders; ATL QB: Michael Penix Jr. in for Andy Dalton
- **BUF @ GB** — GB QB: Jordan Love; BUF QB: Josh Allen
- **CHI @ MIA** — MIA QB: Kyle McCord; CHI QB: Caleb Williams
- **DEN @ NYJ** — NYJ QB: Geno Smith; DEN QB: Bo Nix
- **HOU @ WAS** — WAS QB: Jayden Daniels in for Marcus Mariota; HOU QB: C.J. Stroud
- **IND @ PHI** — PHI QB: Joe Milton III; IND QB: Anthony Richardson
- **KC @ CIN** — CIN QB: Joe Burrow; KC QB: Patrick Mahomes
- **LAC @ LV** — LV QB: Fernando Mendoza; LAC QB: Justin Herbert; dome
- **LA @ SF** — SF QB: Brock Purdy; LA QB: Matthew Stafford
- **NO @ CAR** — CAR QB: Bryce Young; NO QB: Spencer Rattler
- **NYG @ SEA** — SEA QB: Sam Darnold; NYG QB: J.J. McCarthy
- **TB @ BAL** — BAL QB: Jacoby Brissett; TB QB: Baker Mayfield
- **TEN @ DET** — DET QB: Jared Goff; TEN QB: Cam Ward; dome
- **PIT @ JAX** — JAX QB: Trevor Lawrence; PIT QB: Mason Rudolph

## How to read this card

- **Pick** is the team with the higher projected score. **Model win %** is the probability the model assigns to that pick; **market win %** is the no-vig implied probability for the same side. When they disagree, the market is the better-calibrated number.
- **Projected score** is a continuous estimate, not a final-score promise. The 80% range is this game's 10th–90th percentile from the joint residual bootstrap; exact NFL scores are inherently noisy.
- **Line / cover %** use the market snapshot in the data. A cover probability above 50% is the model's lean against the spread, not a recommendation. Only edges ≥ 1 point are labelled plays, and the backtest has not shown a profitable ATS strategy.
- **No over/under lean is published.** The total model did not beat the closing total out of sample, so the projected total is the market total.
- **Availability** reflects the injury report and depth chart at build time. Late scratches and line movement are not captured; rebuild if either changes.

*CSV: `outputs/week14_predictions.csv`*
