# 2026 Week 12 — NFL predictions

*Generated 2026-11-25 18:55. Model trained on 2290 completed games (2018+); margin σ = 12.72. This card covers 16 unplayed games.*

The model agrees with the market favorite in **16 of 16** games with a posted line (10 home favorites). Win probabilities are the model's estimate; the market's no-vig probability is shown beside it for comparison. The CSV's `win_prob` is a log-odds blend whose market/model weight is fitted on out-of-fold data.

**Backtest (136 games):** the hybrid model picks 70.4% of decisive winners vs 68.9% for the closing line; margin MAE 9.49 vs 9.49. A gap this small is within sampling noise, not a proven edge.

## The card

| Game | Pick | Model win % | Market win % | Projected score (away–home) | Pick's 80% score range | Line | Pick cover % |
| :--- | :--- | ---: | ---: | :--- | :---: | :--- | ---: |
| Wed 11/25 · GB @ LA | **LA** | 64% | 56% | GB 20–24 LA | 13–36 | LA -2.5 | 57% |
| Thu 11/26 · CHI @ DET | **CHI** | 56% | 52% | CHI 29–27 DET | 17–41 | CHI -1.5 | 54% |
| Thu 11/26 · KC @ BUF | **BUF** | 62% | 57% | KC 21–25 BUF | 14–37 | BUF -3 | 54% |
| Thu 11/26 · PHI @ DAL | **DAL** | 75% | 80% | PHI 19–28 DAL | 16–40 | DAL -8.5 | 49% |
| Fri 11/27 · DEN @ PIT | **DEN** | 62% | 64% | DEN 20–16 PIT | 8–32 | DEN -3.5 | 51% |
| Sun 11/29 · ATL @ MIN | **MIN** | 68% | 73% | ATL 18–24 MIN | 13–36 | MIN -7 | 55% |
| Sun 11/29 · BAL @ HOU | **HOU** | 68% | 74% | BAL 21–27 HOU | 16–39 | HOU -6.5 | 55% |
| Sun 11/29 · LV @ CLE | **CLE** | 62% | 68% | LV 18–22 CLE | 10–34 | CLE -4.5 | 52% |
| Sun 11/29 · NE @ LAC | **NE** | 55% | 51% | NE 19–17 LAC | 7–31 | NE -1.5 | 51% |
| Sun 11/29 · NO @ CIN | **CIN** | 80% | 81% | NO 19–30 CIN | 19–42 | CIN -10 | 53% |
| Sun 11/29 · NYG @ IND | **NYG** | 68% | 73% | NYG 24–18 IND | 12–36 | NYG -6.5 | 51% |
| Sun 11/29 · NYJ @ MIA | **NYJ** | 60% | 65% | NYJ 22–19 MIA | 10–33 | NYJ -3.5 | 52% |
| Sun 11/29 · SEA @ SF | **SF** | 59% | 57% | SEA 21–24 SF | 12–36 | SF -2.5 | 51% |
| Sun 11/29 · TEN @ JAX | **JAX** | 87% | 89% | TEN 17–31 JAX | 20–43 | JAX -14.5 | 52% |
| Sun 11/29 · WAS @ ARI | **WAS** | 71% | 73% | WAS 24–17 ARI | 13–36 | WAS -6.5 | 53% |
| Mon 11/30 · CAR @ TB | **TB** | 62% | 59% | CAR 20–24 TB | 12–36 | TB -3 | 53% |

Cover probabilities come from a joint residual bootstrap (margin and total errors resampled together), so they are consistent with the projected score. The model does not publish over/under leans: its total model has not beaten the closing total out of sample, so the projected total is the market total.

## Confidence tiers

| Tier | Model win prob | Picks |
| :--- | :--- | :--- |
| High | ≥ 75% | DAL (75%), CIN (80%), JAX (87%) |
| Medium | 65–75% | MIN (68%), HOU (68%), NYG (68%), WAS (71%) |
| Slight | 55–65% | LA (64%), CHI (56%), BUF (62%), DEN (62%), CLE (62%), NYJ (60%), SF (59%), TB (62%) |
| Coin flip | < 55% | NE (55%) |

## Where the model differs from the market

| Game | Edge vs line | Value side | Line | Play? |
| :--- | ---: | :--- | :--- | :--- |
| GB @ LA | 1.9 pts | LA | LA -2.5 | yes |
| CAR @ TB | 1.0 pts | TB | TB -3 | yes |
| KC @ BUF | 1.0 pts | BUF | BUF -3 | yes |
| ATL @ MIN | 0.9 pts | ATL | ATL +7 | lean only |
| BAL @ HOU | 0.7 pts | BAL | BAL +6.5 | lean only |

The value side is where the model is higher than the market, in points. It is not always the same as the pick: the model can project a team to win without covering. A side is labelled a play only when the edge is at least 1 point; smaller edges are noise. There is no demonstrated betting edge.

## Availability and weather notes

- **GB @ LA** — LA QB: Matthew Stafford; GB QB: Jordan Love; GB RB Josh Jacobs questionable; dome
- **CHI @ DET** — DET QB: Jared Goff; CHI QB: Caleb Williams; dome
- **KC @ BUF** — BUF QB: Josh Allen; KC QB: Patrick Mahomes; KC RB Kenneth Walker III questionable; BUF TE Dalton Kincaid questionable
- **PHI @ DAL** — DAL QB: Dak Prescott; PHI QB: Joe Milton III; DAL TE Jake Ferguson out
- **DEN @ PIT** — PIT QB: Mason Rudolph in for Aaron Rodgers; DEN QB: Bo Nix
- **ATL @ MIN** — MIN QB: Kirk Cousins; ATL QB: Michael Penix Jr.; dome
- **BAL @ HOU** — HOU QB: C.J. Stroud; BAL QB: Jacoby Brissett
- **LV @ CLE** — CLE QB: Deshaun Watson; LV QB: Fernando Mendoza
- **NE @ LAC** — LAC QB: Justin Herbert; NE QB: Drake Maye in for Tommy DeVito; dome
- **NO @ CIN** — CIN QB: Joe Burrow; NO QB: Tyler Shough
- **NYG @ IND** — IND QB: Anthony Richardson in for Daniel Jones; NYG QB: J.J. McCarthy
- **NYJ @ MIA** — MIA QB: Kyle McCord; NYJ QB: Geno Smith
- **SEA @ SF** — SF QB: Brock Purdy; SEA QB: Sam Darnold in for Drew Lock
- **TEN @ JAX** — JAX QB: Trevor Lawrence; TEN QB: Cam Ward
- **WAS @ ARI** — ARI QB: Gardner Minshew in for Josh Johnson; WAS QB: Jayden Daniels
- **CAR @ TB** — TB QB: Baker Mayfield; CAR QB: Bryce Young

## How to read this card

- **Pick** is the team with the higher projected score. **Model win %** is the probability the model assigns to that pick; **market win %** is the no-vig implied probability for the same side. When they disagree, the market is the better-calibrated number.
- **Projected score** is a continuous estimate, not a final-score promise. The 80% range is this game's 10th–90th percentile from the joint residual bootstrap; exact NFL scores are inherently noisy.
- **Line / cover %** use the market snapshot in the data. A cover probability above 50% is the model's lean against the spread, not a recommendation. Only edges ≥ 1 point are labelled plays, and the backtest has not shown a profitable ATS strategy.
- **No over/under lean is published.** The total model did not beat the closing total out of sample, so the projected total is the market total.
- **Availability** reflects the injury report and depth chart at build time. Late scratches and line movement are not captured; rebuild if either changes.

*CSV: `outputs/week12_predictions.csv`*
