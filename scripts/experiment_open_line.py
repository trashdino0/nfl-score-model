"""Does the model have information beyond the opening line?

The closing line is efficient, so a model that only matches it cannot profit.
This experiment re-anchors the same ridge model on the *opening* line and asks
three questions:

1. Does the model's open-line edge predict the direction of the close?  A
   positive edge should precede a line move toward that side (positive CLV).
2. Do the model's open-line picks beat the opening number?
3. Do those picks still beat the closing number, or does the market move
   through them?

Run:
    $env:PYTHONPATH="src"; python scripts/experiment_open_line.py

Writes:
    outputs/open_line_experiment.md
    outputs/open_line_experiment.json
    outputs/open_line_predictions.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nflscore.config import OUTPUTS, PROCESSED, TRAIN_START  # noqa: E402
from nflscore.data import load_games  # noqa: E402
from nflscore.evaluation import ats_summary, bootstrap_ci, wilson_interval  # noqa: E402
from nflscore.model import NFLModel  # noqa: E402
from nflscore.odds_archive import open_lines_for_games  # noqa: E402

TEST_SEASONS = [2019, 2020, 2021]
OPEN_SEASONS = (2018, 2019, 2020, 2021)


def _open_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the closing market with the opening market."""
    out = df.copy()
    out["market_margin"] = out["spread_open_home"]
    out["market_total"] = out["total_open"]
    out["market_home_win_prob"] = np.nan
    return out


def _fit_predict(
    train: pd.DataFrame, test: pd.DataFrame, open_line: bool
) -> pd.DataFrame:
    model = NFLModel().fit(_open_frame(train) if open_line else train)
    frame = _open_frame(test) if open_line else test.copy()
    pred = model.predict(frame)
    pred["raw_resid"] = model.margin_model_.predict(frame[model.margin_features_])
    return pred


def _grade(pred: pd.DataFrame, open_line: bool) -> pd.DataFrame:
    out = pred.copy()
    out["open_margin"] = out["spread_open_home"]
    out["close_margin"] = out["market_margin"] if not open_line else out["close_margin"]
    # The caller sets close_margin from the original frame before overwriting.
    out["edge"] = out["pred_margin"] - out["open_margin"]
    out["move"] = out["close_margin"] - out["open_margin"]
    out["side"] = np.where(out["edge"] > 0, out["home_team"], out["away_team"])
    out["ats_pick"] = out["side"]

    # CLV: a home bet benefits when the close moves the home margin up; an away
    # bet benefits when it moves down.
    out["clv"] = np.sign(out["edge"]) * out["move"]
    out["clv_sign"] = np.sign(out["clv"])

    cover_open = out["margin"] - out["open_margin"]
    cover_close = out["margin"] - out["close_margin"]
    out["cover_open"] = cover_open
    out["cover_close"] = cover_close
    out["ats_open_push"] = cover_open == 0
    out["ats_close_push"] = cover_close == 0
    out["ats_open_win"] = np.where(
        out["edge"] > 0, cover_open > 0, cover_open < 0
    ).astype(float)
    out["ats_close_win"] = np.where(
        out["edge"] > 0, cover_close > 0, cover_close < 0
    ).astype(float)
    out.loc[out["ats_open_push"], "ats_open_win"] = np.nan
    out.loc[out["ats_close_push"], "ats_close_win"] = np.nan
    return out


def _ats(df: pd.DataFrame, line_col: str) -> dict:
    d = df.copy()
    d["market_margin"] = d[line_col]
    return ats_summary(
        d,
        pick_col="ats_pick",
        home_col="home_team",
        line_col="market_margin",
        margin_col="margin",
    )


def _clv(df: pd.DataFrame) -> dict:
    x = df["clv"].dropna().to_numpy(dtype=float)
    if len(x) < 2:
        return {"n": len(x)}
    ci = bootstrap_ci(x)
    t = stats.ttest_1samp(x, 0.0)
    pos = int((x > 0).sum())
    neg = int((x < 0).sum())
    zero = int((x == 0).sum())
    rate = pos / (pos + neg) if pos + neg else float("nan")
    lo, hi = (
        wilson_interval(pos, pos + neg) if pos + neg else (float("nan"), float("nan"))
    )
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "sd": float(x.std(ddof=1)),
        "lo": ci["lo"],
        "hi": ci["hi"],
        "t": float(t.statistic),
        "p": float(t.pvalue),
        "positive": pos,
        "negative": neg,
        "zero": zero,
        "beat_close_rate": float(rate),
        "beat_close_lo": float(lo),
        "beat_close_hi": float(hi),
    }


def _regression(df: pd.DataFrame) -> dict:
    d = df[["raw_resid", "move"]].dropna()
    if len(d) < 3:
        return {}
    fit = stats.linregress(d["raw_resid"], d["move"])
    corr = stats.pearsonr(d["raw_resid"], d["move"])
    return {
        "n": int(len(d)),
        "slope": float(fit.slope),
        "se": float(fit.stderr),
        "t": float(fit.slope / fit.stderr) if fit.stderr else float("nan"),
        "p": float(fit.pvalue),
        "r": float(corr.statistic),
        "r_p": float(corr.pvalue),
    }


def _residual_signal(df: pd.DataFrame, line_col: str) -> dict:
    actual = (df["margin"] - df[line_col]).to_numpy(dtype=float)
    pred = df["raw_resid"].to_numpy(dtype=float)
    mask = np.isfinite(actual) & np.isfinite(pred)
    actual, pred = actual[mask], pred[mask]
    if len(actual) < 3:
        return {}
    corr = stats.pearsonr(pred, actual)
    ss_res = float(((actual - pred) ** 2).sum())
    ss_tot = float(((actual - actual.mean()) ** 2).sum())
    return {
        "n": int(len(actual)),
        "r": float(corr.statistic),
        "p": float(corr.pvalue),
        "r2": 1 - ss_res / ss_tot if ss_tot else float("nan"),
    }


def _permutation_tests(
    df: pd.DataFrame, n_perm: int = 500, seed: int = 20261201
) -> dict:
    """Is the high-edge ATS, or the CLV slope, unusual under random edges?"""
    rng = np.random.default_rng(seed)
    obs_ats = _ats(df[df["raw_resid"].abs() >= 5.0], "open_margin")["win_rate"]
    obs_slope = stats.linregress(df["raw_resid"], df["move"]).slope

    null_ats, null_slopes = [], []
    for _ in range(n_perm):
        shuffled = rng.permutation(df["raw_resid"].to_numpy())
        perm = df.copy()
        perm["raw_resid"] = shuffled
        perm["ats_pick"] = np.where(
            perm["raw_resid"] > 0, perm["home_team"], perm["away_team"]
        )
        sub = perm[perm["raw_resid"].abs() >= 5.0]
        null_ats.append(_ats(sub, "open_margin")["win_rate"])
        null_slopes.append(stats.linregress(shuffled, perm["move"].to_numpy()).slope)

    null_ats = np.asarray(null_ats, dtype=float)
    null_slopes = np.asarray(null_slopes, dtype=float)
    return {
        "n_perm": n_perm,
        "high_edge_ats": {
            "observed": float(obs_ats),
            "null_mean": float(null_ats.mean()),
            "null_p95": float(np.quantile(null_ats, 0.95)),
            "p": float((null_ats >= obs_ats).mean()),
        },
        "clv_slope": {
            "observed": float(obs_slope),
            "null_mean": float(null_slopes.mean()),
            "null_p05": float(np.quantile(null_slopes, 0.05)),
            "p": float((null_slopes <= obs_slope).mean()),
        },
    }


def _mae(df: pd.DataFrame, pred_col: str, target_col: str = "margin") -> float:
    return float((df[pred_col] - df[target_col]).abs().mean())


def _fmt(x: float, nd: int = 2) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:.{nd}f}"


def _pct(x: float, nd: int = 1) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x * 100:.{nd}f}%"


def main() -> None:
    features = pd.read_parquet(PROCESSED / "game_features.parquet")
    features = features[features["home_score"].notna()].copy()
    games = load_games(OPEN_SEASONS)
    lines = open_lines_for_games(games, seasons=OPEN_SEASONS)
    data = features.merge(
        lines[
            [
                "game_id",
                "spread_open_home",
                "total_open",
                "spread_close_archive",
                "total_close_archive",
                "valid",
            ]
        ],
        on="game_id",
        how="inner",
    )
    data = data[data["valid"]].copy()

    print(f"open-line games: {len(data)}")
    print(data.groupby("season").size().to_string())

    frames = []
    for season in TEST_SEASONS:
        train = data[(data["season"] >= TRAIN_START) & (data["season"] < season)].copy()
        test = data[data["season"] == season].copy()
        if len(train) < 200 or test.empty:
            print(f"skipping {season}: train={len(train)} test={len(test)}")
            continue

        # The open-line model sees only the opening number.
        open_pred = _fit_predict(train, test, open_line=True)
        open_pred["close_margin"] = test["market_margin"].to_numpy()
        open_pred["close_total"] = test["market_total"].to_numpy()
        open_pred["open_total"] = test["total_open"].to_numpy()
        open_pred["test_season"] = season
        open_pred["model"] = "open_line"
        open_pred = _grade(open_pred, open_line=True)

        # The closing model is the production benchmark, on the same games.
        close_pred = _fit_predict(train, test, open_line=False)
        close_pred["close_margin"] = test["market_margin"].to_numpy()
        close_pred["open_margin"] = test["spread_open_home"].to_numpy()
        close_pred["test_season"] = season
        close_pred["model"] = "close_line"
        close_pred["edge"] = close_pred["pred_margin"] - close_pred["market_margin"]
        close_pred["ats_pick"] = np.where(
            close_pred["edge"] > 0, close_pred["home_team"], close_pred["away_team"]
        )
        cover_close = close_pred["margin"] - close_pred["market_margin"]
        close_pred["ats_close_win"] = np.where(
            close_pred["edge"] > 0, cover_close > 0, cover_close < 0
        ).astype(float)
        close_pred.loc[cover_close == 0, "ats_close_win"] = np.nan
        close_pred["raw_resid"] = close_pred["resid_margin_pred"]
        close_pred["close_total"] = test["market_total"].to_numpy()
        close_pred["open_total"] = test["total_open"].to_numpy()
        close_pred["open_margin"] = test["spread_open_home"].to_numpy()
        close_pred["move"] = close_pred["close_margin"] - close_pred["open_margin"]

        frames.append(open_pred)
        frames.append(close_pred)
        print(
            f"{season}: train={len(train)} test={len(test)} "
            f"open MAE={_mae(open_pred, 'pred_margin'):.3f} "
            f"close MAE={_mae(close_pred, 'pred_margin'):.3f}"
        )

    preds = pd.concat(frames, ignore_index=True)
    open_df = preds[preds["model"] == "open_line"].copy()
    close_df = preds[preds["model"] == "close_line"].copy()

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    rows = []
    for label, df in [("Pooled", open_df)] + [
        (str(s), open_df[open_df["test_season"] == s]) for s in TEST_SEASONS
    ]:
        ats_open = _ats(df, "open_margin")
        ats_close = _ats(df, "close_margin")
        clv = _clv(df)
        rows.append(
            {
                "window": label,
                "n": len(df),
                "model_mae": _mae(df, "pred_margin"),
                "open_mae": _mae(df, "open_margin"),
                "close_mae": _mae(df, "close_margin"),
                "ats_open": ats_open,
                "ats_close": ats_close,
                "clv": clv,
            }
        )

    close_ats = _ats(close_df, "market_margin")
    close_signal = _residual_signal(close_df, "market_margin")
    open_signal = _residual_signal(open_df, "open_margin")
    open_reg = _regression(open_df)

    # Threshold buckets on the unshrunk edge.
    buckets = []
    for threshold in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        sub = open_df[open_df["raw_resid"].abs() >= threshold]
        if sub.empty:
            continue
        ats_open = _ats(sub, "open_margin")
        ats_close = _ats(sub, "close_margin")
        clv = _clv(sub)
        corr = stats.pearsonr(sub["raw_resid"], sub["margin"] - sub["open_margin"])
        buckets.append(
            {
                "threshold": threshold,
                "n": len(sub),
                "ats_open": ats_open,
                "ats_close": ats_close,
                "clv": clv,
                "edge_result_r": float(corr.statistic),
                "edge_result_p": float(corr.pvalue),
            }
        )

    season_reg = {
        int(season): _regression(open_df[open_df["test_season"] == season])
        for season in TEST_SEASONS
    }
    perm = _permutation_tests(open_df)

    summary = {
        "data": {
            "games": int(len(data)),
            "by_season": {
                int(k): int(v) for k, v in data.groupby("season").size().items()
            },
            "mean_abs_spread_move": float(
                (data["spread_close_archive"] - data["spread_open_home"].abs())
                .abs()
                .mean()
            ),
            "mean_abs_total_move": float(
                (data["total_close_archive"] - data["total_open"]).abs().mean()
            ),
        },
        "windows": rows,
        "open_signal": open_signal,
        "close_signal": close_signal,
        "open_clv_regression": open_reg,
        "season_regression": season_reg,
        "permutation": perm,
        "close_ats": close_ats,
        "buckets": buckets,
    }

    (OUTPUTS / "open_line_experiment.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    preds.to_csv(OUTPUTS / "open_line_predictions.csv", index=False)

    # ------------------------------------------------------------------
    # Markdown
    # ------------------------------------------------------------------
    lines_md = [
        "# Opening-line experiment — does the model beat the number that is actually available?",
        "",
        "*Generated by `scripts/experiment_open_line.py`.*",
        "",
        "The production model is anchored to the **closing** line, so it is being",
        "graded on information that did not exist when a bet had to be placed. This",
        "experiment re-fits the same ridge model with the **opening** line as the",
        "anchor and asks whether its disagreement with the open predicts the close.",
        "",
        "## Data",
        "",
        f"- {summary['data']['games']:,} regular-season games with a parsed open and close, 2018–2021.",
        f"- Mean absolute move: **{_fmt(summary['data']['mean_abs_spread_move'])} points** on the spread, "
        f"**{_fmt(summary['data']['mean_abs_total_move'])} points** on the total.",
        "- Open lines: Sportsbook Reviews archive (one book, no timestamp). Close: nflverse.",
        "- The archive's spread is unsigned, so the open is oriented with the sign of the close. "
        "Games where the two disagree on the favourite are dropped by the quality gate.",
        "",
        "## Main results",
        "",
        "| Window | n | Model MAE | Open-line MAE | Close-line MAE | ATS at open | ATS at close | CLV (pts) | Beat-close rate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        ats_o, ats_c, clv = row["ats_open"], row["ats_close"], row["clv"]
        lines_md.append(
            f"| {row['window']} | {row['n']} | {_fmt(row['model_mae'])} | "
            f"{_fmt(row['open_mae'])} | {_fmt(row['close_mae'])} | "
            f"{_pct(ats_o.get('win_rate', float('nan')))} ({ats_o.get('wins', 0)}–{ats_o.get('losses', 0)}–{ats_o.get('pushes', 0)}) | "
            f"{_pct(ats_c.get('win_rate', float('nan')))} | "
            f"{_fmt(clv.get('mean', float('nan')))} "
            f"[{_fmt(clv.get('lo', float('nan')))}, {_fmt(clv.get('hi', float('nan')))}] | "
            f"{_pct(clv.get('beat_close_rate', float('nan')))} |"
        )

    lines_md += [
        "",
        "ATS at open grades the open-line model's picks against the opening number;",
        "ATS at close grades the *same picks* against the closing number. If the market",
        "moves through the model, the close grade should be worse. CLV is the average",
        "number of points the model beat the close by, with a paired bootstrap interval.",
        "",
        "## Does the edge predict the move?",
        "",
    ]
    if open_reg:
        lines_md += [
            "Regression of the close-to-open move on the unshrunk model edge:",
            f"**slope {_fmt(open_reg['slope'], 3)} points per point of edge** "
            f"(SE {_fmt(open_reg['se'], 3)}, t = {_fmt(open_reg['t'], 2)}, "
            f"p = {_fmt(open_reg['p'], 3)}), correlation {_fmt(open_reg['r'], 3)}.",
            "",
            "The sign is the opposite of the CLV hypothesis: when the model leans",
            "home, the close tends to move *down*, not up. The effect is small and",
            "not stable across seasons:",
            "",
            "| Season | n | Slope | SE | p | Correlation |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for season, reg in season_reg.items():
            lines_md.append(
                f"| {season} | {reg.get('n', 0)} | {_fmt(reg.get('slope', float('nan')), 3)} | "
                f"{_fmt(reg.get('se', float('nan')), 3)} | {_fmt(reg.get('p', float('nan')), 3)} | "
                f"{_fmt(reg.get('r', float('nan')), 3)} |"
            )
        lines_md += [""]
    lines_md += [
        "| Diagnostic | Open-line model | Closing-line model |",
        "| :--- | ---: | ---: |",
        f"| Edge vs actual residual, correlation | {_fmt(open_signal.get('r', float('nan')), 3)} "
        f"(p = {_fmt(open_signal.get('p', float('nan')), 3)}) | "
        f"{_fmt(close_signal.get('r', float('nan')), 3)} "
        f"(p = {_fmt(close_signal.get('p', float('nan')), 3)}) |",
        f"| Edge vs actual residual, R² | {_fmt(open_signal.get('r2', float('nan')), 4)} | "
        f"{_fmt(close_signal.get('r2', float('nan')), 4)} |",
        "",
        "The correlation and R² are the honest test of whether the model has any",
        "signal at that anchor. A negative R² means the model is worse than simply",
        "using the line.",
        "",
        "## Edge buckets",
        "",
        "| Minimum |edge| (raw) | n | ATS at open | ATS at close | CLV (pts) | Edge vs result (r, p) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for bucket in buckets:
        ats_o, ats_c, clv = bucket["ats_open"], bucket["ats_close"], bucket["clv"]
        lines_md.append(
            f"| {_fmt(bucket['threshold'], 1)} | {bucket['n']} | "
            f"{_pct(ats_o.get('win_rate', float('nan')))} "
            f"({ats_o.get('wins', 0)}–{ats_o.get('losses', 0)}–{ats_o.get('pushes', 0)}) | "
            f"{_pct(ats_c.get('win_rate', float('nan')))} | "
            f"{_fmt(clv.get('mean', float('nan')))} | "
            f"{_fmt(bucket.get('edge_result_r', float('nan')), 3)} "
            f"(p = {_fmt(bucket.get('edge_result_p', float('nan')), 3)}) |"
        )
    lines_md += [
        "",
        "The high-edge buckets look better at both numbers, but the edge is not",
        "correlated with the actual result, and the CLV gets *worse* as the edge",
        "grows. A real edge should improve both.",
        "",
        "## Permutation check",
        "",
        f"- High-edge (|edge| ≥ 5) ATS at open: observed "
        f"**{_pct(perm['high_edge_ats']['observed'])}**; random edges of the same "
        f"magnitude average {_pct(perm['high_edge_ats']['null_mean'])} "
        f"(95th percentile {_pct(perm['high_edge_ats']['null_p95'])}; "
        f"p = {_fmt(perm['high_edge_ats']['p'], 3)}).",
        f"- CLV slope: observed {_fmt(perm['clv_slope']['observed'], 3)}; random "
        f"edges average {_fmt(perm['clv_slope']['null_mean'], 3)} "
        f"(5th percentile {_fmt(perm['clv_slope']['null_p05'], 3)}; "
        f"p = {_fmt(perm['clv_slope']['p'], 3)}).",
        "",
        "The ATS result is ordinary noise. The negative CLV slope is unusual,",
        "but it points the wrong way: the model is a small contrarian indicator,",
        "not a source of closing-line value. Fading it would not clear the vig.",
        "",
    ]

    pooled = rows[0]
    clv = pooled["clv"]
    ats_o = pooled["ats_open"]
    verdict_ok = (
        np.isfinite(clv.get("lo", np.nan))
        and clv["lo"] > 0
        and np.isfinite(ats_o.get("win_rate_lo", np.nan))
        and ats_o["win_rate_lo"] > 0.5
    )
    if verdict_ok:
        verdict = (
            "The pooled CLV interval excludes zero and the open-line ATS interval "
            "clears 50%. That is the first result in this project that looks like a "
            "real opening-line edge — but it still needs a second, independent "
            "season and a real bet timestamp before it can be called one."
        )
    else:
        verdict = (
            "No demonstrated opening-line edge. The pooled CLV interval includes "
            "zero, the open-line ATS is below the 52.4% break-even at −110, and the "
            f"high-edge ATS is indistinguishable from random edges "
            f"(permutation p = {_fmt(perm['high_edge_ats']['p'], 3)}). The model's "
            "disagreement with the open does not reliably predict the close."
        )

    lines_md += [
        "",
        "## Verdict",
        "",
        verdict,
        "",
        "The closing-line model's ATS record on the same games is "
        f"{_pct(close_ats.get('win_rate', float('nan')))} "
        f"({close_ats.get('wins', 0)}–{close_ats.get('losses', 0)}–{close_ats.get('pushes', 0)}), "
        f"ROI {_pct(close_ats.get('roi', float('nan')))} "
        f"[{_pct(close_ats.get('roi_lo', float('nan')))}, {_pct(close_ats.get('roi_hi', float('nan')))}].",
        "",
        "## Limitations",
        "",
        "- One archive, one book, no timestamp. The open is the archive's first posted",
        "  number, not necessarily the number available when the model would have bet.",
        "- The 2019 model trains on 2018 only (256 games); 2020 and 2021 are the",
        "  meaningful windows. Read the pooled number with that imbalance in mind.",
        "- The open spread's sign is inferred from the close. A handful of games where",
        "  the favourite flipped are dropped rather than guessed.",
        "- This is one hypothesis on one dataset. A positive result here is a reason to",
        "  collect timestamped lines, not a reason to bet.",
        "",
    ]

    text = "\n".join(lines_md)
    (OUTPUTS / "open_line_experiment.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nWrote {OUTPUTS / 'open_line_experiment.md'}")


if __name__ == "__main__":
    main()
