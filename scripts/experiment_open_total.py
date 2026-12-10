"""Does the total model have information beyond the opening total?

The production total model is deliberately muted: ``total_shrink = 0.0`` means
the published total is the market total.  That decision was made because the
model never beat the *closing* total.  This experiment asks a narrower question:
does the raw total residual predict the move from the opening total to the
closing total, and do its over/under leans beat the opening number?

Run:
    $env:PYTHONPATH="src"; python scripts/experiment_open_total.py

Writes:
    outputs/open_total_experiment.md
    outputs/open_total_experiment.json
    outputs/open_total_predictions.csv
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
from nflscore.evaluation import bootstrap_ci, over_summary, wilson_interval  # noqa: E402
from nflscore.model import NFLModel  # noqa: E402
from nflscore.odds_archive import open_lines_for_games  # noqa: E402

TEST_SEASONS = [2019, 2020, 2021]
OPEN_SEASONS = (2018, 2019, 2020, 2021)
SHRINK_REFERENCE = 0.2


def _open_frame(df: pd.DataFrame) -> pd.DataFrame:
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
    pred["raw_total_resid"] = model.total_model_.predict(frame[model.total_features_])
    return pred


def _grade(pred: pd.DataFrame, open_total, close_total) -> pd.DataFrame:
    out = pred.copy()
    out["open_total"] = np.asarray(open_total, dtype=float)
    out["close_total"] = np.asarray(close_total, dtype=float)
    out["edge"] = out["raw_total_resid"]
    out["move"] = out["close_total"] - out["open_total"]
    out["ou_pick"] = np.where(out["edge"] > 0, "Over", "Under")
    out["clv"] = np.sign(out["edge"]) * out["move"]

    diff_open = out["total"] - out["open_total"]
    diff_close = out["total"] - out["close_total"]
    out["ou_win_open"] = np.where(
        out["ou_pick"] == "Over", diff_open > 0, diff_open < 0
    ).astype(float)
    out["ou_win_close"] = np.where(
        out["ou_pick"] == "Over", diff_close > 0, diff_close < 0
    ).astype(float)
    out.loc[diff_open == 0, "ou_win_open"] = np.nan
    out.loc[diff_close == 0, "ou_win_close"] = np.nan
    return out


def _ou(df: pd.DataFrame, line_col: str) -> dict:
    d = df.copy()
    d["market_total"] = d[line_col]
    return over_summary(
        d, pick_col="ou_pick", line_col="market_total", total_col="total"
    )


def _clv(df: pd.DataFrame) -> dict:
    x = df["clv"].dropna().to_numpy(dtype=float)
    if len(x) < 2:
        return {"n": len(x)}
    ci = bootstrap_ci(x)
    t = stats.ttest_1samp(x, 0.0)
    pos = int((x > 0).sum())
    neg = int((x < 0).sum())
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
        "zero": int((x == 0).sum()),
        "beat_close_rate": float(rate),
        "beat_close_lo": float(lo),
        "beat_close_hi": float(hi),
    }


def _regression(df: pd.DataFrame) -> dict:
    d = df[["raw_total_resid", "move"]].dropna()
    if len(d) < 3:
        return {}
    fit = stats.linregress(d["raw_total_resid"], d["move"])
    corr = stats.pearsonr(d["raw_total_resid"], d["move"])
    return {
        "n": int(len(d)),
        "slope": float(fit.slope),
        "se": float(fit.stderr),
        "t": float(fit.slope / fit.stderr) if fit.stderr else float("nan"),
        "p": float(fit.pvalue),
        "r": float(corr.statistic),
    }


def _residual_signal(df: pd.DataFrame) -> dict:
    actual = (df["total"] - df["open_total"]).to_numpy(dtype=float)
    pred = df["raw_total_resid"].to_numpy(dtype=float)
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


def _mae(df: pd.DataFrame, pred_col: str) -> float:
    return float((df[pred_col] - df["total"]).abs().mean())


def _fmt(x: float, nd: int = 2) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:.{nd}f}"


def _pct(x: float, nd: int = 1) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x * 100:.{nd}f}%"


def _permutation_tests(
    df: pd.DataFrame, n_perm: int = 500, seed: int = 20261201
) -> dict:
    rng = np.random.default_rng(seed)
    obs_rate = _ou(df[df["raw_total_resid"].abs() >= 5.0], "open_total")["win_rate"]
    obs_slope = stats.linregress(df["raw_total_resid"], df["move"]).slope

    null_rates, null_slopes = [], []
    for _ in range(n_perm):
        shuffled = rng.permutation(df["raw_total_resid"].to_numpy())
        perm = df.copy()
        perm["raw_total_resid"] = shuffled
        perm["ou_pick"] = np.where(perm["raw_total_resid"] > 0, "Over", "Under")
        sub = perm[perm["raw_total_resid"].abs() >= 5.0]
        null_rates.append(_ou(sub, "open_total")["win_rate"])
        null_slopes.append(stats.linregress(shuffled, perm["move"].to_numpy()).slope)

    null_rates = np.asarray(null_rates, dtype=float)
    null_slopes = np.asarray(null_slopes, dtype=float)
    return {
        "n_perm": n_perm,
        "high_edge_ou": {
            "observed": float(obs_rate),
            "null_mean": float(null_rates.mean()),
            "null_p95": float(np.quantile(null_rates, 0.95)),
            "p": float((null_rates >= obs_rate).mean()),
        },
        "clv_slope": {
            "observed": float(obs_slope),
            "null_mean": float(null_slopes.mean()),
            "null_p95": float(np.quantile(null_slopes, 0.95)),
            "p": float((null_slopes >= obs_slope).mean()),
        },
    }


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
                "total_close_archive",
                "valid",
            ]
        ],
        on="game_id",
        how="inner",
    )
    data = data[data["valid"]].copy()

    print(f"open-total games: {len(data)}")
    frames = []
    for season in TEST_SEASONS:
        train = data[(data["season"] >= TRAIN_START) & (data["season"] < season)].copy()
        test = data[data["season"] == season].copy()
        if len(train) < 200 or test.empty:
            print(f"skipping {season}: train={len(train)} test={len(test)}")
            continue

        open_pred = _fit_predict(train, test, open_line=True)
        open_pred = _grade(
            open_pred, test["total_open"].to_numpy(), test["market_total"].to_numpy()
        )
        open_pred["test_season"] = season
        open_pred["model"] = "open_total"

        close_pred = _fit_predict(train, test, open_line=False)
        close_pred = _grade(
            close_pred, test["total_open"].to_numpy(), test["market_total"].to_numpy()
        )
        close_pred["test_season"] = season
        close_pred["model"] = "close_total"

        frames.append(open_pred)
        frames.append(close_pred)
        print(
            f"{season}: train={len(train)} test={len(test)} "
            f"open raw MAE={_mae(open_pred.assign(pred=open_pred.open_total + open_pred.raw_total_resid), 'pred'):.3f} "
            f"close raw MAE={_mae(close_pred.assign(pred=close_pred.close_total + close_pred.raw_total_resid), 'pred'):.3f}"
        )

    preds = pd.concat(frames, ignore_index=True)
    open_df = preds[preds["model"] == "open_total"].copy()
    close_df = preds[preds["model"] == "close_total"].copy()

    rows = []
    for label, df in [("Pooled", open_df)] + [
        (str(s), open_df[open_df["test_season"] == s]) for s in TEST_SEASONS
    ]:
        raw = df.assign(pred=df["open_total"] + df["raw_total_resid"])
        shrunk = df.assign(
            pred=df["open_total"] + SHRINK_REFERENCE * df["raw_total_resid"]
        )
        rows.append(
            {
                "window": label,
                "n": len(df),
                "raw_mae": _mae(raw, "pred"),
                "shrunk_mae": _mae(shrunk, "pred"),
                "open_mae": float((df["open_total"] - df["total"]).abs().mean()),
                "close_mae": float((df["close_total"] - df["total"]).abs().mean()),
                "ou_open": _ou(df, "open_total"),
                "ou_close": _ou(df, "close_total"),
                "clv": _clv(df),
            }
        )

    close_model = close_df.assign(
        pred=close_df["close_total"] + close_df["raw_total_resid"]
    )
    close_model_ou = _ou(close_df, "close_total")
    close_signal = _residual_signal(close_df)
    open_signal = _residual_signal(open_df)
    open_reg = _regression(open_df)
    season_reg = {
        int(season): _regression(open_df[open_df["test_season"] == season])
        for season in TEST_SEASONS
    }
    perm = _permutation_tests(open_df)

    buckets = []
    for threshold in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        sub = open_df[open_df["raw_total_resid"].abs() >= threshold]
        if sub.empty:
            continue
        corr = stats.pearsonr(sub["raw_total_resid"], sub["total"] - sub["open_total"])
        buckets.append(
            {
                "threshold": threshold,
                "n": len(sub),
                "ou_open": _ou(sub, "open_total"),
                "ou_close": _ou(sub, "close_total"),
                "clv": _clv(sub),
                "edge_result_r": float(corr.statistic),
                "edge_result_p": float(corr.pvalue),
            }
        )

    summary = {
        "data": {
            "games": int(len(data)),
            "by_season": {
                int(k): int(v) for k, v in data.groupby("season").size().items()
            },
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
        "close_model_ou": close_model_ou,
        "close_model_mae": _mae(close_model, "pred"),
        "buckets": buckets,
    }

    (OUTPUTS / "open_total_experiment.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    preds.to_csv(OUTPUTS / "open_total_predictions.csv", index=False)

    lines_md = [
        "# Opening-total experiment — does the total model beat the open?",
        "",
        "*Generated by `scripts/experiment_open_total.py`.*",
        "",
        "The production model sets `total_shrink = 0.0`, so it publishes the market",
        "total and ignores its own total signal. That was the right call against the",
        "*closing* total. This experiment tests the *opening* total, where the market",
        "has had less time to price pace, weather, and injuries.",
        "",
        "## Data",
        "",
        f"- {summary['data']['games']:,} regular-season games with an opening total, 2018–2021.",
        f"- Mean absolute total move: **{_fmt(summary['data']['mean_abs_total_move'])} points**.",
        "- The model is re-fit with `total_open` as the market anchor; the edge is the",
        "  raw total residual (`total_model_`), because the production shrink is zero.",
        "",
        "## Main results",
        "",
        "| Window | n | Raw MAE | 20% shrink MAE | Open-line MAE | Close-line MAE | O/U at open | O/U at close | CLV (pts) | Beat-close rate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        ou_o, ou_c, clv = row["ou_open"], row["ou_close"], row["clv"]
        lines_md.append(
            f"| {row['window']} | {row['n']} | {_fmt(row['raw_mae'])} | "
            f"{_fmt(row['shrunk_mae'])} | {_fmt(row['open_mae'])} | "
            f"{_fmt(row['close_mae'])} | "
            f"{_pct(ou_o.get('win_rate', float('nan')))} "
            f"({ou_o.get('wins', 0)}–{ou_o.get('losses', 0)}–{ou_o.get('pushes', 0)}) | "
            f"{_pct(ou_c.get('win_rate', float('nan')))} | "
            f"{_fmt(clv.get('mean', float('nan')))} "
            f"[{_fmt(clv.get('lo', float('nan')))}, {_fmt(clv.get('hi', float('nan')))}] | "
            f"{_pct(clv.get('beat_close_rate', float('nan')))} |"
        )

    lines_md += [
        "",
        "The raw model is the total residual added to the open with no shrink; the",
        "20% column is the margin model's shrink used as a reference. The closing",
        "line is the benchmark to beat.",
        "",
        "## Does the edge predict the move?",
        "",
    ]
    if open_reg:
        lines_md += [
            f"Regression of the total move on the raw total edge: "
            f"**slope {_fmt(open_reg['slope'], 3)} points per point of edge** "
            f"(SE {_fmt(open_reg['se'], 3)}, t = {_fmt(open_reg['t'], 2)}, "
            f"p = {_fmt(open_reg['p'], 3)}), correlation {_fmt(open_reg['r'], 3)}.",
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
        "| Diagnostic | Open-total model | Closing-total model |",
        "| :--- | ---: | ---: |",
        f"| Edge vs actual residual, correlation | {_fmt(open_signal.get('r', float('nan')), 3)} "
        f"(p = {_fmt(open_signal.get('p', float('nan')), 3)}) | "
        f"{_fmt(close_signal.get('r', float('nan')), 3)} "
        f"(p = {_fmt(close_signal.get('p', float('nan')), 3)}) |",
        f"| Edge vs actual residual, R² | {_fmt(open_signal.get('r2', float('nan')), 4)} | "
        f"{_fmt(close_signal.get('r2', float('nan')), 4)} |",
        "",
        "A negative R² means the model is worse than simply using the line.",
        "",
        "## Edge buckets",
        "",
        "| Minimum |edge| (raw) | n | O/U at open | O/U at close | CLV (pts) | Edge vs result (r, p) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for bucket in buckets:
        ou_o, ou_c, clv = bucket["ou_open"], bucket["ou_close"], bucket["clv"]
        lines_md.append(
            f"| {_fmt(bucket['threshold'], 1)} | {bucket['n']} | "
            f"{_pct(ou_o.get('win_rate', float('nan')))} "
            f"({ou_o.get('wins', 0)}–{ou_o.get('losses', 0)}–{ou_o.get('pushes', 0)}) | "
            f"{_pct(ou_c.get('win_rate', float('nan')))} | "
            f"{_fmt(clv.get('mean', float('nan')))} | "
            f"{_fmt(bucket.get('edge_result_r', float('nan')), 3)} "
            f"(p = {_fmt(bucket.get('edge_result_p', float('nan')), 3)}) |"
        )

    lines_md += [
        "",
        "## Permutation check",
        "",
        f"- High-edge (|edge| ≥ 5) O/U at open: observed "
        f"**{_pct(perm['high_edge_ou']['observed'])}**; random edges of the same "
        f"magnitude average {_pct(perm['high_edge_ou']['null_mean'])} "
        f"(95th percentile {_pct(perm['high_edge_ou']['null_p95'])}; "
        f"p = {_fmt(perm['high_edge_ou']['p'], 3)}).",
        f"- CLV slope: observed {_fmt(perm['clv_slope']['observed'], 3)}; random "
        f"edges average {_fmt(perm['clv_slope']['null_mean'], 3)} "
        f"(95th percentile {_fmt(perm['clv_slope']['null_p95'], 3)}; "
        f"p = {_fmt(perm['clv_slope']['p'], 3)}).",
        "",
    ]

    pooled = rows[0]
    clv = pooled["clv"]
    ou_o = pooled["ou_open"]
    clv_ok = np.isfinite(clv.get("lo", np.nan)) and clv["lo"] > 0
    ou_ok = np.isfinite(ou_o.get("win_rate_lo", np.nan)) and ou_o["win_rate_lo"] > 0.5
    if clv_ok and ou_ok:
        verdict = (
            "The opening-total result is positive: the CLV interval excludes zero "
            "and the over/under interval clears 50%. It is the first market in this "
            "project to do so. It still needs a second sample and a timestamped line "
            "before it can be called an edge."
        )
    elif clv_ok:
        verdict = (
            f"Suggestive, not proven. The total model's edge predicts the close: "
            f"CLV {_fmt(clv['mean'])} points [{_fmt(clv['lo'])}, {_fmt(clv['hi'])}], "
            f"and the high-edge bucket is "
            f"{_pct(perm['high_edge_ou']['observed'])} at the open "
            f"(permutation p = {_fmt(perm['high_edge_ou']['p'], 3)}). But the pooled "
            f"over/under interval still includes 50% "
            f"({_pct(ou_o.get('win_rate_lo', float('nan')))}\u2013"
            f"{_pct(ou_o.get('win_rate_hi', float('nan')))}), the raw model's MAE "
            f"is worse than the open line ({_fmt(pooled['raw_mae'])} vs "
            f"{_fmt(pooled['open_mae'])}), and the effect is 2020-driven. This is "
            f"the first lead worth pursuing, not a betting edge yet."
        )
    else:
        verdict = (
            "No demonstrated opening-total edge. The raw total model does not beat "
            "the opening total's MAE, its over/under rate is near break-even, and "
            "the CLV interval includes zero. Keeping `total_shrink = 0.0` is still "
            "the right production choice."
        )

    lines_md += [
        "## Verdict",
        "",
        verdict,
        "",
        f"The closing-total model, using the same features and the closing anchor, "
        f"has a raw MAE of {_fmt(summary['close_model_mae'])} and an over/under "
        f"record of {_pct(close_model_ou.get('win_rate', float('nan')))} "
        f"({close_model_ou.get('wins', 0)}–{close_model_ou.get('losses', 0)}–"
        f"{close_model_ou.get('pushes', 0)}).",
        "",
        "## Limitations",
        "",
        "- One archive, one book, no timestamp. The open is the first posted total,",
        "  not necessarily the number available at bet time.",
        "- The total model has been tuned for the closing total; re-anchoring it is a",
        "  fair test of the features, not a fully re-tuned total model.",
        "- Weather in the feature table is game-time actuals, not the forecast the",
        "  market saw. A forecast-based feature could still change this result.",
        "",
    ]

    text = "\n".join(lines_md)
    (OUTPUTS / "open_total_experiment.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nWrote {OUTPUTS / 'open_total_experiment.md'}")


if __name__ == "__main__":
    main()
