"""Historical NFL opening lines from the Sportsbook Reviews archive.

The archive publishes one HTML table per season.  Each game is two rows (away
and home), but the four line cells are not in a fixed order: some games put
both totals on one row and both spreads on the other, others interleave them
(for example ``total_open`` and ``spread_close`` on the away row).  The parser
therefore reads all four values and uses two invariants:

* a game total is always larger than its spread, so the two largest values are
  the totals and the two smallest are the spreads;
* the closing values are known from nflverse, so the value closer to the known
  close is the close and the other value is the open.

That keeps the parser independent of column order and of the archive's
occasionally inconsistent spread sign.  Opening spreads are returned as
magnitudes; :func:`open_lines_for_games` orients them with the closing line,
which is almost always on the same side of zero.

The archive is static (it stopped updating after the 2021 season), so parsed
seasons are cached as parquet.  Pass ``force=True`` to re-download.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

from .config import RAW

ARCHIVE_BASE = "https://www.sportsbookreviewsonline.com/scoresoddsarchives"
CACHE_DIR = RAW / "odds_archive"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

# The archive uses full city names with no spaces; a few spellings vary by
# season.  Keys are the raw strings, values are nflverse abbreviations.
TEAM_ALIASES: dict[str, str] = {
    "Arizona": "ARI",
    "Atlanta": "ATL",
    "Baltimore": "BAL",
    "Buffalo": "BUF",
    "Carolina": "CAR",
    "Chicago": "CHI",
    "Cincinnati": "CIN",
    "Cleveland": "CLE",
    "Dallas": "DAL",
    "Denver": "DEN",
    "Detroit": "DET",
    "GreenBay": "GB",
    "Houston": "HOU",
    "Indianapolis": "IND",
    "Jacksonville": "JAX",
    "KCChiefs": "KC",
    "Kansas": "KC",
    "KansasCity": "KC",
    "LAChargers": "LAC",
    "LARams": "LA",
    "LVRaiders": "LV",
    "LasVegas": "LV",
    "Miami": "MIA",
    "Minnesota": "MIN",
    "NYGiants": "NYG",
    "NYJets": "NYJ",
    "NewEngland": "NE",
    "NewOrleans": "NO",
    "Oakland": "OAK",
    "Philadelphia": "PHI",
    "Pittsburgh": "PIT",
    "SanFrancisco": "SF",
    "Seattle": "SEA",
    "Tampa": "TB",
    "TampaBay": "TB",
    "Tennessee": "TEN",
    "Washingtom": "WAS",
    "Washington": "WAS",
}


def season_url(season: int) -> str:
    """Archive URL for a season, e.g. 2021 -> ``nfl-odds-2021-22``."""
    return f"{ARCHIVE_BASE}/nfl-odds-{season}-{str(season + 1)[-2:]}"


def _to_float(value: object) -> float:
    text = str(value).strip().replace("½", ".5")
    if text.lower() in {"", "nl", "nan", "none"}:
        return float("nan")
    if text.lower() == "pk":
        return 0.0
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _cells(row_html: str) -> list[str]:
    cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, re.S | re.I)
    return [re.sub(r"<[^>]+>", "", cell).strip() for cell in cells]


def parse_season(html: str, start_year: int) -> pd.DataFrame:
    """Parse one season page into one row per game.

    Returns the four line values in *value order* (two totals, two spreads),
    not column order, because the archive's layout changes between games.
    """
    tables = re.findall(r"<table.*?</table>", html, re.S | re.I)
    if not tables:
        raise ValueError("no table found in season page")
    rows = re.findall(r"<tr.*?</tr>", tables[0], re.S | re.I)[1:]
    records = [_cells(row) for row in rows]
    records = [row for row in records if len(row) >= 13]

    parsed: list[dict] = []
    for i in range(0, len(records) - 1, 2):
        away_row, home_row = records[i], records[i + 1]
        if away_row[2] not in {"V", "N"} or home_row[2] not in {"H", "N"}:
            continue

        date = away_row[0]
        month, day = int(date[:-2]), int(date[-2:])
        year = start_year if month >= 8 else start_year + 1

        raw = [
            _to_float(away_row[9]),
            _to_float(away_row[10]),
            _to_float(home_row[9]),
            _to_float(home_row[10]),
        ]
        if not all(np.isfinite(raw)):
            continue

        magnitudes = sorted(abs(value) for value in raw)
        parsed.append(
            {
                "season": start_year,
                "date": pd.Timestamp(year=year, month=month, day=day),
                "away": TEAM_ALIASES.get(away_row[3], away_row[3]),
                "home": TEAM_ALIASES.get(home_row[3], home_row[3]),
                "away_score": _to_float(away_row[8]),
                "home_score": _to_float(home_row[8]),
                "total_1": magnitudes[2],
                "total_2": magnitudes[3],
                "spread_1": magnitudes[0],
                "spread_2": magnitudes[1],
                "home_moneyline": _to_float(home_row[11]),
            }
        )
    return pd.DataFrame(parsed)


def fetch_season(season: int, force: bool = False) -> pd.DataFrame:
    """Download and cache one season, or read the cached parse."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"season_{season}.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)

    response = requests.get(
        season_url(season), headers={"User-Agent": USER_AGENT}, timeout=60
    )
    response.raise_for_status()
    frame = parse_season(response.text, season)
    frame.to_parquet(path, index=False)
    return frame


def load_odds_archive(
    seasons: Iterable[int] = (2018, 2019, 2020, 2021), force: bool = False
) -> pd.DataFrame:
    """Parsed archive rows for several seasons, concatenated."""
    frames = [fetch_season(int(season), force=force) for season in seasons]
    return pd.concat(frames, ignore_index=True)


def _assign(close_a: float, close_b: float, target: float) -> tuple[float, float]:
    """Return ``(close, open)`` given the two values and the known close."""
    if abs(close_a - target) <= abs(close_b - target):
        return close_a, close_b
    return close_b, close_a


def assign_open_close(odds: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Join the archive to games and split each market into open and close.

    ``games`` must have ``game_id, season, gameday, home_team, away_team,
    spread_line, total_line``.  The archive's close is matched to the known
    nflverse close; the other value becomes the open.
    """
    required = {
        "game_id",
        "season",
        "gameday",
        "home_team",
        "away_team",
        "spread_line",
        "total_line",
    }
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"games missing columns: {sorted(missing)}")

    merged = odds.merge(
        games[
            [
                "game_id",
                "season",
                "week",
                "gameday",
                "home_team",
                "away_team",
                "spread_line",
                "total_line",
            ]
        ],
        left_on=["season", "date", "home", "away"],
        right_on=["season", "gameday", "home_team", "away_team"],
        how="inner",
    )
    if merged.empty:
        return merged

    total_close, total_open = [], []
    spread_close, spread_open = [], []
    for row in merged.itertuples(index=False):
        tc, to = _assign(row.total_1, row.total_2, row.total_line)
        sc, so = _assign(row.spread_1, row.spread_2, abs(row.spread_line))
        total_close.append(tc)
        total_open.append(to)
        spread_close.append(sc)
        spread_open.append(so)

    merged["total_close_archive"] = total_close
    merged["total_open"] = total_open
    merged["spread_close_archive"] = spread_close
    merged["spread_open"] = spread_open
    merged["spread_close_abs"] = merged["spread_line"].abs()
    return merged


def open_lines_for_games(
    games: pd.DataFrame,
    seasons: Iterable[int] = (2018, 2019, 2020, 2021),
    force: bool = False,
    drop_invalid: bool = True,
) -> pd.DataFrame:
    """Opening lines for ``games``, one row per matched game.

    The returned ``spread_open_home`` is signed like nflverse's ``spread_line``
    (negative means the home team is favoured).  The archive only publishes the
    magnitude, so the sign is taken from the closing line.  If the close is a
    pick'em, the archive's home moneyline is used as a fallback.
    """
    odds = load_odds_archive(seasons, force=force)
    out = assign_open_close(odds, games)
    if out.empty:
        return out

    close_sign = np.sign(out["spread_line"])
    ml_sign = np.where(
        out["home_moneyline"].notna(), -np.sign(out["home_moneyline"]), np.nan
    )
    sign = np.where(close_sign != 0, close_sign, ml_sign)
    sign = pd.Series(sign, index=out.index).fillna(0.0)
    out["spread_open_home"] = sign * out["spread_open"]

    # Quality gates.  A close that disagrees with nflverse usually means the
    # archive row was mis-scraped; an implausible open usually means a spread
    # value was mistaken for a total.
    valid = (
        out["total_open"].between(30.0, 70.0)
        & out["spread_open"].between(0.0, 25.0)
        & (out["total_close_archive"] - out["total_line"]).abs().le(1.0)
        & (out["spread_close_archive"] - out["spread_close_abs"]).abs().le(1.0)
        & (out["total_open"] - out["total_close_archive"]).abs().le(12.0)
        & (out["spread_open"] - out["spread_close_archive"]).abs().le(12.0)
    )
    out["valid"] = valid
    if drop_invalid:
        out = out[out["valid"]].copy()
    return out.reset_index(drop=True)
