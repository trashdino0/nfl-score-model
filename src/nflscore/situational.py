"""Pre-game context features: travel, rest spots, coaches, and referees.

Everything in this module is known before kickoff:

* travel is derived from stadium coordinates and the schedule,
* coach flags come from each team-season's coach history,
* referee tendencies use only that referee's *earlier* games.

The module is deliberately independent of ``features.py`` so the logic can be
unit-tested without building the full play-by-play state.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

# Stadium metadata: id -> (latitude, longitude, UTC offset, country).
# Coordinates are approximate city-centre values; they only need to be accurate
# enough for travel distance and time-zone shifts, not for GPS.
STADIUM_INFO: dict[str, tuple[float, float, int, str]] = {
    # NFL
    "ATL00": (33.7573, -84.4008, -5, "USA"),
    "ATL97": (33.7554, -84.4008, -5, "USA"),
    "BAL00": (39.2780, -76.6227, -5, "USA"),
    "BOS00": (42.0909, -71.2643, -5, "USA"),
    "BUF00": (42.7738, -78.7870, -5, "USA"),
    "CAR00": (35.2258, -80.8528, -5, "USA"),
    "CHI98": (41.8623, -87.6167, -6, "USA"),
    "CIN00": (39.0955, -84.5161, -5, "USA"),
    "CLE00": (41.5061, -81.6995, -5, "USA"),
    "DAL00": (32.7473, -97.0945, -6, "USA"),
    "DEN00": (39.7439, -105.0201, -7, "USA"),
    "DET00": (42.3400, -83.0456, -5, "USA"),
    "GNB00": (44.5013, -88.0622, -6, "USA"),
    "HOU00": (29.6847, -95.4107, -6, "USA"),
    "IND00": (39.7601, -86.1639, -5, "USA"),
    "JAX00": (30.3239, -81.6373, -5, "USA"),
    "KAN00": (39.0489, -94.4839, -6, "USA"),
    "LAX01": (33.9535, -118.3392, -8, "USA"),
    "LAX97": (33.8644, -118.2611, -8, "USA"),
    "LAX99": (34.0141, -118.2879, -8, "USA"),
    "MIA00": (25.9580, -80.2389, -5, "USA"),
    "MIN01": (44.9738, -93.2575, -6, "USA"),
    "MIN98": (44.9765, -93.2240, -6, "USA"),
    "NAS00": (36.1665, -86.7713, -6, "USA"),
    "NOR00": (29.9511, -90.0812, -6, "USA"),
    "NYC01": (40.8135, -74.0745, -5, "USA"),
    "OAK00": (37.7516, -122.2005, -8, "USA"),
    "PHI00": (39.9008, -75.1675, -5, "USA"),
    "PHO00": (33.5276, -112.2626, -7, "USA"),
    "PIT00": (40.4468, -80.0158, -5, "USA"),
    "SDG00": (32.7831, -117.1196, -8, "USA"),
    "SEA00": (47.5952, -122.3316, -8, "USA"),
    "SFO01": (37.4033, -121.9694, -8, "USA"),
    "STL00": (38.6328, -90.1885, -6, "USA"),
    "TAM00": (27.9759, -82.5033, -5, "USA"),
    "VEG00": (36.0909, -115.1833, -8, "USA"),
    "WAS00": (38.9077, -76.8645, -5, "USA"),
    # International / neutral sites
    "LON00": (51.5560, -0.2795, 0, "UK"),
    "LON01": (51.4560, -0.3415, 0, "UK"),
    "LON02": (51.6043, -0.0665, 0, "UK"),
    "MEX00": (19.3029, -99.1505, -6, "Mexico"),
    "SAO00": (-23.5454, -46.4744, -3, "Brazil"),
    "RIO00": (-22.9121, -43.2302, -3, "Brazil"),
    "FRA00": (50.0686, 8.6455, 1, "Germany"),
    "GER00": (48.2188, 11.6247, 1, "Germany"),
    "MUN01": (48.2188, 11.6247, 1, "Germany"),
    "MAD01": (40.4531, -3.6883, 1, "Spain"),
    "PAR00": (48.9245, 2.3601, 1, "France"),
    "MEL00": (-37.8199, 144.9834, 10, "Australia"),
}

# Some games are filed under their usual stadium id while the venue name shows
# the actual site (for example a Jaguars "home" game at Tottenham).  The name
# override takes precedence over the id.
STADIUM_NAME_OVERRIDES: dict[str, str] = {
    "Tottenham Hotspur Stadium": "LON02",
    "Tottenham Stadium": "LON02",
    "Wembley Stadium": "LON00",
    "Twickenham Stadium": "LON01",
    "Estadio Banorte": "MEX00",
    "Azteca Stadium": "MEX00",
    "Arena Corinthians": "SAO00",
    "Maracana Stadium": "RIO00",
    "Deutsche Bank Park": "FRA00",
    "Allianz Arena": "GER00",
    "FC Bayern Munich Stadium": "MUN01",
    "Bernabeu": "MAD01",
    "Stade de France": "PAR00",
    "Melbourne Cricket Ground": "MEL00",
}

_SHRINK_GAMES = 20.0


def haversine_miles(lat1, lon1, lat2, lon2):
    """Great-circle distance in miles, vectorised over numpy inputs."""
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lon1 = np.radians(np.asarray(lon1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 3958.8 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def stadium_info(
    stadium_id: object, stadium: object
) -> tuple[float, float, int, str] | None:
    """Look up a stadium, preferring an explicit venue-name override."""
    name = str(stadium).strip() if pd.notna(stadium) else ""
    if name in STADIUM_NAME_OVERRIDES:
        return STADIUM_INFO[STADIUM_NAME_OVERRIDES[name]]
    if isinstance(stadium_id, str) and stadium_id in STADIUM_INFO:
        return STADIUM_INFO[stadium_id]
    return None


def _kickoff_hour(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    match = re.match(r"^\s*(\d{1,2}):(\d{2})", str(value))
    if not match:
        return float("nan")
    return int(match.group(1)) + int(match.group(2)) / 60.0


def _team_game_rows(games: pd.DataFrame) -> pd.DataFrame:
    """One row per team-game, with the venue and kickoff metadata attached."""
    base_cols = [
        "game_id",
        "season",
        "week",
        "gameday",
        "weekday",
        "gametime",
        "stadium_id",
        "stadium",
        "location",
    ]
    home = games[base_cols + ["home_team", "away_team", "home_rest"]].copy()
    home = home.rename(
        columns={"home_team": "team", "away_team": "opponent", "home_rest": "rest"}
    )
    home["is_home"] = True

    away = games[base_cols + ["away_team", "home_team", "away_rest"]].copy()
    away = away.rename(
        columns={"away_team": "team", "home_team": "opponent", "away_rest": "rest"}
    )
    away["is_home"] = False

    rows = pd.concat([home, away], ignore_index=True)
    rows["rest"] = pd.to_numeric(rows["rest"], errors="coerce")

    info = [
        stadium_info(sid, name)
        for sid, name in zip(rows["stadium_id"], rows["stadium"])
    ]
    rows["lat"] = [item[0] if item else np.nan for item in info]
    rows["lon"] = [item[1] if item else np.nan for item in info]
    rows["tz"] = [item[2] if item else np.nan for item in info]
    rows["country"] = [item[3] if item else "" for item in info]
    rows["kickoff_local"] = rows["gametime"].map(_kickoff_hour)
    return rows


def build_travel_features(games: pd.DataFrame) -> pd.DataFrame:
    """Travel distance, body-clock shift, road streak, and schedule spots."""
    rows = _team_game_rows(games)

    # A team's home base is its most common true home venue that season.  The
    # median coordinates are robust to a one-off alternate stadium.
    true_home = rows[rows["is_home"] & (rows["location"] != "Neutral")]
    base = true_home.groupby(["season", "team"], as_index=False).agg(
        base_lat=("lat", "median"), base_lon=("lon", "median"), base_tz=("tz", "median")
    )
    rows = rows.merge(base, on=["season", "team"], how="left")

    # Fall back to the first available venue only for teams with no true home
    # game in the sample.  Do not overwrite a valid home base with a neutral
    # site: a team whose opener is overseas still has a home stadium.
    missing = rows["base_lat"].isna()
    if missing.any():
        fallback = (
            rows.dropna(subset=["lat", "lon"])
            .groupby(["season", "team"], as_index=False)
            .agg(
                fallback_lat=("lat", "first"),
                fallback_lon=("lon", "first"),
                fallback_tz=("tz", "first"),
            )
        )
        rows = rows.merge(fallback, on=["season", "team"], how="left")
        rows["base_lat"] = rows["base_lat"].fillna(rows["fallback_lat"])
        rows["base_lon"] = rows["base_lon"].fillna(rows["fallback_lon"])
        rows["base_tz"] = rows["base_tz"].fillna(rows["fallback_tz"])
        rows = rows.drop(columns=["fallback_lat", "fallback_lon", "fallback_tz"])

    rows = rows.sort_values(["season", "team", "gameday", "game_id"]).reset_index(
        drop=True
    )

    home_game = rows["is_home"] & (rows["location"] != "Neutral")
    rows["travel_miles"] = haversine_miles(
        rows["base_lat"], rows["base_lon"], rows["lat"], rows["lon"]
    )
    rows.loc[home_game, "travel_miles"] = 0.0
    rows["tz_shift"] = (rows["tz"] - rows["base_tz"]).fillna(0.0)
    rows.loc[home_game, "tz_shift"] = 0.0
    rows["body_clock"] = rows["kickoff_local"] - rows["tz_shift"]
    rows["early_body_clock"] = (rows["body_clock"] < 11.0).astype(float)
    rows.loc[rows["body_clock"].isna(), "early_body_clock"] = np.nan
    rows["off_bye"] = (rows["rest"] >= 10).astype(float)

    # Consecutive road games, counting neutral-site "home" games as travel.
    is_road = (~rows["is_home"]) | (rows["location"] == "Neutral")
    rows["is_road"] = is_road.astype(int)
    streak = pd.Series(0, index=rows.index, dtype=float)
    for _, idx in rows.groupby(["season", "team"], sort=False).groups.items():
        run = 0
        for i in idx:
            if rows.at[i, "is_road"]:
                run += 1
            else:
                run = 0
            streak.at[i] = run
    rows["consecutive_road"] = streak

    rows["is_international"] = (
        rows["country"].ne("") & rows["country"].ne("USA")
    ).astype(float)
    rows["neutral_site"] = (rows["location"] == "Neutral").astype(float)
    rows["is_thursday"] = (rows["weekday"] == "Thursday").astype(float)
    rows["is_monday"] = (rows["weekday"] == "Monday").astype(float)
    rows["is_saturday"] = (rows["weekday"] == "Saturday").astype(float)
    rows["is_primetime"] = (
        (rows["weekday"].isin(["Thursday", "Monday"]))
        | ((rows["weekday"] == "Sunday") & (rows["kickoff_local"] >= 19.0))
    ).astype(float)

    home = rows[rows["is_home"]].set_index("game_id")
    away = rows[~rows["is_home"]].set_index("game_id")
    out = pd.DataFrame({"game_id": games["game_id"].to_numpy()})
    out = out.set_index("game_id")

    for col in [
        "travel_miles",
        "tz_shift",
        "consecutive_road",
        "body_clock",
        "early_body_clock",
        "off_bye",
    ]:
        out[f"home_{col}"] = home[col]
        out[f"away_{col}"] = away[col]
        out[f"{col}_diff"] = out[f"home_{col}"] - out[f"away_{col}"]

    for col in [
        "is_international",
        "neutral_site",
        "is_thursday",
        "is_monday",
        "is_saturday",
        "is_primetime",
    ]:
        out[col] = home[col]

    meta = games.set_index("game_id").loc[out.index]
    out["is_high_altitude"] = (
        (meta["home_team"] == "DEN") | (meta["stadium_id"] == "MEX00")
    ).astype(float)
    return out.reset_index()


def build_coach_features(games: pd.DataFrame) -> pd.DataFrame:
    """Coach continuity: new coach, tenure, and in-season change flags."""
    long = pd.concat(
        [
            games[["game_id", "season", "gameday", "home_team", "home_coach"]].rename(
                columns={"home_team": "team", "home_coach": "coach"}
            ),
            games[["game_id", "season", "gameday", "away_team", "away_coach"]].rename(
                columns={"away_team": "team", "away_coach": "coach"}
            ),
        ],
        ignore_index=True,
    ).dropna(subset=["coach"])
    long = long.sort_values(["season", "gameday", "game_id"])

    def _mode(series: pd.Series) -> object:
        values = series.mode()
        return values.iloc[0] if not values.empty else np.nan

    team_season = (
        long.groupby(["season", "team"], as_index=False)
        .agg(
            coach=("coach", _mode),
            first_coach=("coach", "first"),
            last_coach=("coach", "last"),
        )
        .sort_values(["team", "season"])
    )
    previous = team_season.groupby("team")["coach"].shift(1)
    team_season["new_coach"] = (team_season["coach"] != previous).astype(float)
    team_season.loc[previous.isna(), "new_coach"] = np.nan

    tenure_rows = []
    for team, group in team_season.groupby("team", sort=False):
        run = 0
        previous_coach = None
        for row in group.sort_values("season").itertuples(index=False):
            run = run + 1 if row.coach == previous_coach else 1
            tenure_rows.append((team, int(row.season), float(run)))
            previous_coach = row.coach
    tenure = pd.DataFrame(tenure_rows, columns=["team", "season", "coach_tenure"])
    team_season = team_season.merge(tenure, on=["team", "season"], how="left")

    home = team_season.rename(
        columns={
            "team": "home_team",
            "coach": "home_team_coach",
            "first_coach": "home_first_coach",
            "new_coach": "home_new_coach",
            "coach_tenure": "home_coach_tenure",
        }
    )
    away = team_season.rename(
        columns={
            "team": "away_team",
            "coach": "away_team_coach",
            "first_coach": "away_first_coach",
            "new_coach": "away_new_coach",
            "coach_tenure": "away_coach_tenure",
        }
    )
    out = games[
        ["game_id", "season", "home_team", "away_team", "home_coach", "away_coach"]
    ].copy()
    out = out.merge(home, on=["season", "home_team"], how="left")
    out = out.merge(away, on=["season", "away_team"], how="left")

    out["home_coach_change"] = (
        out["home_coach"].astype(str) != out["home_first_coach"].astype(str)
    ).astype(float)
    out["away_coach_change"] = (
        out["away_coach"].astype(str) != out["away_first_coach"].astype(str)
    ).astype(float)
    out.loc[out["home_first_coach"].isna(), "home_coach_change"] = np.nan
    out.loc[out["away_first_coach"].isna(), "away_coach_change"] = np.nan

    out["new_coach_diff"] = out["home_new_coach"] - out["away_new_coach"]
    out["coach_tenure_diff"] = out["home_coach_tenure"] - out["away_coach_tenure"]
    out["coach_change_diff"] = out["home_coach_change"] - out["away_coach_change"]
    return out[
        [
            "game_id",
            "home_new_coach",
            "away_new_coach",
            "new_coach_diff",
            "home_coach_tenure",
            "away_coach_tenure",
            "coach_tenure_diff",
            "home_coach_change",
            "away_coach_change",
            "coach_change_diff",
        ]
    ]


def build_referee_features(games: pd.DataFrame) -> pd.DataFrame:
    """Shrunk referee tendencies, using only that referee's earlier games."""
    g = games.copy()
    g["margin"] = pd.to_numeric(g["home_score"], errors="coerce") - pd.to_numeric(
        g["away_score"], errors="coerce"
    )
    g["total"] = pd.to_numeric(g["home_score"], errors="coerce") + pd.to_numeric(
        g["away_score"], errors="coerce"
    )
    g["market_margin"] = pd.to_numeric(g["spread_line"], errors="coerce")
    g["market_total"] = pd.to_numeric(g["total_line"], errors="coerce")

    completed = g.dropna(
        subset=["referee", "margin", "total", "market_margin", "market_total"]
    ).copy()
    completed = completed.sort_values(["gameday", "game_id"])
    completed["margin_resid"] = completed["margin"] - completed["market_margin"]
    completed["total_resid"] = completed["total"] - completed["market_total"]
    completed["home_win"] = (completed["margin"] > 0).astype(float)
    completed["over"] = (completed["total"] > completed["market_total"]).astype(float)

    grouped = completed.groupby("referee", sort=False)
    completed["ref_games"] = grouped.cumcount()
    # cumsum minus the current value keeps the current game out of the prior.
    completed["margin_sum"] = (
        grouped["margin_resid"].cumsum() - completed["margin_resid"]
    )
    completed["total_sum"] = grouped["total_resid"].cumsum() - completed["total_resid"]
    completed["home_wins"] = grouped["home_win"].cumsum() - completed["home_win"]
    completed["overs"] = grouped["over"].cumsum() - completed["over"]

    denom = completed["ref_games"] + _SHRINK_GAMES
    completed["ref_margin_bias"] = completed["margin_sum"] / denom
    completed["ref_total_bias"] = completed["total_sum"] / denom
    completed["ref_home_win_bias"] = (
        completed["home_wins"] + 0.5 * _SHRINK_GAMES
    ) / denom - 0.5
    completed["ref_over_bias"] = (
        completed["overs"] + 0.5 * _SHRINK_GAMES
    ) / denom - 0.5

    cols = [
        "game_id",
        "ref_games",
        "ref_margin_bias",
        "ref_total_bias",
        "ref_home_win_bias",
        "ref_over_bias",
    ]
    out = games[["game_id"]].merge(completed[cols], on="game_id", how="left")
    fill_cols = [c for c in cols if c != "game_id"]
    out[fill_cols] = out[fill_cols].fillna(0.0)
    return out


def build_game_context(games: pd.DataFrame) -> pd.DataFrame:
    """All pre-game context features, one row per ``game_id``."""
    travel = build_travel_features(games)
    coaches = build_coach_features(games)
    referees = build_referee_features(games)
    return travel.merge(coaches, on="game_id", how="left").merge(
        referees, on="game_id", how="left"
    )
