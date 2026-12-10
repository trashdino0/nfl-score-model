"""Tests for the pre-game situational context features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nflscore.situational import (
    build_coach_features,
    build_game_context,
    build_referee_features,
    build_travel_features,
    haversine_miles,
    stadium_info,
)


def _games(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal games frame with every column the context needs."""
    defaults = {
        "season": 2025,
        "week": 1,
        "gameday": pd.Timestamp("2025-09-07"),
        "weekday": "Sunday",
        "gametime": "13:00",
        "location": "Home",
        "home_rest": 7,
        "away_rest": 7,
        "home_score": 24.0,
        "away_score": 17.0,
        "spread_line": -3.0,
        "total_line": 44.0,
        "referee": "Test Ref",
        "home_coach": "Home Coach",
        "away_coach": "Away Coach",
        "stadium_id": "NYC01",
        "stadium": "MetLife Stadium",
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


def test_haversine_known_distance():
    # New York to Los Angeles is about 2,445 miles.
    miles = haversine_miles(40.7128, -74.0060, 34.0522, -118.2437)
    assert 2400 < float(miles) < 2500


def test_stadium_name_override_beats_reused_id():
    # A Jaguars "home" game at Tottenham is filed under JAX00 but the venue
    # name is the reliable signal.
    info = stadium_info("JAX00", "Tottenham Hotspur Stadium")
    assert info is not None
    lat, lon, tz, country = info
    assert country == "UK"
    assert tz == 0
    assert 51.0 < lat < 52.0
    assert -1.0 < lon < 0.0


def test_travel_and_time_zone_for_a_road_trip():
    games = _games(
        [
            dict(
                game_id="g1",
                home_team="A",
                away_team="B",
                stadium_id="NYC01",
                stadium="MetLife Stadium",
            ),
            dict(
                game_id="g2",
                week=2,
                gameday=pd.Timestamp("2025-09-14"),
                home_team="B",
                away_team="A",
                stadium_id="LAX01",
                stadium="SoFi Stadium",
            ),
        ]
    )
    out = build_travel_features(games).set_index("game_id")

    # A is at home in week 1, then travels from New York to Los Angeles.
    assert out.at["g1", "home_travel_miles"] == 0.0
    assert out.at["g2", "away_travel_miles"] > 2000
    assert out.at["g2", "away_tz_shift"] == -3
    assert out.at["g2", "away_consecutive_road"] == 1

    # B makes the reverse trip and is then at home.
    assert out.at["g1", "away_travel_miles"] > 2000
    assert out.at["g1", "away_tz_shift"] == 3
    assert out.at["g2", "home_travel_miles"] == 0.0
    assert out.at["g2", "home_consecutive_road"] == 0


def test_neutral_international_game_counts_for_both_teams():
    games = _games(
        [
            dict(
                game_id="jax-home",
                week=1,
                gameday=pd.Timestamp("2026-09-13"),
                home_team="JAX",
                away_team="HOU",
                stadium_id="JAX00",
                stadium="TIAA Bank Stadium",
            ),
            dict(
                game_id="phi-home",
                week=1,
                gameday=pd.Timestamp("2026-09-13"),
                home_team="PHI",
                away_team="DAL",
                stadium_id="PHI00",
                stadium="Lincoln Financial Field",
            ),
            dict(
                game_id="london",
                week=4,
                gameday=pd.Timestamp("2026-10-11"),
                home_team="JAX",
                away_team="PHI",
                stadium_id="JAX00",
                stadium="Tottenham Hotspur Stadium",
                location="Neutral",
            ),
        ]
    )
    out = build_travel_features(games).set_index("game_id")

    assert out.at["london", "is_international"] == 1
    assert out.at["london", "neutral_site"] == 1
    assert out.at["london", "home_travel_miles"] > 4000
    assert out.at["london", "away_travel_miles"] > 3000
    # A neutral-site "home" game is still travel, not a true home game.
    assert out.at["london", "home_consecutive_road"] == 1


def test_coach_change_and_tenure():
    games = _games(
        [
            dict(
                game_id="s2020",
                season=2020,
                home_team="X",
                away_team="Y",
                home_coach="Coach A",
                away_coach="Coach B",
            ),
            dict(
                game_id="s2021",
                season=2021,
                home_team="X",
                away_team="Y",
                home_coach="Coach C",
                away_coach="Coach B",
            ),
            dict(
                game_id="s2022",
                season=2022,
                home_team="X",
                away_team="Y",
                home_coach="Coach C",
                away_coach="Coach B",
            ),
        ]
    )
    out = build_coach_features(games).set_index("game_id")

    assert np.isnan(out.at["s2020", "home_new_coach"])
    assert out.at["s2021", "home_new_coach"] == 1
    assert out.at["s2021", "home_coach_tenure"] == 1
    assert out.at["s2022", "home_new_coach"] == 0
    assert out.at["s2022", "home_coach_tenure"] == 2
    # The away coach has been there all along.
    assert out.at["s2022", "away_coach_tenure"] == 3


def test_referee_bias_uses_only_earlier_games():
    games = _games(
        [
            dict(
                game_id="r1",
                gameday=pd.Timestamp("2025-09-07"),
                home_team="A",
                away_team="B",
                home_score=24.0,
                away_score=17.0,
                spread_line=-3.0,
                total_line=44.0,
                referee="Ref X",
            ),
            dict(
                game_id="r2",
                gameday=pd.Timestamp("2025-09-14"),
                home_team="C",
                away_team="D",
                home_score=20.0,
                away_score=23.0,
                spread_line=2.0,
                total_line=41.0,
                referee="Ref X",
            ),
            dict(
                game_id="r3",
                gameday=pd.Timestamp("2025-09-21"),
                home_team="E",
                away_team="F",
                home_score=30.0,
                away_score=10.0,
                spread_line=-6.0,
                total_line=50.0,
                referee="Ref X",
            ),
        ]
    )
    out = build_referee_features(games).set_index("game_id")

    # First game: no prior sample, so the shrunk bias is exactly zero.
    assert out.at["r1", "ref_games"] == 0
    assert out.at["r1", "ref_margin_bias"] == 0.0
    assert out.at["r1", "ref_total_bias"] == 0.0

    # Second game: one prior game, margin residual = (7) - (-3) = 10.
    assert out.at["r2", "ref_games"] == 1
    assert out.at["r2", "ref_margin_bias"] == 10.0 / 21.0

    # Mutating the current game must not change an earlier game's features.
    before = out.loc[["r1", "r2"]].copy()
    mutated = games.copy()
    mutated.loc[mutated.game_id == "r3", "home_score"] = 99.0
    after = build_referee_features(mutated).set_index("game_id").loc[["r1", "r2"]]
    pd.testing.assert_frame_equal(before, after)


def test_model_feature_lists_include_context_but_not_ref_games():
    from nflscore.model import margin_features, total_features

    df = pd.DataFrame(
        {
            "travel_miles_diff": [0.0, 100.0],
            "tz_shift_diff": [0.0, 1.0],
            "ref_margin_bias": [0.0, 0.1],
            "ref_total_bias": [0.0, 0.2],
            "ref_games": [0.0, 50.0],
        }
    )
    margin = margin_features(df)
    total = total_features(df)
    assert "travel_miles_diff" in margin
    assert "ref_margin_bias" in margin
    assert "travel_miles_diff" in total
    assert "ref_total_bias" in total
    # The raw count is a season proxy and is unavailable before assignment.
    assert "ref_games" not in margin
    assert "ref_games" not in total


def test_game_context_has_one_row_per_game():
    games = _games(
        [
            dict(
                game_id="g1",
                home_team="A",
                away_team="B",
            )
        ]
    )
    out = build_game_context(games)
    assert len(out) == 1
    assert out["game_id"].is_unique
    for col in [
        "travel_miles_diff",
        "tz_shift_diff",
        "coach_tenure_diff",
        "ref_margin_bias",
        "is_international",
        "is_high_altitude",
    ]:
        assert col in out.columns
