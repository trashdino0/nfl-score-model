"""Tests for the historical opening-line archive parser."""

from __future__ import annotations

import pandas as pd
import pytest

from nflscore import odds_archive as oa

HEADER = [
    "Date",
    "Rot",
    "VH",
    "Team",
    "1st",
    "2nd",
    "3rd",
    "4th",
    "Final",
    "Open",
    "Close",
    "ML",
    "2H",
]


def _row(date, rot, vh, team, score, open_, close, ml, second_half="0"):
    return [
        str(date),
        str(rot),
        vh,
        team,
        "0",
        "0",
        "0",
        "0",
        str(score),
        str(open_),
        str(close),
        str(ml),
        str(second_half),
    ]


def _html(rows):
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table><tbody>{body}</tbody></table>"


def _fixture_html():
    rows = [HEADER]
    # Layout A: the away row holds both totals, the home row both spreads.
    rows += [
        _row(909, 451, "V", "Dallas", 29, 52.5, 52.5, 375, 27),
        _row(909, 452, "H", "TampaBay", 31, 7, 10, -450, 2),
    ]
    # Layout B: away = (total_open, spread_close), home = (spread_open, total_close).
    rows += [
        _row(1031, 301, "V", "SanFrancisco", 28, 43, 10, -480, 5.5),
        _row(1031, 302, "H", "Arizona", 25, "pk", 43.5, 365, 20.5),
    ]
    # Negative spread values.
    rows += [
        _row(1114, 253, "V", "Detroit", 16, 44, 40.5, 210, 20),
        _row(1114, 254, "H", "Pittsburgh", 16, -9, -6, -250, 3),
    ]
    # A January game on a season page, and neutral-site rows.
    rows += [
        _row(104, 483, "N", "GreenBay", 21, 50, 48.5, -180, 24),
        _row(104, 484, "N", "NewOrleans", 24, 3, 3.5, 160, 1),
    ]
    return _html(rows)


def _games():
    return pd.DataFrame(
        [
            dict(
                game_id="g1",
                season=2019,
                week=1,
                gameday=pd.Timestamp("2019-09-09"),
                home_team="TB",
                away_team="DAL",
                spread_line=-10.0,
                total_line=52.5,
            ),
            dict(
                game_id="g2",
                season=2019,
                week=9,
                gameday=pd.Timestamp("2019-10-31"),
                home_team="ARI",
                away_team="SF",
                spread_line=10.5,
                total_line=43.5,
            ),
            dict(
                game_id="g3",
                season=2019,
                week=10,
                gameday=pd.Timestamp("2019-11-14"),
                home_team="PIT",
                away_team="DET",
                spread_line=-9.0,
                total_line=44.0,
            ),
            dict(
                game_id="g4",
                season=2019,
                week=18,
                gameday=pd.Timestamp("2020-01-04"),
                home_team="NO",
                away_team="GB",
                spread_line=-3.0,
                total_line=48.5,
            ),
        ]
    )


def test_season_url():
    assert oa.season_url(2021).endswith("/nfl-odds-2021-22")
    assert oa.season_url(2018).endswith("/nfl-odds-2018-19")


def test_parse_season_handles_every_layout():
    df = oa.parse_season(_fixture_html(), 2019).set_index("away")
    assert len(df) == 4

    dal = df.loc["DAL"]
    assert dal.home == "TB"
    assert {dal.total_1, dal.total_2} == {52.5}
    assert {dal.spread_1, dal.spread_2} == {7.0, 10.0}

    sfo = df.loc["SF"]
    assert {sfo.total_1, sfo.total_2} == {43.0, 43.5}
    assert {sfo.spread_1, sfo.spread_2} == {0.0, 10.0}

    det = df.loc["DET"]
    assert {det.total_1, det.total_2} == {40.5, 44.0}
    assert {det.spread_1, det.spread_2} == {6.0, 9.0}

    gb = df.loc["GB"]
    assert gb.date == pd.Timestamp("2020-01-04")
    assert {gb.spread_1, gb.spread_2} == {3.0, 3.5}


def test_parse_season_rejects_pages_without_a_table():
    with pytest.raises(ValueError, match="no table"):
        oa.parse_season("<html><body>no table</body></html>", 2021)


def test_assign_open_close_uses_known_close():
    odds = oa.parse_season(_fixture_html(), 2019)
    out = oa.assign_open_close(odds, _games()).set_index("game_id")

    assert out.at["g1", "total_open"] == 52.5
    assert out.at["g1", "spread_open"] == 7.0
    assert out.at["g2", "total_open"] == 43.0
    assert out.at["g2", "spread_open"] == 0.0
    assert out.at["g3", "total_open"] == 40.5
    assert out.at["g3", "spread_open"] == 6.0
    assert out.at["g4", "total_open"] == 50.0
    assert out.at["g4", "spread_open"] == 3.5


def test_open_lines_signs_and_quality(monkeypatch):
    odds = oa.parse_season(_fixture_html(), 2019)
    monkeypatch.setattr(oa, "load_odds_archive", lambda seasons, force=False: odds)

    out = oa.open_lines_for_games(_games(), seasons=(2019,)).set_index("game_id")
    assert len(out) == 4
    # Signed like nflverse: negative means the home team is favoured.
    assert out.at["g1", "spread_open_home"] == -7.0
    assert out.at["g2", "spread_open_home"] == 0.0
    assert out.at["g3", "spread_open_home"] == -6.0
    assert out.at["g4", "spread_open_home"] == -3.5
    assert out["valid"].all()


def test_implausible_open_total_is_dropped(monkeypatch):
    # The archive sometimes loses a total and repeats the spread; sorting then
    # produces an 8-point "total", which the quality gate must reject.
    rows = [
        HEADER,
        _row(1208, 201, "V", "Denver", 24, 8.0, 42.5, -180, 24),
        _row(1208, 202, "H", "Houston", 21, 0.5, 8.0, 160, 1),
    ]
    odds = oa.parse_season(_html(rows), 2019)
    monkeypatch.setattr(oa, "load_odds_archive", lambda seasons, force=False: odds)

    games = pd.DataFrame(
        [
            dict(
                game_id="bad",
                season=2019,
                week=14,
                gameday=pd.Timestamp("2019-12-08"),
                home_team="HOU",
                away_team="DEN",
                spread_line=-8.0,
                total_line=42.5,
            )
        ]
    )
    out = oa.open_lines_for_games(games, seasons=(2019,))
    assert out.empty
