"""API, math, security header, and SPA fallback tests using a synthetic fixture."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.matchup import apply_longshot_bias, to_american_odds
from tests.fixtures import (
    build_synthetic_bundle,
    build_synthetic_multi_state_shadow_portfolio,
    build_synthetic_shadow_portfolio,
)


@pytest.fixture()
def test_client(tmp_path: Path) -> TestClient:
    bundle_path = tmp_path / "synthetic_bundle.json"
    bundle_path.write_text(json.dumps(build_synthetic_bundle()), encoding="utf-8")

    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>Hoops Elo SPA</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    settings = Settings(
        firestore_enabled=False,
        gcp_project_id=None,
        firestore_database="(default)",
        cache_ttl_seconds=60,
        local_bundle_path=str(bundle_path),
        frontend_dist_dir=dist_dir,
        cors_origins=["http://localhost:5173"],
        firebase_api_key="test-public-web-key",
        firebase_auth_domain="demo.firebaseapp.com",
        firebase_project_id="demo-project",
        firebase_app_id="1:123:web:abc",
        firebase_messaging_sender_id="123",
    )
    app = create_app(settings=settings)
    return TestClient(app)


def test_health_and_config(test_client: TestClient) -> None:
    resp = test_client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["source"] == "local"
    assert body["season"] == 2027
    assert body["firebase_enabled"] is True

    cfg = test_client.get("/api/config")
    assert cfg.status_code == 200
    assert cfg.headers.get("cache-control") == "no-store"
    cfg_body = cfg.json()
    assert cfg_body["firebaseEnabled"] is True
    assert cfg_body["firebase"]["projectId"] == "demo-project"


def test_meta_and_ratings_filtering(test_client: TestClient) -> None:
    meta = test_client.get("/api/meta")
    assert meta.status_code == 200
    assert meta.json()["season_label"] == "2026-27"
    assert meta.headers.get("x-content-type-options") == "nosniff"
    assert meta.headers.get("x-frame-options") == "DENY"
    assert meta.headers.get("cross-origin-opener-policy") == "same-origin-allow-popups"

    ratings = test_client.get("/api/ratings/M")
    assert ratings.status_code == 200
    assert ratings.json()["total_teams"] == 3

    by_conf = test_client.get("/api/ratings/M?conf=Metro")
    assert by_conf.status_code == 200
    assert len(by_conf.json()["teams"]) == 2

    by_q = test_client.get("/api/ratings/M?q=lake")
    assert by_q.status_code == 200
    assert [t["team_id"] for t in by_q.json()["teams"]] == ["102"]

    bad_gender = test_client.get("/api/ratings/X")
    assert bad_gender.status_code == 400


def test_team_games_and_backtest(test_client: TestClient) -> None:
    team = test_client.get("/api/team/M/101")
    assert team.status_code == 200
    assert team.json()["name"] == "Northbridge"
    assert len(team.json()["elo_history"]) == 2

    missing_team = test_client.get("/api/team/M/999")
    assert missing_team.status_code == 404

    upcoming = test_client.get("/api/games/M?scope=upcoming")
    assert upcoming.status_code == 200
    assert upcoming.json()["games"][0]["pred_home_spread"] == 4.0

    recent = test_client.get("/api/games/M?scope=recent")
    assert recent.status_code == 200
    assert recent.json()["games"][0]["model_correct"] is True

    backtest = test_client.get("/api/backtest/M")
    assert backtest.status_code == 200
    assert backtest.json()["model_metrics"]["ats_wins"] == 11


def test_matchup_endpoint_math_and_validation(test_client: TestClient) -> None:
    # Neutral site: 1750 - 1650 = 100 Elo / 25 elo_per_point = +4.0 pts
    resp = test_client.post(
        "/api/matchup",
        json={
            "gender": "M",
            "team_a_id": "101",
            "team_b_id": "102",
            "site": "neutral",
            "market_spread_a": 1.5,
            "longshot_bias": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert math.isclose(body["elo_diff"], 100.0, abs_tol=1e-6)
    assert math.isclose(body["pred_spread_a"], 4.0, abs_tol=1e-6)
    assert math.isclose(body["projected_score_a"] - body["projected_score_b"], 4.0, abs_tol=0.15)
    assert body["market"]["spread_edge_a"] == 2.5
    assert body["market"]["recommended_side"] == "A"
    assert body["fair_american_odds_a"] < 0
    assert body["fair_american_odds_b"] > 0

    # Home site adds hca_points = 3.5 -> spread becomes +7.5
    home_resp = test_client.post(
        "/api/matchup",
        json={"gender": "M", "team_a_id": "101", "team_b_id": "102", "site": "home"},
    )
    assert home_resp.status_code == 200
    assert math.isclose(home_resp.json()["pred_spread_a"], 7.5, abs_tol=1e-6)

    # Away site subtracts hca_points = 3.5 -> spread becomes +0.5
    away_resp = test_client.post(
        "/api/matchup",
        json={"gender": "M", "team_a_id": "101", "team_b_id": "102", "site": "away"},
    )
    assert away_resp.status_code == 200
    assert math.isclose(away_resp.json()["pred_spread_a"], 0.5, abs_tol=1e-6)

    # Longshot bias shifts favorite probability closer to 0.5 vs raw
    ls_resp = test_client.post(
        "/api/matchup",
        json={
            "gender": "M",
            "team_a_id": "101",
            "team_b_id": "103",
            "site": "home",
            "longshot_bias": True,
        },
    )
    assert ls_resp.status_code == 200
    ls_body = ls_resp.json()
    assert ls_body["longshot_bias"] is True
    assert ls_body["win_prob_a"] != ls_body["raw_win_prob_a"]

    # Reject identical teams
    same_resp = test_client.post(
        "/api/matchup",
        json={"gender": "M", "team_a_id": "101", "team_b_id": "101", "site": "neutral"},
    )
    assert same_resp.status_code == 400


def test_longshot_and_american_odds_helpers() -> None:
    assert to_american_odds(0.75) == -300
    assert to_american_odds(0.25) == 300
    assert to_american_odds(0.5) == 100
    adj = apply_longshot_bias(0.75)
    assert 0.5 < adj < 1.0
    assert math.isclose(apply_longshot_bias(0.5), 0.5, abs_tol=1e-6)


def test_auth_endpoint_requires_bearer_token(test_client: TestClient) -> None:
    resp = test_client.get("/api/me")
    assert resp.status_code == 401


def test_spa_fallback_and_api_404(test_client: TestClient) -> None:
    root = test_client.get("/")
    assert root.status_code == 200
    assert "Hoops Elo SPA" in root.text
    assert "content-security-policy" in root.headers

    deep = test_client.get("/team/M/101")
    assert deep.status_code == 200
    assert "Hoops Elo SPA" in deep.text

    asset = test_client.get("/assets/app.js")
    assert asset.status_code == 200
    assert "console.log" in asset.text

    traversal = test_client.get("/..%2F..%2Fetc%2Fpasswd")
    assert traversal.status_code == 200
    assert "Hoops Elo SPA" in traversal.text

    missing_api = test_client.get("/api/does-not-exist")
    assert missing_api.status_code == 404
    assert missing_api.headers["content-type"].startswith("application/json")


def test_shadow_portfolio_from_bundle(test_client: TestClient) -> None:
    resp = test_client.get("/api/shadow")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "public, max-age=30"
    body = resp.json()
    assert body["starting_bankroll"] == 1000.0
    assert body["summary"]["current_equity"] == 1042.50
    assert body["summary"]["pending_bets"] == 2
    assert len(body["active_bets"]) == 2
    assert len(body["settled_bets"]) == 1
    assert body["equity_curve"][-1]["equity"] == 1042.50


def test_shadow_portfolio_local_path_and_mtime_reload(tmp_path: Path) -> None:
    import os

    shadow_path = tmp_path / "shadow_portfolio.json"
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>SPA</body></html>", encoding="utf-8")

    payload = build_synthetic_shadow_portfolio()
    shadow_path.write_text(json.dumps(payload), encoding="utf-8")

    settings = Settings(
        firestore_enabled=False,
        gcp_project_id=None,
        firestore_database="(default)",
        cache_ttl_seconds=60,
        local_bundle_path=None,
        frontend_dist_dir=dist_dir,
        local_shadow_path=str(shadow_path),
    )
    client = TestClient(create_app(settings=settings))

    first = client.get("/api/shadow")
    assert first.status_code == 200
    assert first.headers.get("cache-control") == "public, max-age=30"
    assert first.json()["summary"]["current_equity"] == 1042.50

    # Update file and bump mtime by +2 seconds to verify immediate reload
    payload["summary"]["current_equity"] = 1088.75
    payload["summary"]["net_pnl"] = 88.75
    shadow_path.write_text(json.dumps(payload), encoding="utf-8")
    stat = shadow_path.stat()
    os.utime(shadow_path, (stat.st_atime + 2, stat.st_mtime + 2))

    second = client.get("/api/shadow")
    assert second.status_code == 200
    assert second.json()["summary"]["current_equity"] == 1088.75
    assert second.json()["summary"]["net_pnl"] == 88.75


def test_shadow_portfolio_empty_fallback(tmp_path: Path) -> None:
    bundle = build_synthetic_bundle()
    bundle.pop("shadow_portfolio", None)
    bundle_path = tmp_path / "no_shadow_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>SPA</body></html>", encoding="utf-8")

    settings = Settings(
        firestore_enabled=False,
        gcp_project_id=None,
        firestore_database="(default)",
        cache_ttl_seconds=60,
        local_bundle_path=str(bundle_path),
        frontend_dist_dir=dist_dir,
    )
    client = TestClient(create_app(settings=settings))

    resp = client.get("/api/shadow")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "public, max-age=30"
    body = resp.json()
    assert body["starting_bankroll"] == 1000.0
    assert body["summary"]["current_equity"] == 1000.0
    assert body["summary"]["cash_available"] == 1000.0
    assert body["summary"]["open_exposure"] == 0.0
    assert body["summary"]["settled_bets"] == 0
    assert body["summary"]["pending_bets"] == 0
    assert body["active_bets"] == []
    assert body["settled_bets"] == []
    assert body["equity_curve"] == []
    assert body["by_market"] == []
    assert body["default_state"] == "FL"
    assert set(body["portfolios"].keys()) == {"FL", "CA", "MA"}
    for code in ("FL", "CA", "MA"):
        state = body["portfolios"][code]
        assert state["state_code"] == code
        assert state["starting_bankroll"] == 1000.0
        assert state["summary"]["current_equity"] == 1000.0
        assert state["sizing_policy"]["max_bet_pct"] is None
        assert state["sizing_policy"]["max_daily_exposure_pct"] is None
        assert state["by_book"] == []
        assert len(state["legal_venues"]) >= 1


def test_shadow_portfolio_multi_state_payload(tmp_path: Path) -> None:
    shadow_path = tmp_path / "shadow_multistate.json"
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>SPA</body></html>", encoding="utf-8")

    payload = build_synthetic_multi_state_shadow_portfolio()
    shadow_path.write_text(json.dumps(payload), encoding="utf-8")

    settings = Settings(
        firestore_enabled=False,
        gcp_project_id=None,
        firestore_database="(default)",
        cache_ttl_seconds=60,
        local_bundle_path=None,
        frontend_dist_dir=dist_dir,
        local_shadow_path=str(shadow_path),
    )
    client = TestClient(create_app(settings=settings))

    resp = client.get("/api/shadow")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "public, max-age=30"
    body = resp.json()
    assert body["default_state"] == "FL"
    assert body["summary"]["current_equity"] == 1042.50
    assert set(body["portfolios"].keys()) == {"FL", "CA", "MA"}
    assert body["portfolios"]["FL"]["summary"]["current_equity"] == 1042.50
    assert body["portfolios"]["CA"]["legal_venues"] == ["Kalshi"]
    assert body["portfolios"]["MA"]["summary"]["net_pnl"] == -10.60
    assert len(body["portfolios"]["FL"]["by_book"]) == 2
    assert len(body["portfolios"]["MA"]["by_book"]) == 2


def _build_synthetic_live_kalshi_portfolio() -> dict:
    return {
        "mode": "live",
        "updated_at": "2026-12-27T22:15:00Z",
        "inception_date": "2026-12-26",
        "starting_bankroll": 101.82,
        "account": {
            "kalshi_cash_usd": 140.55,
            "basketball_equity_usd": 108.42,
            "basketball_cash_available_usd": 92.18,
            "open_exposure_usd": 16.24,
            "non_basketball_positions_ignored": 2,
            "total_fees_paid_usd": 0.94,
            "total_contracts_filled": 48,
            "api_synced_at": "2026-12-27T22:14:50Z",
        },
        "sizing_policy": {
            "method": "1.00x Simultaneous Kelly · IOC Limit Orders",
            "max_bet_pct": None,
            "max_daily_exposure_pct": None,
            "min_bet_usd": 1.0,
        },
        "summary": {
            "current_equity": 108.42,
            "cash_available": 92.18,
            "open_exposure": 16.24,
            "net_pnl": 6.60,
            "roi_on_bankroll_pct": 6.48,
            "yield_on_staked_pct": 24.44,
            "total_staked": 27.00,
            "settled_bets": 2,
            "pending_bets": 1,
            "wins": 2,
            "losses": 0,
            "pushes": 0,
            "win_pct": 1.0,
            "avg_clv_pts": 1.85,
            "beat_close_pct": 1.0,
            "max_drawdown_pct": 0.0,
            "sharpe_est": 2.4,
            "total_fees_paid_usd": 0.94,
            "total_contracts_filled": 48,
            "fill_rate_pct": 85.7,
        },
        "equity_curve": [
            {
                "date": "2026-12-26",
                "equity": 101.82,
                "cumulative_pnl": 0.0,
                "daily_pnl": 0.0,
                "bets_settled": 0,
                "cumulative_clv_pts": 0.0,
            },
            {
                "date": "2026-12-27",
                "equity": 108.42,
                "cumulative_pnl": 6.60,
                "daily_pnl": 6.60,
                "bets_settled": 2,
                "cumulative_clv_pts": 3.70,
            },
        ],
        "by_market": [
            {
                "market_key": "M_spread",
                "label": "Men Spread",
                "gender": "M",
                "bets": 1,
                "wins": 1,
                "losses": 0,
                "pushes": 0,
                "win_pct": 1.0,
                "staked": 15.00,
                "net_pnl": 3.80,
                "roi_pct": 25.33,
                "avg_clv_pts": 1.70,
            },
            {
                "market_key": "W_total",
                "label": "Women Total",
                "gender": "W",
                "bets": 1,
                "wins": 1,
                "losses": 0,
                "pushes": 0,
                "win_pct": 1.0,
                "staked": 12.00,
                "net_pnl": 2.80,
                "roi_pct": 23.33,
                "avg_clv_pts": 2.00,
            },
        ],
        "active_bets": [
            {
                "bet_id": "kalshi_live_active_1",
                "locked_at_utc": "2026-12-27T21:30:00Z",
                "game_id": "gm_up_1",
                "gender": "M",
                "date": "2026-12-28",
                "tipoff_utc": "2026-12-28T23:00:00Z",
                "away_name": "Lakeside",
                "away_abbrev": "LKS",
                "away_logo": None,
                "home_name": "Northbridge",
                "home_abbrev": "NBR",
                "home_logo": None,
                "market_type": "spread",
                "timing": "open",
                "market_label": "Men Spread",
                "selection": "Northbridge -1.5",
                "book": "Kalshi",
                "locked_line": 1.5,
                "locked_odds": -118,
                "model_line": 4.0,
                "edge_pts": 2.5,
                "cover_prob": 0.59,
                "ev_pct": 8.4,
                "stake_usd": 16.24,
                "stake_pct": 0.1498,
                "to_win_usd": 13.76,
                "closing_line": 2.5,
                "clv_pts": 1.0,
                "status": "pending",
                "away_score": None,
                "home_score": None,
                "pnl_usd": None,
                "equity_after": None,
                "settled_at_utc": None,
                "ticker": "KXNCAAMBSPREAD-26DEC28LKSNBR-NBR1",
                "side": "yes",
                "contracts_filled": 29,
                "avg_fill_cents": 54,
                "fee_usd": 0.58,
                "order_id": "ord-synthetic-001",
                "reconciled_with_kalshi": True,
            }
        ],
        "settled_bets": [
            {
                "bet_id": "kalshi_live_settled_1",
                "locked_at_utc": "2026-12-26T18:00:00Z",
                "game_id": "gm_rec_1",
                "gender": "M",
                "date": "2026-12-26",
                "tipoff_utc": "2026-12-26T20:00:00Z",
                "away_name": "Lakeside",
                "away_abbrev": "LKS",
                "away_logo": None,
                "home_name": "Northbridge",
                "home_abbrev": "NBR",
                "home_logo": None,
                "market_type": "spread",
                "timing": "open",
                "market_label": "Men Spread",
                "selection": "Northbridge -5.5",
                "book": "Kalshi",
                "locked_line": 5.5,
                "locked_odds": -108,
                "model_line": 7.2,
                "edge_pts": 1.7,
                "cover_prob": 0.57,
                "ev_pct": 6.2,
                "stake_usd": 15.00,
                "stake_pct": 0.1473,
                "to_win_usd": 13.89,
                "closing_line": 7.2,
                "clv_pts": 1.7,
                "status": "win",
                "away_score": 68,
                "home_score": 78,
                "pnl_usd": 3.80,
                "equity_after": 105.62,
                "settled_at_utc": "2026-12-26T23:05:00Z",
                "ticker": "KXNCAAMBSPREAD-26DEC26LKSNBR-NBR5",
                "side": "yes",
                "contracts_filled": 19,
                "avg_fill_cents": 52,
                "fee_usd": 0.36,
                "order_id": "ord-synthetic-000",
                "reconciled_with_kalshi": True,
            }
        ],
        "daily_log": [
            {
                "date": "2026-12-27",
                "bets_placed": 1,
                "bets_settled": 2,
                "daily_pnl": 6.60,
                "ending_equity": 108.42,
            }
        ],
    }


def test_live_kalshi_empty_fallback(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>SPA</body></html>", encoding="utf-8")

    missing_file = tmp_path / "does_not_exist_live_kalshi.json"
    settings = Settings(
        firestore_enabled=False,
        gcp_project_id=None,
        firestore_database="(default)",
        cache_ttl_seconds=60,
        local_bundle_path=None,
        frontend_dist_dir=dist_dir,
        live_kalshi_file=str(missing_file),
    )
    client = TestClient(create_app(settings=settings))

    resp = client.get("/api/live-kalshi")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "public, max-age=30"
    body = resp.json()
    assert body["mode"] == "standby"
    assert body["starting_bankroll"] == 101.82
    assert body["account"]["basketball_equity_usd"] == 101.82
    assert body["account"]["non_basketball_positions_ignored"] == 0
    assert body["account"]["total_fees_paid_usd"] == 0.0
    assert body["account"]["total_contracts_filled"] == 0
    assert body["summary"]["current_equity"] == 101.82
    assert body["summary"]["settled_bets"] == 0
    assert body["equity_curve"] == []
    assert body["by_market"] == []
    assert body["active_bets"] == []
    assert body["settled_bets"] == []
    assert body["daily_log"] == []


def test_live_kalshi_local_file_and_mtime_reload(tmp_path: Path) -> None:
    import os

    live_path = tmp_path / "live_kalshi.json"
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>SPA</body></html>", encoding="utf-8")

    payload = _build_synthetic_live_kalshi_portfolio()
    live_path.write_text(json.dumps(payload), encoding="utf-8")

    settings = Settings(
        firestore_enabled=False,
        gcp_project_id=None,
        firestore_database="(default)",
        cache_ttl_seconds=60,
        local_bundle_path=None,
        frontend_dist_dir=dist_dir,
        live_kalshi_file=str(live_path),
    )
    client = TestClient(create_app(settings=settings))

    first = client.get("/api/live-kalshi")
    assert first.status_code == 200
    assert first.headers.get("cache-control") == "public, max-age=30"
    body = first.json()
    assert body["mode"] == "live"
    assert body["account"]["basketball_equity_usd"] == 108.42
    assert body["account"]["non_basketball_positions_ignored"] == 2
    assert body["account"]["total_fees_paid_usd"] == 0.94
    assert body["account"]["total_contracts_filled"] == 48
    assert body["active_bets"][0]["ticker"] == "KXNCAAMBSPREAD-26DEC28LKSNBR-NBR1"
    assert body["active_bets"][0]["reconciled_with_kalshi"] is True
    assert len(body["settled_bets"]) == 1

    # Bump mtime to verify reload when file changes
    payload["account"]["basketball_equity_usd"] = 114.10
    payload["summary"]["current_equity"] = 114.10
    payload["summary"]["net_pnl"] = 12.28
    live_path.write_text(json.dumps(payload), encoding="utf-8")
    stat = live_path.stat()
    os.utime(live_path, (stat.st_atime + 2, stat.st_mtime + 2))

    second = client.get("/api/live-kalshi")
    assert second.status_code == 200
    assert second.json()["account"]["basketball_equity_usd"] == 114.10
    assert second.json()["summary"]["net_pnl"] == 12.28
