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
