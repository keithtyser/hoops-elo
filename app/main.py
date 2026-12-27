"""FastAPI application serving Hoops Elo REST endpoints and compiled React SPA."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .auth import get_current_user
from .config import Settings, load_settings
from .firestore_client import HoopsDataStore
from .matchup import compute_matchup, resolve_elo_params
from .schemas import GameScope, Gender, MatchupRequest, MatchupResponse

logger = logging.getLogger("hoops_elo")

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' https://apis.google.com https://accounts.google.com https://www.gstatic.com; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: https:; "
    "connect-src 'self' https://*.googleapis.com https://*.firebaseio.com "
    "https://*.firebaseapp.com https://*.web.app https://identitytoolkit.googleapis.com "
    "https://securetoken.googleapis.com https://firestore.googleapis.com "
    "https://accounts.google.com https://apis.google.com wss://*.firebaseio.com; "
    "frame-src 'self' https://*.firebaseapp.com https://*.web.app https://accounts.google.com; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


def _normalize_gender(gender: str) -> str:
    g = gender.strip().upper()
    if g not in ("M", "W"):
        raise HTTPException(status_code=400, detail="gender must be 'M' or 'W'.")
    return g


def _validate_team_id(team_id: str) -> str:
    cleaned = team_id.strip()
    if not cleaned or len(cleaned) > 64 or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise HTTPException(status_code=400, detail="Invalid team_id.")
    return cleaned


def _empty_shadow_base() -> Dict[str, Any]:
    return {
        "updated_at": None,
        "inception_date": None,
        "starting_bankroll": 1000.0,
        "sizing_policy": {
            "method": "Empirical Multi-Bet Kelly",
            "max_bet_pct": None,
            "max_daily_exposure_pct": None,
            "min_bet_usd": 1.0,
        },
        "summary": {
            "current_equity": 1000.0,
            "cash_available": 1000.0,
            "open_exposure": 0.0,
            "net_pnl": 0.0,
            "roi_on_bankroll_pct": 0.0,
            "yield_on_staked_pct": 0.0,
            "total_staked": 0.0,
            "settled_bets": 0,
            "pending_bets": 0,
            "wins": 0,
            "losses": 0,
            "pushes": 0,
            "win_pct": None,
            "avg_clv_pts": None,
            "beat_close_pct": None,
            "max_drawdown_pct": 0.0,
            "sharpe_est": None,
        },
        "equity_curve": [],
        "by_market": [],
        "active_bets": [],
        "settled_bets": [],
        "daily_log": [],
    }


def _empty_state_portfolio(
    state_code: str,
    state_name: str,
    tagline: str,
    legal_venues: list[str],
    restrictions: list[str],
) -> Dict[str, Any]:
    base = _empty_shadow_base()
    base.update(
        {
            "state_code": state_code,
            "state_name": state_name,
            "tagline": tagline,
            "legal_venues": legal_venues,
            "restrictions": restrictions,
            "by_book": [],
        }
    )
    return base


def _empty_shadow_portfolio() -> Dict[str, Any]:
    portfolio = _empty_shadow_base()
    portfolio["default_state"] = "FL"
    portfolio["portfolios"] = {
        "FL": _empty_state_portfolio(
            state_code="FL",
            state_name="Florida",
            tagline="CFTC Exchanges + Hard Rock Bet FL",
            legal_venues=["Kalshi", "Hard Rock Bet (est.)"],
            restrictions=["Uses Florida-legal sportsbook plus CFTC-regulated event exchanges."],
        ),
        "CA": _empty_state_portfolio(
            state_code="CA",
            state_name="California",
            tagline="CFTC Exchanges Only (AB 831)",
            legal_venues=["Kalshi"],
            restrictions=["No licensed online sportsbooks; CFTC-regulated event exchanges only."],
        ),
        "MA": _empty_state_portfolio(
            state_code="MA",
            state_name="Massachusetts",
            tagline="Licensed MA Sportsbooks Only",
            legal_venues=["DraftKings", "FanDuel MA", "BetMGM"],
            restrictions=["CFTC event exchanges excluded; in-state college betting restrictions apply."],
        ),
    }
    return portfolio


def _empty_live_kalshi_portfolio() -> Dict[str, Any]:
    starting_bankroll = 101.82
    return {
        "mode": "standby",
        "updated_at": None,
        "inception_date": None,
        "starting_bankroll": starting_bankroll,
        "account": {
            "kalshi_cash_usd": starting_bankroll,
            "basketball_equity_usd": starting_bankroll,
            "basketball_cash_available_usd": starting_bankroll,
            "open_exposure_usd": 0.0,
            "non_basketball_positions_ignored": 0,
            "total_fees_paid_usd": 0.0,
            "total_contracts_filled": 0,
            "api_synced_at": None,
        },
        "sizing_policy": {
            "method": "1.00x Simultaneous Kelly · IOC Limit Orders",
            "max_bet_pct": None,
            "max_daily_exposure_pct": None,
            "min_bet_usd": 1.0,
        },
        "summary": {
            "current_equity": starting_bankroll,
            "cash_available": starting_bankroll,
            "open_exposure": 0.0,
            "net_pnl": 0.0,
            "roi_on_bankroll_pct": 0.0,
            "yield_on_staked_pct": 0.0,
            "total_staked": 0.0,
            "settled_bets": 0,
            "pending_bets": 0,
            "wins": 0,
            "losses": 0,
            "pushes": 0,
            "win_pct": None,
            "avg_clv_pts": None,
            "beat_close_pct": None,
            "max_drawdown_pct": 0.0,
            "sharpe_est": None,
            "total_fees_paid_usd": 0.0,
            "total_contracts_filled": 0,
            "fill_rate_pct": None,
        },
        "equity_curve": [],
        "by_market": [],
        "active_bets": [],
        "settled_bets": [],
        "daily_log": [],
    }


def create_app(
    settings: Optional[Settings] = None,
    data_store: Optional[HoopsDataStore] = None,
) -> FastAPI:
    active_settings = settings or load_settings()
    store = data_store or HoopsDataStore(active_settings)

    app = FastAPI(
        title="Hoops Elo API",
        version="2.0.0",
        description="NCAA Basketball Analytics API backed by native Cloud Firestore.",
    )
    app.state.settings = active_settings
    app.state.store = store

    if active_settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=active_settings.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next):
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        # Required for Firebase Auth signInWithPopup to communicate back to the opener window.
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin-allow-popups")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("X-Robots-Tag", "noindex")
        else:
            response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        return response

    def _set_public_cache(response: Response) -> None:
        response.headers["Cache-Control"] = "public, max-age=60"

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        meta = None
        try:
            meta = store.get_meta()
        except Exception as exc:
            logger.warning("Health check failed to load meta: %s", exc)
            return {
                "status": "degraded",
                "source": store.source_name,
                "season": None,
                "updated_at": None,
                "error": "Data backend temporarily unavailable.",
            }
        return {
            "status": "ok" if meta is not None else "no_data",
            "source": store.source_name,
            "season": meta.get("season") if isinstance(meta, dict) else None,
            "season_label": meta.get("season_label") if isinstance(meta, dict) else None,
            "updated_at": meta.get("updated_at") if isinstance(meta, dict) else None,
            "firebase_enabled": active_settings.firebase_configured,
        }

    @app.get("/api/config")
    def public_config(response: Response) -> Dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return active_settings.public_firebase_config()

    @app.get("/api/me")
    def current_user(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        return {"user": user}

    @app.get("/api/meta")
    def get_meta(response: Response) -> Dict[str, Any]:
        data = store.get_meta()
        if data is None:
            raise HTTPException(status_code=404, detail="Season metadata not found.")
        _set_public_cache(response)
        return data

    @app.get("/api/ratings/{gender}")
    def get_ratings(
        gender: str,
        response: Response,
        q: Optional[str] = Query(default=None, max_length=80),
        conf: Optional[str] = Query(default=None, max_length=60),
    ) -> Dict[str, Any]:
        g = _normalize_gender(gender)
        snapshot = store.get_ratings(g)
        if snapshot is None:
            raise HTTPException(status_code=404, detail=f"Ratings snapshot not found for {g}.")

        teams = snapshot.get("teams")
        if isinstance(teams, list) and (q or conf):
            q_norm = q.strip().lower() if q else ""
            conf_norm = conf.strip().lower() if conf else ""
            filtered = []
            for team in teams:
                if not isinstance(team, dict):
                    continue
                if conf_norm and conf_norm != "all":
                    if str(team.get("conference", "")).strip().lower() != conf_norm:
                        continue
                if q_norm:
                    haystack = " ".join(
                        str(team.get(field, ""))
                        for field in ("name", "display_name", "abbrev", "conference")
                    ).lower()
                    if q_norm not in haystack:
                        continue
                filtered.append(team)
            payload = dict(snapshot)
            payload["teams"] = filtered
            payload["total_teams"] = len(teams)
            payload["filtered_teams"] = len(filtered)
        else:
            payload = dict(snapshot)
            if isinstance(teams, list):
                payload["total_teams"] = len(teams)
                payload["filtered_teams"] = len(teams)

        _set_public_cache(response)
        return payload

    @app.get("/api/team/{gender}/{team_id}")
    def get_team_detail(gender: str, team_id: str, response: Response) -> Dict[str, Any]:
        g = _normalize_gender(gender)
        tid = _validate_team_id(team_id)
        doc = store.get_team(g, tid)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Team '{tid}' not found for {g}.")
        _set_public_cache(response)
        return doc

    @app.get("/api/games/{gender}")
    def get_games(
        gender: str,
        response: Response,
        scope: GameScope = Query(default="upcoming"),
    ) -> Dict[str, Any]:
        g = _normalize_gender(gender)
        doc = store.get_games(g, scope)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Games snapshot not found for {g}_{scope}.")
        _set_public_cache(response)
        return doc

    @app.get("/api/backtest/{gender}")
    def get_backtest(gender: str, response: Response) -> Dict[str, Any]:
        g = _normalize_gender(gender)
        doc = store.get_backtest(g)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Backtest data not found for {g}.")
        _set_public_cache(response)
        return doc

    @app.get("/api/shadow")
    def get_shadow_portfolio(response: Response) -> Dict[str, Any]:
        doc = store.get_shadow_portfolio()
        response.headers["Cache-Control"] = "public, max-age=30"
        if not isinstance(doc, dict):
            return _empty_shadow_portfolio()
        return doc

    @app.get("/api/live-kalshi")
    def get_live_kalshi(response: Response) -> Dict[str, Any]:
        doc = store.get_live_kalshi()
        response.headers["Cache-Control"] = "public, max-age=30"
        if not isinstance(doc, dict):
            return _empty_live_kalshi_portfolio()
        return doc

    @app.post("/api/matchup", response_model=MatchupResponse)
    def post_matchup(req: MatchupRequest) -> Dict[str, Any]:
        g: Gender = req.gender
        team_a_id = _validate_team_id(req.team_a_id)
        team_b_id = _validate_team_id(req.team_b_id)
        if team_a_id == team_b_id:
            raise HTTPException(status_code=400, detail="Please select two distinct teams.")

        team_a = store.find_team_rating(g, team_a_id)
        if team_a is None:
            raise HTTPException(status_code=404, detail=f"Team '{team_a_id}' not found for {g}.")
        team_b = store.find_team_rating(g, team_b_id)
        if team_b is None:
            raise HTTPException(status_code=404, detail=f"Team '{team_b_id}' not found for {g}.")

        meta = store.get_meta()
        params = resolve_elo_params(g, meta)
        return compute_matchup(
            gender=g,
            team_a=team_a,
            team_b=team_b,
            site=req.site,
            params=params,
            market_spread_a=req.market_spread_a,
            longshot_bias=req.longshot_bias,
        )

    @app.get("/api/{unknown_path:path}")
    def api_not_found_get(unknown_path: str) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"API endpoint '/api/{unknown_path}' not found."})

    # Static assets and SPA client-side routing fallback.
    dist_root = active_settings.frontend_dist_dir.resolve()
    assets_dir = dist_root / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse(status_code=404, content={"detail": "Not found."})

        index_file = dist_root / "index.html"
        if not index_file.is_file():
            return JSONResponse(
                status_code=503,
                content={"detail": "Frontend build not found. Run 'npm run build' in frontend/."},
            )

        if full_path:
            candidate = (dist_root / full_path).resolve()
            try:
                if candidate.is_relative_to(dist_root) and candidate.is_file():
                    return FileResponse(str(candidate))
            except ValueError:
                pass

        return FileResponse(str(index_file), headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
