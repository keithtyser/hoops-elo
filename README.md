# Hoops Elo

NCAA Basketball Analytics web app for Men's and Women's 2026-27 basketball, powered by a FastAPI backend, React + TypeScript + Tailwind CSS frontend, native Cloud Firestore, and Firebase Google Sign-In. Deployable to Google Cloud Run as a single container.

## Features

- **Power Rankings (`/`)**: Sortable Men's and Women's Elo rankings with conference filters, team search, inline SVG trend sparklines, AP rank badges, offensive/defensive Elo splits, strength of schedule, and favorite pinning (desktop table + mobile cards).
- **Games & Spreads (`/games`)**: Upcoming slate and recent results with date/conference/edge filters, projected spreads and totals, win probability bars, market edge badges (`|edge| >= 2.0 pts`), completed ATS/model badges, and live pick tracking.
- **Matchup Lab (`/matchup`)**: Head-to-head simulator for any two teams with venue selection (Home / Neutral / Away), optional market spread cover probability & edge, Elo delta breakdown, projected score & pace, offense vs defense comparison bars, fair American & decimal odds, and an optional inverse-Goto longshot bias toggle.
- **2027 Live Backtest (`/backtest`)**: Season-to-date evaluation comparing Our Model, Legacy Hoops-Elo, and Consensus Market across MAE, RMSE, Brier score, log loss, straight-up accuracy, ATS record, calibration reliability chart, cumulative error curve, and edge-bucket ATS chart.
- **Team Detail (`/team/:gender/:teamId`)**: Elo trajectory area chart, offensive/defensive efficiency KPIs, full 2026-27 game log, and upcoming schedule.
- **My Board (`/my-board`)**: Google Sign-In hub synced to native Cloud Firestore (`users/{uid}/*`) with favorite teams, auto-graded tracked picks, and saved matchups.

## Architecture

- `frontend/`: React 19, TypeScript, Vite, Tailwind CSS v4, Recharts, Lucide React, Firebase Web SDK.
- `app/`: FastAPI + Uvicorn server serving both `/api/*` endpoints and compiled `frontend/dist` with SPA fallback and security headers.
  - Reads public read-only snapshots from native Cloud Firestore with short in-memory TTL caching (default 90 seconds).
  - Serves public Firebase Web SDK config dynamically from `/api/config` so no API keys are hardcoded in git or the Docker image.
  - Supports `LOCAL_BUNDLE_PATH` for offline local development and tests.
- `firestore.rules`, `firestore.indexes.json`, `firebase.json`: Security rules granting public reads on analytics snapshots, denying client writes to snapshots, and restricting `users/{uid}/*` strictly to the authenticated owner.
- `Dockerfile`: Multi-stage build (`node:22-alpine` -> `python:3.12-slim`) running as a non-root user with a health check.
- `deploy/deploy.sh` & `deploy/deploy.ps1`: Cloud Run deployment scripts.
- `elo_ratings/` & `main.py`: Original standalone Python Elo rating CLI package (requires `requirements-cli.txt`).

## API Endpoints

| Endpoint | Description |
| --- | --- |
| `GET /api/health` | Service status, active data source (`firestore` or `local`), season, last updated |
| `GET /api/config` | Public runtime Firebase Web config loaded from environment variables |
| `GET /api/me` | Verifies `Authorization: Bearer <firebase_id_token>` via Firebase Admin SDK |
| `GET /api/meta` | Season metadata, team/game counts, and published `elo_params` |
| `GET /api/ratings/{M\|W}` | Team rankings snapshot (optional `?q=` and `?conf=` filters) |
| `GET /api/team/{M\|W}/{team_id}` | Detailed team profile, `elo_history`, and `upcoming_games` |
| `GET /api/games/{M\|W}?scope=upcoming\|recent` | Upcoming slate or recent final games |
| `GET /api/backtest/{M\|W}` | Season-to-date model vs legacy Elo vs market metrics and chart series |
| `POST /api/matchup` | Transparent Elo head-to-head prediction with optional market spread and longshot bias |

## Local Development

### Backend

```bash
pip install -r requirements.txt pytest httpx
cp .env.example .env
# Optional: point LOCAL_BUNDLE_PATH to a local JSON bundle matching the Firestore schema
FIRESTORE_ENABLED=false uvicorn app.main:app --reload --port 8080
```

Run tests:

```bash
python -m pytest -v tests/test_api.py
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Build for production:

```bash
cd frontend
npm run build
```

## Deploying to Google Cloud Run

1. Copy/configure environment variables for your GCP project and Firebase Web App (`FIREBASE_API_KEY`, `FIREBASE_AUTH_DOMAIN`, `FIREBASE_PROJECT_ID`, `FIREBASE_APP_ID`, `FIREBASE_MESSAGING_SENDER_ID`). Do **not** commit real `.env` files or service account JSON keys.
2. Deploy Firestore rules and Cloud Run service:

```powershell
$env:GCP_PROJECT_ID = "your-gcp-project-id"
.\deploy\deploy.ps1 -DeployRules
```

Or on macOS/Linux:

```bash
GCP_PROJECT_ID=your-gcp-project-id DEPLOY_RULES=true ./deploy/deploy.sh
```

## License

[MIT License](LICENSE)
