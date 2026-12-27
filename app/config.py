"""Runtime configuration loaded purely from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    firestore_enabled: bool
    gcp_project_id: str | None
    firestore_database: str
    cache_ttl_seconds: int
    local_bundle_path: str | None
    frontend_dist_dir: Path
    cors_origins: List[str] = field(default_factory=list)
    firebase_api_key: str = ""
    firebase_auth_domain: str = ""
    firebase_project_id: str = ""
    firebase_app_id: str = ""
    firebase_messaging_sender_id: str = ""
    local_shadow_path: str | None = None
    live_kalshi_file: str | None = None

    @property
    def firebase_configured(self) -> bool:
        return bool(
            self.firebase_api_key
            and self.firebase_auth_domain
            and self.firebase_project_id
            and self.firebase_app_id
        )

    def public_firebase_config(self) -> Dict[str, object]:
        return {
            "firebaseEnabled": self.firebase_configured,
            "firebase": {
                "apiKey": self.firebase_api_key,
                "authDomain": self.firebase_auth_domain,
                "projectId": self.firebase_project_id,
                "appId": self.firebase_app_id,
                "messagingSenderId": self.firebase_messaging_sender_id,
            }
            if self.firebase_configured
            else None,
        }


def load_settings() -> Settings:
    """Read settings from environment variables at request or startup time."""
    repo_root = Path(__file__).resolve().parent.parent
    local_bundle = os.getenv("LOCAL_BUNDLE_PATH", "").strip() or None
    local_shadow = os.getenv("LOCAL_SHADOW_PATH", "").strip() or None
    live_kalshi_env = (
        os.getenv("HOOPS_LIVE_KALSHI_FILE", "").strip()
        or os.getenv("LOCAL_LIVE_KALSHI_PATH", "").strip()
    )
    if live_kalshi_env:
        live_kalshi_file = live_kalshi_env
    elif local_shadow:
        live_kalshi_file = str(Path(local_shadow).parent / "live_kalshi.json")
    else:
        live_kalshi_file = "/var/lib/hoops-elo/live_kalshi.json"
    gcp_project = (
        os.getenv("GCP_PROJECT_ID", "").strip()
        or os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
        or os.getenv("FIREBASE_PROJECT_ID", "").strip()
        or None
    )

    # Default FIRESTORE_ENABLED to true when no local bundle is specified,
    # keeping Cloud Run zero-config while local smoke tests stay clean.
    default_fs = local_bundle is None
    firestore_enabled = _parse_bool(os.getenv("FIRESTORE_ENABLED"), default=default_fs)

    dist_env = os.getenv("FRONTEND_DIST_DIR", "").strip()
    dist_dir = Path(dist_env) if dist_env else repo_root / "frontend" / "dist"
    if not dist_dir.is_absolute():
        dist_dir = (repo_root / dist_dir).resolve()

    try:
        cache_ttl = max(0, int(os.getenv("CACHE_TTL_SECONDS", "90")))
    except ValueError:
        cache_ttl = 90

    fb_project = os.getenv("FIREBASE_PROJECT_ID", "").strip() or (gcp_project or "")

    return Settings(
        firestore_enabled=firestore_enabled,
        gcp_project_id=gcp_project,
        firestore_database=os.getenv("FIRESTORE_DATABASE", "(default)").strip() or "(default)",
        cache_ttl_seconds=cache_ttl,
        local_bundle_path=local_bundle,
        frontend_dist_dir=dist_dir,
        cors_origins=_parse_csv(os.getenv("CORS_ORIGINS")),
        firebase_api_key=os.getenv("FIREBASE_API_KEY", "").strip(),
        firebase_auth_domain=os.getenv("FIREBASE_AUTH_DOMAIN", "").strip(),
        firebase_project_id=fb_project,
        firebase_app_id=os.getenv("FIREBASE_APP_ID", "").strip(),
        firebase_messaging_sender_id=os.getenv("FIREBASE_MESSAGING_SENDER_ID", "").strip(),
        local_shadow_path=local_shadow,
        live_kalshi_file=live_kalshi_file,
    )
