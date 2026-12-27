"""Firebase ID token verification for protected API routes."""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings, load_settings

logger = logging.getLogger("hoops_elo.auth")
_bearer_scheme = HTTPBearer(auto_error=False)
_init_lock = threading.Lock()
_firebase_app_initialized = False


def _ensure_firebase_app(settings: Settings) -> bool:
    """Initialize firebase_admin once if available and configured."""
    global _firebase_app_initialized
    if _firebase_app_initialized:
        return True

    with _init_lock:
        if _firebase_app_initialized:
            return True
        try:
            import firebase_admin  # type: ignore[import-untyped]
        except ImportError:
            logger.warning("firebase-admin is not installed; ID token verification unavailable.")
            return False

        try:
            if not firebase_admin._apps:
                options: Dict[str, Any] = {}
                project_id = settings.firebase_project_id or settings.gcp_project_id
                if project_id:
                    options["projectId"] = project_id
                firebase_admin.initialize_app(options=options or None)
            _firebase_app_initialized = True
            return True
        except Exception as exc:
            logger.error("Failed to initialize Firebase Admin SDK: %s", exc)
            return False


def verify_firebase_token(token: str, settings: Settings) -> Dict[str, Any]:
    """Verify a Firebase ID token and return decoded claims."""
    if not _ensure_firebase_app(settings):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is not configured on this server.",
        )

    try:
        from firebase_admin import auth as fb_auth  # type: ignore[import-untyped]

        decoded = fb_auth.verify_id_token(token, check_revoked=False)
        return dict(decoded)
    except HTTPException:
        raise
    except Exception as exc:
        logger.info("Rejected invalid Firebase token: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> Dict[str, Any]:
    """FastAPI dependency returning verified Firebase user claims."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer authorization token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    settings = load_settings()
    decoded = verify_firebase_token(credentials.credentials, settings)
    return {
        "uid": decoded.get("uid") or decoded.get("sub"),
        "email": decoded.get("email"),
        "email_verified": bool(decoded.get("email_verified", False)),
        "name": decoded.get("name"),
        "picture": decoded.get("picture"),
        "sign_in_provider": (decoded.get("firebase") or {}).get("sign_in_provider"),
    }
