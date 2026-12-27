"""Native Cloud Firestore reader with TTL cache and local JSON bundle fallback."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .config import Settings

logger = logging.getLogger("hoops_elo.data")


class _TTLCache:
    def __init__(self, ttl_seconds: int) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._store: Dict[str, Tuple[float, Any]] = {}

    def get(self, key: str) -> Tuple[bool, Any]:
        if self._ttl <= 0:
            return False, None
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return False, None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return False, None
            return True, value

    def set(self, key: str, value: Any) -> None:
        if self._ttl <= 0:
            return
        with self._lock:
            self._store[key] = (time.monotonic() + self._ttl, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class HoopsDataStore:
    """Reads public read-only snapshots from native Cloud Firestore or a local JSON bundle.

    Canonical local bundle structure matches Firestore document paths:
    {
      "meta": { ... },                  # meta/season_2027
      "ratings_snapshots": {
        "M": { ... },                   # ratings_snapshots/M
        "W": { ... }                    # ratings_snapshots/W
      },
      "games_snapshots": {
        "M_upcoming": { ... },          # games_snapshots/M_upcoming
        "M_recent": { ... },            # games_snapshots/M_recent
        "W_upcoming": { ... },
        "W_recent": { ... }
      },
      "teams_M": { "<team_id>": { ... } },
      "teams_W": { "<team_id>": { ... } },
      "backtest_2027": {
        "M": { ... },
        "W": { ... }
      },
      "shadow_portfolio": {
        "current": { ... }
      },
      "live_kalshi": {
        "current": { ... }
      }
    }
    """

    LIVE_KALSHI_TTL_SECONDS = 15

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cache = _TTLCache(settings.cache_ttl_seconds)
        live_ttl = (
            min(self.LIVE_KALSHI_TTL_SECONDS, settings.cache_ttl_seconds)
            if settings.cache_ttl_seconds > 0
            else 0
        )
        self._live_kalshi_ttl_seconds = live_ttl
        self._live_kalshi_doc_cache = _TTLCache(live_ttl)
        self._fs_lock = threading.Lock()
        self._fs_client: Any = None
        self._local_lock = threading.Lock()
        self._local_bundle: Optional[Dict[str, Any]] = None
        self._local_mtime: float = -1.0
        self._shadow_lock = threading.Lock()
        self._shadow_data: Optional[Dict[str, Any]] = None
        self._shadow_mtime: float = -1.0
        self._shadow_loaded_at: float = 0.0
        self._live_kalshi_lock = threading.Lock()
        self._live_kalshi_data: Optional[Dict[str, Any]] = None
        self._live_kalshi_mtime: float = -1.0
        self._live_kalshi_loaded_at: float = 0.0

    @property
    def source_name(self) -> str:
        if self.settings.firestore_enabled:
            return "firestore"
        if self.settings.local_bundle_path:
            return "local"
        return "unconfigured"

    def _get_firestore_client(self) -> Any:
        if self._fs_client is not None:
            return self._fs_client
        with self._fs_lock:
            if self._fs_client is not None:
                return self._fs_client
            from google.cloud import firestore  # type: ignore[import-untyped]

            kwargs: Dict[str, Any] = {}
            if self.settings.gcp_project_id:
                kwargs["project"] = self.settings.gcp_project_id
            if self.settings.firestore_database and self.settings.firestore_database != "(default)":
                kwargs["database"] = self.settings.firestore_database
            self._fs_client = firestore.Client(**kwargs)
            logger.info(
                "Connected to Cloud Firestore (project=%s, database=%s)",
                self.settings.gcp_project_id or "ADC-default",
                self.settings.firestore_database,
            )
            return self._fs_client

    def _load_local_bundle(self) -> Optional[Dict[str, Any]]:
        path_str = self.settings.local_bundle_path
        if not path_str:
            return None
        path = Path(path_str)
        if not path.is_file():
            logger.warning("LOCAL_BUNDLE_PATH file not found: %s", path)
            return None
        mtime = path.stat().st_mtime
        with self._local_lock:
            if self._local_bundle is not None and mtime == self._local_mtime:
                return self._local_bundle
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            self._local_bundle = data
            self._local_mtime = mtime
            self._cache.clear()
            self._live_kalshi_doc_cache.clear()
            logger.info("Loaded local JSON bundle from %s", path)
            return self._local_bundle

    def _load_local_shadow(self) -> Optional[Dict[str, Any]]:
        path_str = self.settings.local_shadow_path
        if not path_str:
            return None
        path = Path(path_str)
        if not path.is_file():
            logger.warning("LOCAL_SHADOW_PATH file not found: %s", path)
            return None
        try:
            mtime = path.stat().st_mtime
        except OSError as exc:
            logger.warning("Unable to stat LOCAL_SHADOW_PATH %s: %s", path, exc)
            return None

        now = time.monotonic()
        ttl = self.settings.cache_ttl_seconds
        with self._shadow_lock:
            cache_valid = (
                self._shadow_data is not None
                and mtime == self._shadow_mtime
                and ttl > 0
                and (now - self._shadow_loaded_at) < ttl
            )
            if cache_valid:
                return self._shadow_data
            try:
                with path.open("r", encoding="utf-8") as handle:
                    data = json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to load LOCAL_SHADOW_PATH %s: %s", path, exc)
                return None
            if not isinstance(data, dict):
                logger.warning("LOCAL_SHADOW_PATH root JSON must be an object: %s", path)
                return None
            self._shadow_data = data
            self._shadow_mtime = mtime
            self._shadow_loaded_at = now
            logger.info("Loaded local shadow portfolio from %s", path)
            return self._shadow_data

    def _load_local_live_kalshi(self) -> Optional[Dict[str, Any]]:
        path_str = self.settings.live_kalshi_file
        if not path_str:
            return None
        path = Path(path_str)
        if not path.is_file():
            logger.debug("HOOPS_LIVE_KALSHI_FILE not found: %s", path)
            return None
        try:
            mtime = path.stat().st_mtime
        except OSError as exc:
            logger.warning("Unable to stat HOOPS_LIVE_KALSHI_FILE %s: %s", path, exc)
            return None

        now = time.monotonic()
        ttl = self._live_kalshi_ttl_seconds
        with self._live_kalshi_lock:
            cache_valid = (
                self._live_kalshi_data is not None
                and mtime == self._live_kalshi_mtime
                and ttl > 0
                and (now - self._live_kalshi_loaded_at) < ttl
            )
            if cache_valid:
                return self._live_kalshi_data
            try:
                with path.open("r", encoding="utf-8") as handle:
                    data = json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to load HOOPS_LIVE_KALSHI_FILE %s: %s", path, exc)
                return None
            if not isinstance(data, dict):
                logger.warning("HOOPS_LIVE_KALSHI_FILE root JSON must be an object: %s", path)
                return None
            self._live_kalshi_data = data
            self._live_kalshi_mtime = mtime
            self._live_kalshi_loaded_at = now
            logger.info("Loaded local live Kalshi portfolio from %s", path)
            return self._live_kalshi_data

    def _read_firestore_doc(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        client = self._get_firestore_client()
        snapshot = client.collection(collection).document(doc_id).get()
        if not snapshot.exists:
            return None
        return snapshot.to_dict()

    def _read_local_doc(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        bundle = self._load_local_bundle()
        if not isinstance(bundle, dict):
            return None

        if collection == "meta" and doc_id == "season_2027":
            meta_node = bundle.get("meta")
            if isinstance(meta_node, dict):
                if "season_2027" in meta_node and isinstance(meta_node["season_2027"], dict):
                    return meta_node["season_2027"]
                return meta_node
            return None

        section = bundle.get(collection)
        if isinstance(section, dict):
            doc = section.get(doc_id)
            if isinstance(doc, dict):
                return doc
        return None

    def get_document(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        cache_key = f"{collection}/{doc_id}"
        hit, value = self._cache.get(cache_key)
        if hit:
            return value

        if self.settings.firestore_enabled:
            doc = self._read_firestore_doc(collection, doc_id)
        elif self.settings.local_bundle_path:
            doc = self._read_local_doc(collection, doc_id)
        else:
            return None

        if doc is not None:
            self._cache.set(cache_key, doc)
        return doc

    def get_meta(self) -> Optional[Dict[str, Any]]:
        return self.get_document("meta", "season_2027")

    def get_ratings(self, gender: str) -> Optional[Dict[str, Any]]:
        return self.get_document("ratings_snapshots", gender)

    def get_team(self, gender: str, team_id: str) -> Optional[Dict[str, Any]]:
        return self.get_document(f"teams_{gender}", team_id)

    def get_games(self, gender: str, scope: str) -> Optional[Dict[str, Any]]:
        return self.get_document("games_snapshots", f"{gender}_{scope}")

    def get_backtest(self, gender: str) -> Optional[Dict[str, Any]]:
        return self.get_document("backtest_2027", gender)

    def get_shadow_portfolio(self) -> Optional[Dict[str, Any]]:
        if self.settings.local_shadow_path:
            local_shadow = self._load_local_shadow()
            if local_shadow is not None:
                return local_shadow
        if self.settings.firestore_enabled:
            return self.get_document("shadow_portfolio", "current")
        if self.settings.local_bundle_path:
            return self.get_document("shadow_portfolio", "current")
        return None

    def get_live_kalshi(self) -> Optional[Dict[str, Any]]:
        if self.settings.live_kalshi_file:
            local_live = self._load_local_live_kalshi()
            if local_live is not None:
                return local_live

        cache_key = "live_kalshi/current"
        hit, value = self._live_kalshi_doc_cache.get(cache_key)
        if hit:
            return value

        if self.settings.firestore_enabled:
            doc = self._read_firestore_doc("live_kalshi", "current")
        elif self.settings.local_bundle_path:
            doc = self._read_local_doc("live_kalshi", "current")
        else:
            return None

        if doc is not None:
            self._live_kalshi_doc_cache.set(cache_key, doc)
        return doc

    def find_team_rating(self, gender: str, team_id: str) -> Optional[Dict[str, Any]]:
        """Look up a team's published summary rating (fast path via cached snapshot)."""
        snapshot = self.get_ratings(gender)
        if snapshot and isinstance(snapshot.get("teams"), list):
            target = str(team_id)
            for row in snapshot["teams"]:
                if isinstance(row, dict) and str(row.get("team_id")) == target:
                    return row
        return self.get_team(gender, team_id)
