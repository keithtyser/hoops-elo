"""Transparent Elo matchup math, odds conversion, and Goto longshot bias."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple


DEFAULT_ELO_PARAMS: Dict[str, Dict[str, float]] = {
    "M": {
        "base_elo": 1500.0,
        "elo_per_point": 25.0,
        "hca_points": 3.5,
        "spread_sigma": 11.0,
        "avg_tempo": 68.0,
        "avg_ppp_100": 106.0,
    },
    "W": {
        "base_elo": 1500.0,
        "elo_per_point": 22.0,
        "hca_points": 3.0,
        "spread_sigma": 12.0,
        "avg_tempo": 70.0,
        "avg_ppp_100": 95.0,
    },
}


def normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function via math.erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def apply_longshot_bias(p_raw: float, overround: float = 0.045) -> float:
    """Apply the inverse Goto favorite-longshot adjustment.

    Adds a symmetric bookmaker-style overround proportional to each side's
    binary standard-error ratio sqrt(1 - p) (the exact inverse of Goto vig
    removal), then normalizes back to sum to 1.0. Leaves 50/50 unchanged and
    slightly lifts longshots while trimming heavy favorites.
    """
    p = min(max(float(p_raw), 1e-6), 1.0 - 1e-6)
    q = 1.0 - p
    se_p = math.sqrt(q)
    se_q = math.sqrt(p)
    denom = se_p + se_q
    if denom <= 0:
        return p
    biased_p = p + overround * (se_p / denom)
    biased_q = q + overround * (se_q / denom)
    return min(max(biased_p / (biased_p + biased_q), 1e-6), 1.0 - 1e-6)


def to_american_odds(prob: float) -> Optional[int]:
    """Convert win probability (0, 1) to rounded American odds."""
    if prob <= 1e-6 or prob >= 1.0 - 1e-6:
        return None
    if prob > 0.5:
        return int(round(-100.0 * prob / (1.0 - prob)))
    return int(round(100.0 * (1.0 - prob) / prob))


def to_decimal_odds(prob: float) -> Optional[float]:
    """Convert win probability (0, 1) to decimal odds."""
    if prob <= 1e-6 or prob >= 1.0 - 1e-6:
        return None
    return round(1.0 / prob, 3)


def resolve_elo_params(gender: str, meta: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Merge published meta.elo_params[gender] onto safe numeric defaults."""
    base = dict(DEFAULT_ELO_PARAMS["M" if gender == "M" else "W"])
    if not isinstance(meta, dict):
        return base
    published_map = meta.get("elo_params")
    if not isinstance(published_map, dict):
        return base
    published = published_map.get(gender)
    if not isinstance(published, dict):
        return base

    for key in ("base_elo", "elo_per_point", "hca_points", "spread_sigma", "avg_tempo", "avg_ppp_100"):
        val = published.get(key)
        if isinstance(val, (int, float)) and math.isfinite(val):
            base[key] = float(val)

    # Protect against division by zero if bad config is ever published.
    if base["elo_per_point"] <= 0:
        base["elo_per_point"] = DEFAULT_ELO_PARAMS[gender]["elo_per_point"]
    if base["spread_sigma"] <= 0:
        base["spread_sigma"] = DEFAULT_ELO_PARAMS[gender]["spread_sigma"]
    if base["avg_tempo"] <= 0:
        base["avg_tempo"] = DEFAULT_ELO_PARAMS[gender]["avg_tempo"]
    if base["avg_ppp_100"] <= 0:
        base["avg_ppp_100"] = DEFAULT_ELO_PARAMS[gender]["avg_ppp_100"]
    return base


def _safe_float(value: Any, fallback: float) -> float:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return fallback


def _team_summary(team: Dict[str, Any]) -> Dict[str, Any]:
    wins = int(team.get("wins", 0) or 0)
    losses = int(team.get("losses", 0) or 0)
    return {
        "team_id": str(team.get("team_id", "")),
        "name": str(team.get("name", "")),
        "display_name": str(team.get("display_name") or team.get("name", "")),
        "abbrev": str(team.get("abbrev") or str(team.get("name", ""))[:4].upper()),
        "conference": str(team.get("conference", "")),
        "logo": team.get("logo"),
        "color": team.get("color"),
        "rank": team.get("rank"),
        "ap_rank": team.get("ap_rank"),
        "record": f"{wins}-{losses}",
        "elo": round(float(team.get("elo", 1500.0)), 1),
        "off_elo": round(float(team["off_elo"]), 1) if team.get("off_elo") is not None else None,
        "def_elo": round(float(team["def_elo"]), 1) if team.get("def_elo") is not None else None,
        "off_pts_per_100": (
            round(float(team["off_pts_per_100"]), 1) if team.get("off_pts_per_100") is not None else None
        ),
        "def_pts_per_100": (
            round(float(team["def_pts_per_100"]), 1) if team.get("def_pts_per_100") is not None else None
        ),
        "tempo": round(float(team["tempo"]), 1) if team.get("tempo") is not None else None,
        "sos_rank": team.get("sos_rank"),
    }


def _project_scores(
    team_a: Dict[str, Any],
    team_b: Dict[str, Any],
    pred_spread_a: float,
    params: Dict[str, float],
) -> Tuple[float, float, float, float]:
    """Compute projected pace, total, and scores aligned with pred_spread_a."""
    avg_tempo = params["avg_tempo"]
    avg_ppp = params["avg_ppp_100"]

    tempo_a = _safe_float(team_a.get("tempo"), avg_tempo)
    tempo_b = _safe_float(team_b.get("tempo"), avg_tempo)
    pace = min(max(0.5 * (tempo_a + tempo_b), 52.0), 88.0)

    off_a = _safe_float(team_a.get("off_pts_per_100"), avg_ppp)
    def_a = _safe_float(team_a.get("def_pts_per_100"), avg_ppp)
    off_b = _safe_float(team_b.get("off_pts_per_100"), avg_ppp)
    def_b = _safe_float(team_b.get("def_pts_per_100"), avg_ppp)

    raw_ppp_a = off_a + def_b - avg_ppp
    raw_ppp_b = off_b + def_a - avg_ppp
    proj_total = min(max(pace * (raw_ppp_a + raw_ppp_b) / 100.0, 90.0), 210.0)
    proj_total = max(proj_total, abs(pred_spread_a) + 50.0)

    score_a = (proj_total + pred_spread_a) / 2.0
    score_b = (proj_total - pred_spread_a) / 2.0
    return pace, score_a, score_b, proj_total


def compute_matchup(
    gender: str,
    team_a: Dict[str, Any],
    team_b: Dict[str, Any],
    site: str,
    params: Dict[str, float],
    market_spread_a: Optional[float] = None,
    longshot_bias: bool = False,
) -> Dict[str, Any]:
    """Compute transparent head-to-head prediction from published ratings and Elo params."""
    elo_per_point = params["elo_per_point"]
    base_hca = params["hca_points"]
    sigma = params["spread_sigma"]

    elo_a = _safe_float(team_a.get("elo"), params["base_elo"])
    elo_b = _safe_float(team_b.get("elo"), params["base_elo"])
    elo_diff = elo_a - elo_b

    if site == "home":
        hca_points = base_hca
    elif site == "away":
        hca_points = -base_hca
    else:
        hca_points = 0.0

    hca_elo_adj = hca_points * elo_per_point
    effective_elo_diff = elo_diff + hca_elo_adj
    pred_spread_a = effective_elo_diff / elo_per_point

    raw_win_prob_a = min(max(normal_cdf(pred_spread_a / sigma), 1e-4), 1.0 - 1e-4)
    logistic_elo_prob_a = 1.0 / (1.0 + 10.0 ** (-max(min(effective_elo_diff, 4000.0), -4000.0) / 400.0))

    if longshot_bias:
        win_prob_a = apply_longshot_bias(raw_win_prob_a)
    else:
        win_prob_a = raw_win_prob_a
    win_prob_a = min(max(win_prob_a, 1e-4), 1.0 - 1e-4)
    win_prob_b = 1.0 - win_prob_a

    pace, score_a, score_b, total = _project_scores(team_a, team_b, pred_spread_a, params)

    market = None
    if market_spread_a is not None:
        edge_a = pred_spread_a - market_spread_a
        cover_a = min(max(normal_cdf(edge_a / sigma), 1e-4), 1.0 - 1e-4)
        if abs(edge_a) < 0.05:
            rec_side = "even"
        elif edge_a > 0:
            rec_side = "A"
        else:
            rec_side = "B"
        market = {
            "market_spread_a": round(market_spread_a, 2),
            "spread_edge_a": round(edge_a, 2),
            "cover_prob_a": round(cover_a, 4),
            "cover_prob_b": round(1.0 - cover_a, 4),
            "recommended_side": rec_side,
            "recommended_edge": round(abs(edge_a), 2),
        }

    return {
        "gender": gender,
        "site": site,
        "longshot_bias": longshot_bias,
        "team_a": _team_summary(team_a),
        "team_b": _team_summary(team_b),
        "elo_diff": round(elo_diff, 1),
        "hca_points": round(hca_points, 2),
        "hca_elo_adj": round(hca_elo_adj, 1),
        "effective_elo_diff": round(effective_elo_diff, 1),
        "pred_spread_a": round(pred_spread_a, 2),
        "raw_win_prob_a": round(raw_win_prob_a, 4),
        "raw_win_prob_b": round(1.0 - raw_win_prob_a, 4),
        "win_prob_a": round(win_prob_a, 4),
        "win_prob_b": round(win_prob_b, 4),
        "logistic_elo_win_prob_a": round(logistic_elo_prob_a, 4),
        "fair_american_odds_a": to_american_odds(win_prob_a),
        "fair_american_odds_b": to_american_odds(win_prob_b),
        "fair_decimal_odds_a": to_decimal_odds(win_prob_a),
        "fair_decimal_odds_b": to_decimal_odds(win_prob_b),
        "projected_pace": round(pace, 1),
        "projected_score_a": round(score_a, 1),
        "projected_score_b": round(score_b, 1),
        "projected_total": round(total, 1),
        "params": params,
        "market": market,
    }
