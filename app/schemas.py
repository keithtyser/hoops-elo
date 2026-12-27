"""Pydantic request and response models for Hoops Elo API endpoints."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


Gender = Literal["M", "W"]
GameScope = Literal["upcoming", "recent"]
MatchupSite = Literal["home", "neutral", "away"]


class MatchupRequest(BaseModel):
    gender: Gender
    team_a_id: str = Field(..., min_length=1, max_length=64)
    team_b_id: str = Field(..., min_length=1, max_length=64)
    site: MatchupSite = "neutral"
    market_spread_a: Optional[float] = Field(
        default=None,
        ge=-80.0,
        le=80.0,
        description="Market spread from Team A perspective (positive means Team A is favored).",
    )
    longshot_bias: bool = False


class MatchupTeamSummary(BaseModel):
    team_id: str
    name: str
    display_name: str
    abbrev: str
    conference: str
    logo: Optional[str] = None
    color: Optional[str] = None
    rank: Optional[int] = None
    ap_rank: Optional[int] = None
    record: str
    elo: float
    off_elo: Optional[float] = None
    def_elo: Optional[float] = None
    off_pts_per_100: Optional[float] = None
    def_pts_per_100: Optional[float] = None
    tempo: Optional[float] = None
    sos_rank: Optional[int] = None


class MarketComparison(BaseModel):
    market_spread_a: float
    spread_edge_a: float
    cover_prob_a: float
    cover_prob_b: float
    recommended_side: Literal["A", "B", "even"]
    recommended_edge: float


class MatchupResponse(BaseModel):
    gender: Gender
    site: MatchupSite
    longshot_bias: bool
    team_a: MatchupTeamSummary
    team_b: MatchupTeamSummary
    elo_diff: float
    hca_points: float
    hca_elo_adj: float
    effective_elo_diff: float
    pred_spread_a: float
    raw_win_prob_a: float
    raw_win_prob_b: float
    win_prob_a: float
    win_prob_b: float
    logistic_elo_win_prob_a: float
    fair_american_odds_a: Optional[int]
    fair_american_odds_b: Optional[int]
    fair_decimal_odds_a: Optional[float]
    fair_decimal_odds_b: Optional[float]
    projected_pace: float
    projected_score_a: float
    projected_score_b: float
    projected_total: float
    params: dict
    market: Optional[MarketComparison] = None
