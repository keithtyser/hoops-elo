export type Gender = 'M' | 'W';
export type GameScope = 'upcoming' | 'recent';
export type MatchupSite = 'home' | 'neutral' | 'away';

export interface EloParams {
  base_elo: number;
  elo_per_point: number;
  hca_points: number;
  spread_sigma: number;
  avg_tempo: number;
  avg_ppp_100: number;
}

export interface SeasonMeta {
  season: number;
  season_label: string;
  updated_at: string;
  games_through_date: string;
  upcoming_through_date: string;
  counts: {
    men_teams: number;
    women_teams: number;
    men_completed_d1: number;
    women_completed_d1: number;
    men_upcoming: number;
    women_upcoming: number;
  };
  elo_params: {
    M: EloParams;
    W: EloParams;
  };
}

export interface TeamRating {
  team_id: string;
  name: string;
  display_name: string;
  abbrev: string;
  conference: string;
  logo?: string | null;
  color?: string | null;
  rank: number;
  prev_rank_7d?: number | null;
  ap_rank?: number | null;
  coaches_rank?: number | null;
  wins: number;
  losses: number;
  d1_wins?: number;
  d1_losses?: number;
  elo: number;
  elo_delta_7d: number;
  elo_delta_last_game?: number | null;
  power_spread: number;
  off_elo: number;
  def_elo: number;
  off_pts_per_100?: number | null;
  def_pts_per_100?: number | null;
  tempo?: number | null;
  sos_elo?: number | null;
  sos_rank?: number | null;
  streak?: string | null;
  recent_sparkline?: number[];
}

export interface RatingsSnapshot {
  gender: Gender;
  season: number;
  updated_at: string;
  teams: TeamRating[];
  total_teams?: number;
  filtered_teams?: number;
}

export interface TeamHistoryEntry {
  date: string;
  elo: number;
  opp_id: string;
  opp_name: string;
  opp_rank?: number | null;
  loc: 'H' | 'A' | 'N' | string;
  team_score: number;
  opp_score: number;
  pred_spread?: number | null;
  win_prob?: number | null;
  won: boolean;
  elo_change: number;
}

export interface TeamUpcomingEntry {
  game_id: string;
  date: string;
  tipoff_utc?: string | null;
  opp_id: string;
  opp_name: string;
  opp_logo?: string | null;
  opp_rank?: number | null;
  loc: 'H' | 'A' | 'N' | string;
  pred_spread: number;
  win_prob: number;
  market_spread?: number | null;
}

export interface TeamDetail extends TeamRating {
  elo_history: TeamHistoryEntry[];
  upcoming_games: TeamUpcomingEntry[];
}

export interface GameItem {
  game_id: string;
  gender: Gender;
  date: string;
  tipoff_utc?: string | null;
  status: string;
  neutral_site: boolean;
  conference_game: boolean;
  away_id: string;
  away_name: string;
  away_abbrev: string;
  away_logo?: string | null;
  away_rank?: number | null;
  away_elo?: number | null;
  away_record?: string | null;
  home_id: string;
  home_name: string;
  home_abbrev: string;
  home_logo?: string | null;
  home_rank?: number | null;
  home_elo?: number | null;
  home_record?: string | null;
  pred_home_spread: number;
  pred_home_win_prob: number;
  pred_home_score?: number | null;
  pred_away_score?: number | null;
  pred_total?: number | null;
  market_home_spread?: number | null;
  market_total?: number | null;
  spread_edge?: number | null;
  away_score?: number | null;
  home_score?: number | null;
  actual_home_margin?: number | null;
  model_correct?: boolean | null;
  ats_result?: string | null;
}

export interface GamesSnapshot {
  gender: Gender;
  kind: GameScope;
  updated_at: string;
  games: GameItem[];
}

export interface ModelMetrics {
  n_games?: number;
  spread_mae: number | null;
  spread_rmse: number | null;
  brier: number | null;
  log_loss: number | null;
  straight_up_acc: number | null;
  ats_wins?: number;
  ats_losses?: number;
  ats_pushes?: number;
  ats_pct?: number | null;
  exact_roi_pct?: number | null;
  avg_clv_pts?: number | null;
}

export interface MarketMetrics {
  n_games: number;
  spread_mae: number | null;
  spread_rmse: number | null;
  brier: number | null;
  log_loss?: number | null;
  straight_up_acc: number | null;
  model_matched?: Partial<ModelMetrics>;
  legacy_matched?: Partial<ModelMetrics>;
}

export interface CalibrationBin {
  bin_label: string;
  pred_mean: number;
  actual_rate: number;
  n: number;
}

export interface RollingPerformancePoint {
  date: string;
  cum_games: number;
  model_mae: number | null;
  market_mae?: number | null;
  legacy_mae: number | null;
  model_brier: number | null;
  market_brier?: number | null;
  legacy_brier: number | null;
}

export interface EdgeBucketATS {
  bucket: string;
  n_games?: number;
  wins: number;
  losses: number;
  pushes: number;
  pct: number | null;
  exact_roi_pct?: number | null;
  avg_clv_pts?: number | null;
}

export interface NotableGame {
  game_id?: string;
  date?: string;
  home_name?: string;
  away_name?: string;
  home_abbrev?: string;
  away_abbrev?: string;
  home_score?: number | null;
  away_score?: number | null;
  pred_home_spread?: number | null;
  pred_home_win_prob?: number | null;
  market_home_spread?: number | null;
  spread_edge?: number | null;
  clv_pts?: number | null;
  ats_result?: string | null;
  note?: string | null;
  [key: string]: unknown;
}

export interface BacktestPeriodSummary {
  season_label: string;
  date_range: string;
  n_d1_games: number;
  n_market_matched: number;
  model_metrics: ModelMetrics;
  market_metrics: MarketMetrics;
  calibration_bins: CalibrationBin[];
  rolling_performance?: RollingPerformancePoint[];
  edge_buckets_ats: EdgeBucketATS[];
}

export interface BacktestMarketPeriodStats {
  n_bets: number;
  win_pct: number | null;
  flat_roi_pct: number | null;
  kelly_roi_pct: number | null;
  avg_clv_pts: number | null;
  p_win_1szn_pct: number | null;
  p_win_1szn_kelly_pct?: number | null;
  max_drawdown_pct?: number | null;
}

export interface BacktestMarketScorecardRow {
  market_key: string;
  label: string;
  market_type: 'spread' | 'total' | 'moneyline';
  timing: 'open' | 'close';
  enabled: boolean;
  cv_2025_2026: BacktestMarketPeriodStats;
  blind_2027: BacktestMarketPeriodStats;
}

export type BacktestSizingKey = 'flat' | 'k25' | 'k50' | 'k100';

export interface BacktestSizingTier {
  key: BacktestSizingKey;
  label: string;
  final_bankroll: number;
  total_return_pct: number;
  max_drawdown_pct: number;
  roi_pct: number;
  avg_stake_pct?: number | null;
  max_stake_pct?: number | null;
  max_daily_exposure_pct?: number | null;
}

export interface BacktestPortfolioPeriodSummary {
  label: string;
  n_bets: number;
  n_days: number;
  wins: number;
  losses: number;
  pushes: number;
  win_pct: number;
  flat_roi_pct: number;
  kelly_roi_pct: number;
  avg_clv_pts: number | null;
  sharpe: number;
  p_win_1szn_flat_pct: number;
  p_win_1szn_kelly_pct: number;
  sizing_tiers: BacktestSizingTier[];
}

export interface BacktestEquityPoint {
  date: string;
  flat: number;
  k25: number;
  k50: number;
  k100: number;
}

export interface BacktestPortfolioSeasonData {
  season: number;
  label: string;
  date_range: string;
  summary: BacktestPortfolioPeriodSummary;
  equity_curve: BacktestEquityPoint[];
}

export interface BacktestPortfolioData {
  starting_bankroll: number;
  flat_unit_usd: number;
  policy_label: string;
  disclaimer: string;
  cv_2025_2026: BacktestPortfolioPeriodSummary;
  blind_2027: BacktestPortfolioPeriodSummary;
  seasons: {
    '2025': BacktestPortfolioSeasonData;
    '2026': BacktestPortfolioSeasonData;
    '2027': BacktestPortfolioSeasonData;
  };
}

export interface BacktestData {
  gender: Gender;
  season: number;
  through_date: string;
  date_range?: string;
  model_version?: string;
  model_label?: string;
  market_label?: string;
  n_d1_games: number;
  n_market_matched: number;
  model_metrics: ModelMetrics;
  legacy_elo_metrics: ModelMetrics;
  market_metrics: MarketMetrics;
  calibration_bins: CalibrationBin[];
  rolling_performance: RollingPerformancePoint[];
  edge_buckets_ats: EdgeBucketATS[];
  biggest_upsets: NotableGame[];
  best_calls: NotableGame[];
  cv_summary?: BacktestPeriodSummary;
  market_scorecard?: BacktestMarketScorecardRow[];
  portfolio_backtest?: BacktestPortfolioData;
}

export interface MatchupRequest {
  gender: Gender;
  team_a_id: string;
  team_b_id: string;
  site: MatchupSite;
  market_spread_a?: number | null;
  longshot_bias?: boolean;
}

export interface MatchupTeamSummary {
  team_id: string;
  name: string;
  display_name: string;
  abbrev: string;
  conference: string;
  logo?: string | null;
  color?: string | null;
  rank?: number | null;
  ap_rank?: number | null;
  record: string;
  elo: number;
  off_elo?: number | null;
  def_elo?: number | null;
  off_pts_per_100?: number | null;
  def_pts_per_100?: number | null;
  tempo?: number | null;
  sos_rank?: number | null;
}

export interface MatchupResponse {
  gender: Gender;
  site: MatchupSite;
  longshot_bias: boolean;
  team_a: MatchupTeamSummary;
  team_b: MatchupTeamSummary;
  elo_diff: number;
  hca_points: number;
  hca_elo_adj: number;
  effective_elo_diff: number;
  pred_spread_a: number;
  raw_win_prob_a: number;
  raw_win_prob_b: number;
  win_prob_a: number;
  win_prob_b: number;
  logistic_elo_win_prob_a: number;
  fair_american_odds_a: number | null;
  fair_american_odds_b: number | null;
  fair_decimal_odds_a: number | null;
  fair_decimal_odds_b: number | null;
  projected_pace: number;
  projected_score_a: number;
  projected_score_b: number;
  projected_total: number;
  params: EloParams;
  market?: {
    market_spread_a: number;
    spread_edge_a: number;
    cover_prob_a: number;
    cover_prob_b: number;
    recommended_side: 'A' | 'B' | 'even';
    recommended_edge: number;
  } | null;
}

export interface RuntimeConfig {
  firebaseEnabled: boolean;
  firebase: {
    apiKey: string;
    authDomain: string;
    projectId: string;
    appId: string;
    messagingSenderId: string;
  } | null;
}

export interface UserFavorite {
  id: string; // "{gender}_{team_id}"
  gender: Gender;
  team_id: string;
  added_at: string;
}

export interface UserPick {
  game_id: string;
  gender: Gender;
  date: string;
  away_id: string;
  away_name: string;
  away_abbrev?: string;
  home_id: string;
  home_name: string;
  home_abbrev?: string;
  pick_side: 'home' | 'away';
  pick_type: 'spread' | 'ml';
  line_home_spread?: number | null;
  market_home_spread?: number | null;
  pred_home_spread: number;
  note?: string;
  created_at: string;
  updated_at: string;
}

export interface SavedMatchup {
  id: string;
  gender: Gender;
  team_a_id: string;
  team_a_name: string;
  team_a_abbrev?: string;
  team_b_id: string;
  team_b_name: string;
  team_b_abbrev?: string;
  site: MatchupSite;
  pred_spread_a: number;
  win_prob_a: number;
  market_spread_a?: number | null;
  longshot_bias: boolean;
  created_at: string;
}

export type ShadowMarketType = 'spread' | 'total' | 'moneyline';
export type ShadowTiming = 'open' | 'close';
export type ShadowBetStatus = 'pending' | 'win' | 'loss' | 'push';

export interface ShadowSizingPolicy {
  method: string;
  max_bet_pct: number | null;
  max_daily_exposure_pct: number | null;
  min_bet_usd: number;
}

export interface ShadowSummary {
  current_equity: number;
  cash_available: number;
  open_exposure: number;
  net_pnl: number;
  roi_on_bankroll_pct: number;
  yield_on_staked_pct: number;
  total_staked: number;
  settled_bets: number;
  pending_bets: number;
  wins: number;
  losses: number;
  pushes: number;
  win_pct: number | null;
  avg_clv_pts: number | null;
  beat_close_pct: number | null;
  max_drawdown_pct: number;
  sharpe_est: number | null;
}

export interface ShadowEquityPoint {
  date: string;
  equity: number;
  cumulative_pnl: number;
  daily_pnl: number;
  bets_settled: number;
  cumulative_clv_pts: number;
}

export interface ShadowMarketStats {
  market_key: string;
  label: string;
  gender: Gender;
  bets: number;
  wins: number;
  losses: number;
  pushes: number;
  win_pct: number | null;
  staked: number;
  net_pnl: number;
  roi_pct: number;
  avg_clv_pts: number | null;
}

export interface ShadowBet {
  bet_id: string;
  locked_at_utc: string;
  game_id: string;
  gender: Gender;
  date: string;
  tipoff_utc?: string | null;
  away_name: string;
  away_abbrev: string;
  away_logo?: string | null;
  home_name: string;
  home_abbrev: string;
  home_logo?: string | null;
  market_type: ShadowMarketType;
  timing: ShadowTiming;
  market_label: string;
  selection: string;
  book?: string | null;
  locked_line: number | null;
  locked_odds: number;
  model_line: number | null;
  edge_pts: number | null;
  cover_prob: number | null;
  ev_pct: number | null;
  stake_usd: number;
  stake_pct: number;
  to_win_usd: number;
  closing_line: number | null;
  clv_pts: number | null;
  status: ShadowBetStatus;
  away_score: number | null;
  home_score: number | null;
  pnl_usd: number | null;
  equity_after: number | null;
  settled_at_utc: string | null;
}

export interface ShadowDailyLogEntry {
  date: string;
  bets_placed?: number;
  bets_settled?: number;
  daily_pnl?: number;
  ending_equity?: number;
  note?: string;
  [key: string]: unknown;
}

export type ShadowStateCode = 'FL' | 'CA' | 'MA';

export interface ShadowBookStats {
  book: string;
  bets: number;
  wins: number;
  losses: number;
  pushes: number;
  win_pct: number | null;
  staked: number;
  net_pnl: number;
  roi_pct: number;
}

export interface StateShadowPortfolio extends ShadowPortfolio {
  state_code: ShadowStateCode;
  state_name: string;
  tagline: string;
  legal_venues: string[];
  restrictions: string[];
  by_book?: ShadowBookStats[];
}

export interface ShadowPortfolio {
  updated_at: string | null;
  inception_date: string | null;
  starting_bankroll: number;
  sizing_policy: ShadowSizingPolicy;
  summary: ShadowSummary;
  equity_curve: ShadowEquityPoint[];
  by_market: ShadowMarketStats[];
  active_bets: ShadowBet[];
  settled_bets: ShadowBet[];
  daily_log?: ShadowDailyLogEntry[];
  default_state?: ShadowStateCode;
  portfolios?: Partial<Record<ShadowStateCode, StateShadowPortfolio>>;
}

export type LiveKalshiMode = 'live' | 'dry_run' | 'read_only' | 'standby';

export interface LiveKalshiAccount {
  kalshi_cash_usd: number;
  basketball_equity_usd: number;
  basketball_cash_available_usd: number;
  open_exposure_usd: number;
  non_basketball_positions_ignored: number;
  total_fees_paid_usd: number;
  total_contracts_filled: number;
  api_synced_at: string | null;
}

export interface LiveKalshiSummary extends ShadowSummary {
  total_fees_paid_usd?: number;
  total_contracts_filled?: number;
  fill_rate_pct?: number | null;
}

export interface LiveKalshiBet extends ShadowBet {
  ticker?: string | null;
  side?: 'yes' | 'no' | 'YES' | 'NO' | string | null;
  contracts_filled?: number | null;
  avg_fill_cents?: number | null;
  fee_usd?: number | null;
  order_id?: string | null;
  reconciled_with_kalshi?: boolean;
}

export interface LiveKalshiPortfolio {
  mode: LiveKalshiMode;
  updated_at: string | null;
  inception_date: string | null;
  starting_bankroll: number;
  account: LiveKalshiAccount;
  sizing_policy: ShadowSizingPolicy;
  summary: LiveKalshiSummary;
  equity_curve: ShadowEquityPoint[];
  by_market: ShadowMarketStats[];
  active_bets: LiveKalshiBet[];
  settled_bets: LiveKalshiBet[];
  daily_log?: ShadowDailyLogEntry[];
}
