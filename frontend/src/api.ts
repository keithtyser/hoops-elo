import type {
  BacktestData,
  GameScope,
  GamesSnapshot,
  Gender,
  LiveKalshiPortfolio,
  MatchupRequest,
  MatchupResponse,
  RatingsSnapshot,
  RuntimeConfig,
  SeasonMeta,
  ShadowPortfolio,
  TeamDetail,
} from './types';

class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const payload = (await res.json()) as { detail?: string };
      if (payload?.detail) detail = payload.detail;
    } catch {
      // ignore non-JSON errors
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export const api = {
  getConfig: () => fetchJson<RuntimeConfig>('/api/config'),
  getMeta: () => fetchJson<SeasonMeta>('/api/meta'),
  getRatings: (gender: Gender, params?: { q?: string; conf?: string }) => {
    const sp = new URLSearchParams();
    if (params?.q) sp.set('q', params.q);
    if (params?.conf && params.conf !== 'all') sp.set('conf', params.conf);
    const qs = sp.toString();
    return fetchJson<RatingsSnapshot>(`/api/ratings/${gender}${qs ? `?${qs}` : ''}`);
  },
  getTeamDetail: (gender: Gender, teamId: string) =>
    fetchJson<TeamDetail>(`/api/team/${gender}/${encodeURIComponent(teamId)}`),
  getGames: (gender: Gender, scope: GameScope) =>
    fetchJson<GamesSnapshot>(`/api/games/${gender}?scope=${scope}`),
  getBacktest: (gender: Gender) => fetchJson<BacktestData>(`/api/backtest/${gender}`),
  getShadowPortfolio: () => fetchJson<ShadowPortfolio>('/api/shadow'),
  getLiveKalshi: () => fetchJson<LiveKalshiPortfolio>('/api/live-kalshi'),
  computeMatchup: (payload: MatchupRequest) =>
    fetchJson<MatchupResponse>('/api/matchup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  verifyMe: (idToken: string) =>
    fetchJson<{ user: Record<string, unknown> }>('/api/me', {
      headers: { Authorization: `Bearer ${idToken}` },
    }),
};

export { ApiError };
