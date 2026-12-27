import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Clock,
  Search,
  Star,
  Target,
  Trophy,
} from 'lucide-react';
import { api } from '../api';
import { useApp } from '../context/AppContext';
import { useAuth } from '../context/AuthContext';
import type { BacktestData, TeamRating } from '../types';
import { fmtNumber, fmtPercent, fmtSigned, fmtUpdatedRelative } from '../utils/format';
import { EmptyState, ErrorBanner, LoadingSpinner } from '../components/EmptyState';
import { KpiCard } from '../components/KpiCard';
import { Sparkline } from '../components/Sparkline';
import { TeamBadge } from '../components/TeamBadge';

type SortKey =
  | 'rank'
  | 'name'
  | 'conference'
  | 'win_pct'
  | 'ap_rank'
  | 'elo'
  | 'elo_delta_7d'
  | 'off_elo'
  | 'def_elo'
  | 'sos_elo'
  | 'power_spread';

function getSortValue(team: TeamRating, key: SortKey): number | string {
  switch (key) {
    case 'rank':
      return team.rank ?? 9999;
    case 'name':
      return team.name.toLowerCase();
    case 'conference':
      return (team.conference || '').toLowerCase();
    case 'win_pct': {
      const total = team.wins + team.losses;
      return total > 0 ? team.wins / total : -1;
    }
    case 'ap_rank':
      return team.ap_rank ?? 999;
    case 'elo':
      return team.elo ?? 0;
    case 'elo_delta_7d':
      return team.elo_delta_7d ?? 0;
    case 'off_elo':
      return team.off_elo ?? 0;
    case 'def_elo':
      return team.def_elo ?? 0;
    case 'sos_elo':
      return team.sos_elo ?? 0;
    case 'power_spread':
      return team.power_spread ?? 0;
  }
}

export function RankingsPage() {
  const { gender, meta } = useApp();
  const { canSave, isFavorite, toggleFavorite } = useAuth();

  const [teams, setTeams] = useState<TeamRating[]>([]);
  const [backtest, setBacktest] = useState<BacktestData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [query, setQuery] = useState('');
  const [conference, setConference] = useState('all');
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [sortKey, setSortKey] = useState<SortKey>('rank');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc');

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [ratingsRes, btRes] = await Promise.all([
        api.getRatings(gender),
        api.getBacktest(gender).catch(() => null),
      ]);
      setTeams(ratingsRes.teams || []);
      setBacktest(btRes);
      setConference('all');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load rankings.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadData();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gender]);

  const conferences = useMemo(() => {
    const set = new Set<string>();
    teams.forEach((t) => {
      if (t.conference) set.add(t.conference);
    });
    return Array.from(set).sort((a, b) => a.localeCompare(b));
  }, [teams]);

  const filteredTeams = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = teams.filter((team) => {
      if (conference !== 'all' && team.conference !== conference) return false;
      if (favoritesOnly && !isFavorite(gender, team.team_id)) return false;
      if (q) {
        const hay = `${team.name} ${team.display_name} ${team.abbrev} ${team.conference}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    list.sort((a, b) => {
      const va = getSortValue(a, sortKey);
      const vb = getSortValue(b, sortKey);
      const cmp =
        typeof va === 'string' && typeof vb === 'string'
          ? va.localeCompare(vb)
          : (va as number) - (vb as number);
      return sortDir === 'asc' ? cmp : -cmp;
    });
    return list;
  }, [teams, query, conference, favoritesOnly, isFavorite, gender, sortKey, sortDir]);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortKey(key);
      // Higher is better for rating metrics; lower is better for ranks and names.
      setSortDir(
        key === 'rank' || key === 'ap_rank' || key === 'name' || key === 'conference' ? 'asc' : 'desc'
      );
    }
  };

  const renderSortIcon = (key: SortKey) => {
    if (sortKey !== key) return <ArrowUpDown className="h-3 w-3 opacity-35" />;
    return sortDir === 'asc' ? (
      <ArrowUp className="h-3 w-3 text-orange-500" />
    ) : (
      <ArrowDown className="h-3 w-3 text-orange-500" />
    );
  };

  const gamesScored =
    gender === 'M'
      ? meta?.counts.men_completed_d1 ?? backtest?.n_d1_games
      : meta?.counts.women_completed_d1 ?? backtest?.n_d1_games;

  const modelMae = backtest?.model_metrics.spread_mae;
  const modelBrier = backtest?.model_metrics.brier;

  const thClass =
    'sticky top-0 cursor-pointer select-none whitespace-nowrap bg-slate-50/95 px-3 py-2.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500 transition hover:text-slate-900 dark:bg-slate-900/95 dark:text-slate-400 dark:hover:text-white';

  return (
    <div className="space-y-5">
      {/* Page Header */}
      <div className="flex flex-col gap-1 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-xl font-extrabold tracking-tight text-slate-900 sm:text-2xl dark:text-white">
            {gender === 'M' ? "Men's" : "Women's"} Power Rankings
          </h1>
          <p className="text-xs text-slate-500 sm:text-sm dark:text-slate-400">
            Live model-derived Elo ratings, efficiency splits, strength of schedule, and 7-day movement.
          </p>
        </div>
        <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
          {filteredTeams.length} of {teams.length} teams shown
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <KpiCard
          label="Season"
          value={meta?.season_label || '2026-27'}
          sublabel={`${teams.length || (gender === 'M' ? meta?.counts.men_teams : meta?.counts.women_teams) || '—'} D1 teams`}
          icon={<Trophy className="h-4 w-4" />}
          accent="orange"
        />
        <KpiCard
          label="Games Scored"
          value={gamesScored !== undefined ? gamesScored.toLocaleString() : '—'}
          sublabel={meta?.games_through_date ? `Thru ${meta.games_through_date}` : '2026-27 D1 slate'}
          icon={<Activity className="h-4 w-4" />}
          accent="blue"
        />
        <KpiCard
          label="Brier / MAE"
          value={modelBrier !== undefined && modelBrier !== null ? fmtNumber(modelBrier, 3) : '—'}
          sublabel={
            modelMae !== undefined && modelMae !== null
              ? `${fmtNumber(modelMae, 2)} pt spread MAE${
                  backtest?.model_metrics.straight_up_acc
                    ? ` · ${fmtPercent(backtest.model_metrics.straight_up_acc, 1)} SU`
                    : ''
                }`
              : 'Live out-of-sample'
          }
          icon={<Target className="h-4 w-4" />}
          accent="emerald"
        />
        <KpiCard
          label="Last Updated"
          value={meta?.updated_at ? fmtUpdatedRelative(meta.updated_at) : '—'}
          sublabel={
            meta?.counts
              ? `${gender === 'M' ? meta.counts.men_upcoming : meta.counts.women_upcoming} upcoming games`
              : 'Cloud Firestore'
          }
          icon={<Clock className="h-4 w-4" />}
          accent="default"
        />
      </div>

      {/* Filter Bar */}
      <div className="flex flex-col gap-2.5 rounded-xl border border-slate-200 bg-white p-3 shadow-xs sm:flex-row sm:items-center dark:border-slate-800 dark:bg-[#111827]">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search team, abbreviation, or conference..."
            className="w-full rounded-lg border border-slate-200 bg-slate-50 py-2 pl-9 pr-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800/80 dark:text-white dark:focus:bg-slate-800"
          />
        </div>

        <div className="flex items-center gap-2">
          <select
            aria-label="Filter by conference"
            value={conference}
            onChange={(e) => setConference(e.target.value)}
            className="min-w-[140px] flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 focus:border-blue-500 focus:outline-none sm:flex-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
          >
            <option value="all">All Conferences</option>
            {conferences.map((conf) => (
              <option key={conf} value={conf}>
                {conf}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => setFavoritesOnly((prev) => !prev)}
            className={`inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-lg border px-3 py-2 text-xs font-semibold transition ${
              favoritesOnly
                ? 'border-amber-400 bg-amber-50 text-amber-700 dark:border-amber-500/70 dark:bg-amber-500/15 dark:text-amber-300'
                : 'border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700'
            }`}
            title={canSave ? 'Show only favorited teams' : 'Sign in to favorite teams'}
          >
            <Star className={`h-3.5 w-3.5 ${favoritesOnly ? 'fill-amber-400 text-amber-500' : ''}`} />
            <span>Favorites</span>
          </button>
        </div>
      </div>

      {/* Main Content */}
      {loading ? (
        <LoadingSpinner label={`Loading ${gender === 'M' ? "Men's" : "Women's"} rankings...`} />
      ) : error ? (
        <ErrorBanner message={error} onRetry={() => void loadData()} />
      ) : filteredTeams.length === 0 ? (
        <EmptyState
          icon={<Search className="h-5 w-5" />}
          title="No matching teams"
          description={
            favoritesOnly && !canSave
              ? 'Sign in with Google and star your favorite teams to filter them here.'
              : favoritesOnly
              ? 'Star any team in the table to add it to your favorites.'
              : 'Try adjusting your search term, conference, or favorites filter.'
          }
          action={
            <button
              type="button"
              onClick={() => {
                setQuery('');
                setConference('all');
                setFavoritesOnly(false);
              }}
              className="cursor-pointer rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white dark:bg-blue-600"
            >
              Reset filters
            </button>
          }
        />
      ) : (
        <>
          {/* Desktop Table */}
          <div className="hidden overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs lg:block dark:border-slate-800 dark:bg-[#111827]">
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-sm">
                <thead className="border-b border-slate-200 dark:border-slate-800">
                  <tr>
                    <th className="w-9 bg-slate-50/95 px-2 py-2.5 dark:bg-slate-900/95" aria-label="Favorite" />
                    <th className={`${thClass} w-14 text-center`} onClick={() => handleSort('rank')}>
                      <span className="inline-flex items-center gap-1">Rank {renderSortIcon('rank')}</span>
                    </th>
                    <th className={thClass} onClick={() => handleSort('name')}>
                      <span className="inline-flex items-center gap-1">Team {renderSortIcon('name')}</span>
                    </th>
                    <th className={thClass} onClick={() => handleSort('conference')}>
                      <span className="inline-flex items-center gap-1">Conf {renderSortIcon('conference')}</span>
                    </th>
                    <th className={`${thClass} text-center`} onClick={() => handleSort('win_pct')}>
                      <span className="inline-flex items-center gap-1">Rec {renderSortIcon('win_pct')}</span>
                    </th>
                    <th className={`${thClass} text-center`} onClick={() => handleSort('ap_rank')}>
                      <span className="inline-flex items-center gap-1">AP {renderSortIcon('ap_rank')}</span>
                    </th>
                    <th className={`${thClass} text-right`} onClick={() => handleSort('elo')}>
                      <span className="inline-flex items-center justify-end gap-1">Elo {renderSortIcon('elo')}</span>
                    </th>
                    <th className={`${thClass} text-right`} onClick={() => handleSort('elo_delta_7d')}>
                      <span className="inline-flex items-center justify-end gap-1">
                        7d Δ {renderSortIcon('elo_delta_7d')}
                      </span>
                    </th>
                    <th className={`${thClass} text-right`} onClick={() => handleSort('off_elo')}>
                      <span className="inline-flex items-center justify-end gap-1">
                        Off Elo {renderSortIcon('off_elo')}
                      </span>
                    </th>
                    <th className={`${thClass} text-right`} onClick={() => handleSort('def_elo')}>
                      <span className="inline-flex items-center justify-end gap-1">
                        Def Elo {renderSortIcon('def_elo')}
                      </span>
                    </th>
                    <th className={`${thClass} text-right`} onClick={() => handleSort('sos_elo')}>
                      <span className="inline-flex items-center justify-end gap-1">
                        SOS {renderSortIcon('sos_elo')}
                      </span>
                    </th>
                    <th className={`${thClass} text-right`} onClick={() => handleSort('power_spread')}>
                      <span className="inline-flex items-center justify-end gap-1">
                        Power {renderSortIcon('power_spread')}
                      </span>
                    </th>
                    <th className="bg-slate-50/95 px-3 py-2.5 text-center text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:bg-slate-900/95 dark:text-slate-400">
                      Trend
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {filteredTeams.map((team) => {
                    const fav = isFavorite(gender, team.team_id);
                    const delta7 = team.elo_delta_7d ?? 0;
                    const rankDelta =
                      team.prev_rank_7d !== null && team.prev_rank_7d !== undefined
                        ? team.prev_rank_7d - team.rank
                        : 0;
                    return (
                      <tr
                        key={team.team_id}
                        className="group transition hover:bg-slate-50 dark:hover:bg-slate-800/50"
                      >
                        <td className="px-2 py-2.5 text-center">
                          <button
                            type="button"
                            onClick={() => void toggleFavorite(gender, team.team_id)}
                            aria-label={fav ? `Unfavorite ${team.name}` : `Favorite ${team.name}`}
                            className="cursor-pointer rounded p-1 text-slate-300 transition hover:text-amber-500 dark:text-slate-600"
                          >
                            <Star
                              className={`h-3.5 w-3.5 ${
                                fav ? 'fill-amber-400 text-amber-500' : 'group-hover:text-slate-400'
                              }`}
                            />
                          </button>
                        </td>
                        <td className="tabular-nums px-3 py-2.5 text-center">
                          <span className="font-bold text-slate-900 dark:text-white">{team.rank}</span>
                          {rankDelta !== 0 && (
                            <span
                              className={`ml-1 text-[10px] font-semibold ${
                                rankDelta > 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-500'
                              }`}
                            >
                              {rankDelta > 0 ? `↑${rankDelta}` : `↓${Math.abs(rankDelta)}`}
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-2.5">
                          <Link
                            to={`/team/${gender}/${encodeURIComponent(team.team_id)}`}
                            className="flex items-center gap-2.5"
                          >
                            <TeamBadge
                              name={team.name}
                              abbrev={team.abbrev}
                              logo={team.logo}
                              color={team.color}
                              size="sm"
                            />
                            <div className="min-w-0">
                              <p className="truncate font-semibold text-slate-900 group-hover:text-blue-600 dark:text-white dark:group-hover:text-blue-400">
                                {team.name}
                              </p>
                              <p className="truncate text-[11px] text-slate-500 dark:text-slate-400">
                                {team.abbrev}
                                {team.streak ? ` · ${team.streak}` : ''}
                              </p>
                            </div>
                          </Link>
                        </td>
                        <td className="px-3 py-2.5 text-xs font-medium text-slate-600 dark:text-slate-400">
                          {team.conference}
                        </td>
                        <td className="tabular-nums px-3 py-2.5 text-center text-xs font-semibold text-slate-700 dark:text-slate-300">
                          {team.wins}-{team.losses}
                        </td>
                        <td className="tabular-nums px-3 py-2.5 text-center text-xs">
                          {team.ap_rank ? (
                            <span className="rounded-md bg-orange-50 px-1.5 py-0.5 font-bold text-orange-700 dark:bg-orange-500/15 dark:text-orange-300">
                              #{team.ap_rank}
                            </span>
                          ) : (
                            <span className="text-slate-400">—</span>
                          )}
                        </td>
                        <td className="tabular-nums px-3 py-2.5 text-right font-mono text-[13px] font-bold text-slate-900 dark:text-white">
                          {fmtNumber(team.elo, 1)}
                        </td>
                        <td className="tabular-nums px-3 py-2.5 text-right text-xs font-semibold">
                          <span
                            className={
                              delta7 > 0.5
                                ? 'text-emerald-600 dark:text-emerald-400'
                                : delta7 < -0.5
                                ? 'text-rose-600 dark:text-rose-400'
                                : 'text-slate-500 dark:text-slate-400'
                            }
                          >
                            {fmtSigned(delta7, 1)}
                          </span>
                        </td>
                        <td className="tabular-nums px-3 py-2.5 text-right font-mono text-xs text-slate-700 dark:text-slate-300">
                          {fmtNumber(team.off_elo, 0)}
                        </td>
                        <td className="tabular-nums px-3 py-2.5 text-right font-mono text-xs text-slate-700 dark:text-slate-300">
                          {fmtNumber(team.def_elo, 0)}
                        </td>
                        <td className="tabular-nums px-3 py-2.5 text-right text-xs text-slate-600 dark:text-slate-400">
                          {fmtNumber(team.sos_elo, 0)}
                          {team.sos_rank ? (
                            <span className="ml-1 text-[10px] text-slate-400">#{team.sos_rank}</span>
                          ) : null}
                        </td>
                        <td className="tabular-nums px-3 py-2.5 text-right font-mono text-xs font-semibold text-blue-600 dark:text-blue-400">
                          {fmtSigned(team.power_spread, 1)}
                        </td>
                        <td className="px-3 py-2.5 text-center">
                          <Sparkline values={team.recent_sparkline} />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Mobile Stacked Cards */}
          <div className="space-y-2.5 lg:hidden">
            {/* Compact Mobile Sort Bar */}
            <div className="flex items-center justify-between gap-2 px-0.5 text-xs">
              <span className="font-medium text-slate-500 dark:text-slate-400">Sort by</span>
              <div className="flex items-center gap-1.5">
                <select
                  aria-label="Sort rankings"
                  value={sortKey}
                  onChange={(e) => {
                    const k = e.target.value as SortKey;
                    setSortKey(k);
                    setSortDir(k === 'rank' || k === 'ap_rank' || k === 'name' ? 'asc' : 'desc');
                  }}
                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                >
                  <option value="rank">Rank</option>
                  <option value="elo">Elo</option>
                  <option value="elo_delta_7d">7d Delta</option>
                  <option value="off_elo">Off Elo</option>
                  <option value="def_elo">Def Elo</option>
                  <option value="sos_elo">SOS</option>
                  <option value="power_spread">Power Spread</option>
                  <option value="ap_rank">AP Rank</option>
                </select>
                <button
                  type="button"
                  onClick={() => setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))}
                  className="cursor-pointer rounded-lg border border-slate-200 bg-white p-1.5 text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
                  aria-label="Toggle sort direction"
                >
                  {sortDir === 'asc' ? <ArrowUp className="h-3.5 w-3.5" /> : <ArrowDown className="h-3.5 w-3.5" />}
                </button>
              </div>
            </div>

            {filteredTeams.map((team) => {
              const fav = isFavorite(gender, team.team_id);
              const delta7 = team.elo_delta_7d ?? 0;
              return (
                <div
                  key={team.team_id}
                  className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs dark:border-slate-800 dark:bg-[#111827]"
                >
                  <div className="flex items-start justify-between gap-2">
                    <Link
                      to={`/team/${gender}/${encodeURIComponent(team.team_id)}`}
                      className="flex min-w-0 flex-1 items-center gap-2.5"
                    >
                      <span className="tabular-nums w-6 shrink-0 text-center text-sm font-extrabold text-slate-400">
                        {team.rank}
                      </span>
                      <TeamBadge
                        name={team.name}
                        abbrev={team.abbrev}
                        logo={team.logo}
                        color={team.color}
                        size="md"
                      />
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <p className="truncate text-sm font-bold text-slate-900 dark:text-white">
                            {team.name}
                          </p>
                          {team.ap_rank && (
                            <span className="shrink-0 rounded bg-orange-50 px-1 py-0.5 text-[10px] font-bold text-orange-700 dark:bg-orange-500/15 dark:text-orange-300">
                              #{team.ap_rank}
                            </span>
                          )}
                        </div>
                        <p className="tabular-nums truncate text-xs text-slate-500 dark:text-slate-400">
                          {team.conference} · {team.wins}-{team.losses}
                          {team.streak ? ` · ${team.streak}` : ''}
                        </p>
                      </div>
                    </Link>

                    <div className="flex shrink-0 items-center gap-2">
                      <div className="text-right">
                        <p className="tabular-nums font-mono text-base font-extrabold text-slate-900 dark:text-white">
                          {fmtNumber(team.elo, 1)}
                        </p>
                        <p
                          className={`tabular-nums text-[11px] font-semibold ${
                            delta7 > 0.5
                              ? 'text-emerald-600 dark:text-emerald-400'
                              : delta7 < -0.5
                              ? 'text-rose-600 dark:text-rose-400'
                              : 'text-slate-400'
                          }`}
                        >
                          {fmtSigned(delta7, 1)} (7d)
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => void toggleFavorite(gender, team.team_id)}
                        aria-label={fav ? `Unfavorite ${team.name}` : `Favorite ${team.name}`}
                        className="cursor-pointer rounded-lg p-1.5 text-slate-300 hover:text-amber-500 dark:text-slate-600"
                      >
                        <Star className={`h-4 w-4 ${fav ? 'fill-amber-400 text-amber-500' : ''}`} />
                      </button>
                    </div>
                  </div>

                  <div className="mt-3 flex items-center justify-between border-t border-slate-100 pt-2.5 text-[11px] dark:border-slate-800">
                    <div className="tabular-nums flex items-center gap-3 text-slate-600 dark:text-slate-400">
                      <span>
                        Off <strong className="text-slate-900 dark:text-slate-200">{fmtNumber(team.off_elo, 0)}</strong>
                      </span>
                      <span>
                        Def <strong className="text-slate-900 dark:text-slate-200">{fmtNumber(team.def_elo, 0)}</strong>
                      </span>
                      <span>
                        SOS <strong className="text-slate-900 dark:text-slate-200">#{team.sos_rank ?? '—'}</strong>
                      </span>
                      <span className="font-semibold text-blue-600 dark:text-blue-400">
                        {fmtSigned(team.power_spread, 1)}
                      </span>
                    </div>
                    <Sparkline values={team.recent_sparkline} width={60} height={20} />
                  </div>
                </div>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
