import { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowLeft, Calendar, Scale, Star } from 'lucide-react';
import { api } from '../api';
import { useApp } from '../context/AppContext';
import { useAuth } from '../context/AuthContext';
import type { Gender, TeamDetail } from '../types';
import {
  fmtDateShort,
  fmtNumber,
  fmtPercent,
  fmtSigned,
  fmtTeamSpreadLine,
  fmtTipoff,
} from '../utils/format';
import { ErrorBanner, LoadingSpinner } from '../components/EmptyState';
import { KpiCard } from '../components/KpiCard';
import { TeamBadge } from '../components/TeamBadge';

export function TeamDetailPage() {
  const { gender: genderParam, teamId } = useParams<{ gender: string; teamId: string }>();
  const { theme } = useApp();
  const { isFavorite, toggleFavorite } = useAuth();

  const gender: Gender = genderParam?.toUpperCase() === 'W' ? 'W' : 'M';
  const isDark = theme === 'dark';

  const [team, setTeam] = useState<TeamDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadTeam = async () => {
    if (!teamId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.getTeamDetail(gender, teamId);
      setTeam(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load team details.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadTeam();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gender, teamId]);

  if (loading) {
    return <LoadingSpinner label="Loading team profile..." />;
  }
  if (error || !team) {
    return (
      <div className="space-y-4">
        <Link
          to="/"
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-500 hover:text-slate-900 dark:hover:text-white"
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Back to rankings
        </Link>
        <ErrorBanner message={error || 'Team not found.'} onRetry={() => void loadTeam()} />
      </div>
    );
  }

  const fav = isFavorite(gender, team.team_id);
  const accentColor =
    team.color && /^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/.test(team.color) ? team.color : '#2563eb';

  const chartData = (team.elo_history || []).map((entry) => ({
    ...entry,
    shortDate: fmtDateShort(entry.date),
  }));

  const historyNewestFirst = [...(team.elo_history || [])].reverse();

  return (
    <div className="space-y-5">
      {/* Breadcrumb */}
      <div className="flex items-center justify-between gap-2">
        <Link
          to="/"
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-500 transition hover:text-slate-900 dark:text-slate-400 dark:hover:text-white"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Back to {gender === 'M' ? "Men's" : "Women's"} Rankings
        </Link>
        <Link
          to={`/matchup?g=${gender}&a=${encodeURIComponent(team.team_id)}`}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-xs transition hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
        >
          <Scale className="h-3.5 w-3.5 text-blue-500" />
          Compare in Matchup Lab
        </Link>
      </div>

      {/* Team Hero Card */}
      <div className="relative overflow-hidden rounded-2xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6 dark:border-slate-800 dark:bg-[#111827]">
        <div
          className="absolute inset-x-0 top-0 h-1.5"
          style={{ backgroundColor: accentColor }}
          aria-hidden="true"
        />
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-4">
            <TeamBadge
              name={team.name}
              abbrev={team.abbrev}
              logo={team.logo}
              color={team.color}
              size="xl"
            />
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-xl font-extrabold tracking-tight text-slate-900 sm:text-2xl dark:text-white">
                  {team.display_name || team.name}
                </h1>
                {team.ap_rank && (
                  <span className="rounded-md bg-orange-50 px-2 py-0.5 text-xs font-bold text-orange-700 dark:bg-orange-500/15 dark:text-orange-300">
                    AP #{team.ap_rank}
                  </span>
                )}
              </div>
              <p className="tabular-nums mt-1 text-xs font-medium text-slate-500 sm:text-sm dark:text-slate-400">
                Model Rank <strong className="text-slate-900 dark:text-white">#{team.rank}</strong> ·{' '}
                {team.conference} · Record{' '}
                <strong className="text-slate-900 dark:text-white">
                  {team.wins}-{team.losses}
                </strong>
                {team.streak ? ` · ${team.streak}` : ''}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <div className="text-left sm:text-right">
              <p className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Current Elo</p>
              <p className="tabular-nums font-mono text-3xl font-extrabold text-slate-900 dark:text-white">
                {fmtNumber(team.elo, 1)}
              </p>
              <p
                className={`tabular-nums text-xs font-semibold ${
                  team.elo_delta_7d > 0.5
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : team.elo_delta_7d < -0.5
                    ? 'text-rose-600 dark:text-rose-400'
                    : 'text-slate-400'
                }`}
              >
                {fmtSigned(team.elo_delta_7d, 1)} last 7 days
              </p>
            </div>

            <button
              type="button"
              onClick={() => void toggleFavorite(gender, team.team_id)}
              aria-label={fav ? 'Remove from favorites' : 'Add to favorites'}
              className={`inline-flex h-10 w-10 cursor-pointer items-center justify-center rounded-xl border transition ${
                fav
                  ? 'border-amber-300 bg-amber-50 text-amber-500 dark:border-amber-500/60 dark:bg-amber-500/15'
                  : 'border-slate-200 bg-slate-50 text-slate-400 hover:text-amber-500 dark:border-slate-700 dark:bg-slate-800'
              }`}
            >
              <Star className={`h-5 w-5 ${fav ? 'fill-amber-400' : ''}`} />
            </button>
          </div>
        </div>
      </div>

      {/* KPI Grid */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <KpiCard
          label="Power Spread"
          value={fmtSigned(team.power_spread, 1)}
          sublabel="vs avg D1 neutral"
          accent="blue"
        />
        <KpiCard
          label="Off Elo"
          value={fmtNumber(team.off_elo, 0)}
          sublabel={
            team.off_pts_per_100 !== null && team.off_pts_per_100 !== undefined
              ? `${fmtNumber(team.off_pts_per_100, 1)} pts/100`
              : 'Offensive rating'
          }
        />
        <KpiCard
          label="Def Elo"
          value={fmtNumber(team.def_elo, 0)}
          sublabel={
            team.def_pts_per_100 !== null && team.def_pts_per_100 !== undefined
              ? `${fmtNumber(team.def_pts_per_100, 1)} allowed/100`
              : 'Defensive rating'
          }
        />
        <KpiCard
          label="Tempo"
          value={team.tempo !== null && team.tempo !== undefined ? fmtNumber(team.tempo, 1) : '—'}
          sublabel="Possessions / 40m"
        />
        <KpiCard
          label="SOS Elo"
          value={team.sos_elo !== null && team.sos_elo !== undefined ? fmtNumber(team.sos_elo, 0) : '—'}
          sublabel={team.sos_rank ? `Rank #${team.sos_rank} in D1` : 'Schedule strength'}
          accent="orange"
        />
      </div>

      {/* Elo Trajectory Chart */}
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
        <div className="mb-3">
          <h2 className="text-sm font-bold text-slate-900 dark:text-white">2026-27 Elo Trajectory</h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Post-game Elo rating after every recorded game this season.
          </p>
        </div>

        {chartData.length < 2 ? (
          <p className="py-14 text-center text-xs text-slate-400">
            Not enough games yet to plot an Elo trajectory.
          </p>
        ) : (
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 10, right: 16, left: -10, bottom: 4 }}>
                <defs>
                  <linearGradient id="eloFillGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#2563eb" stopOpacity={0.28} />
                    <stop offset="95%" stopColor="#2563eb" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke={isDark ? '#1e293b' : '#e2e8f0'} strokeDasharray="3 3" />
                <XAxis dataKey="shortDate" tick={{ fill: isDark ? '#94a3b8' : '#64748b', fontSize: 11 }} />
                <YAxis
                  domain={['dataMin - 20', 'dataMax + 20']}
                  tickFormatter={(v) => `${Math.round(Number(v))}`}
                  tick={{ fill: isDark ? '#94a3b8' : '#64748b', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: isDark ? '#0f172a' : '#ffffff',
                    borderColor: isDark ? '#334155' : '#e2e8f0',
                    borderRadius: '10px',
                    fontSize: '12px',
                    color: isDark ? '#f8fafc' : '#0f172a',
                  }}
                  formatter={(val: number) => [val.toFixed(1), 'Elo']}
                  labelFormatter={(_label, items) => {
                    const entry = items?.[0]?.payload as TeamDetail['elo_history'][number] | undefined;
                    if (!entry) return '';
                    return `${entry.date} vs ${entry.opp_name} (${entry.won ? 'W' : 'L'} ${entry.team_score}-${entry.opp_score})`;
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="elo"
                  stroke="#2563eb"
                  strokeWidth={2.5}
                  fillOpacity={1}
                  fill="url(#eloFillGrad)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Upcoming Schedule */}
      {team.upcoming_games && team.upcoming_games.length > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
          <div className="mb-3 flex items-center gap-2">
            <Calendar className="h-4 w-4 text-orange-500" />
            <h2 className="text-sm font-bold text-slate-900 dark:text-white">Upcoming Schedule</h2>
          </div>

          <div className="divide-y divide-slate-100 dark:divide-slate-800">
            {team.upcoming_games.map((g) => (
              <div
                key={g.game_id}
                className="flex flex-wrap items-center justify-between gap-2 py-2.5 text-xs"
              >
                <Link
                  to={`/team/${gender}/${encodeURIComponent(g.opp_id)}`}
                  className="flex min-w-0 items-center gap-2.5 hover:text-blue-600 dark:hover:text-blue-400"
                >
                  <TeamBadge name={g.opp_name} logo={g.opp_logo} size="sm" />
                  <div className="min-w-0">
                    <p className="truncate font-semibold text-slate-900 dark:text-white">
                      {g.loc === 'H' ? 'vs' : g.loc === 'A' ? '@' : 'vs (N)'}{' '}
                      {g.opp_rank ? `#${g.opp_rank} ` : ''}
                      {g.opp_name}
                    </p>
                    <p className="tabular-nums text-[11px] text-slate-500 dark:text-slate-400">
                      {fmtTipoff(g.tipoff_utc, g.date)}
                    </p>
                  </div>
                </Link>

                <div className="tabular-nums flex items-center gap-3 text-right">
                  <div>
                    <p className="font-mono font-bold text-blue-600 dark:text-blue-400">
                      {fmtTeamSpreadLine(g.pred_spread)}
                    </p>
                    <p className="text-[10px] text-slate-400">Model</p>
                  </div>
                  <div>
                    <p className="font-mono font-semibold text-slate-700 dark:text-slate-200">
                      {fmtPercent(g.win_prob, 0)}
                    </p>
                    <p className="text-[10px] text-slate-400">Win%</p>
                  </div>
                  {g.market_spread !== null && g.market_spread !== undefined && (
                    <div>
                      <p className="font-mono font-semibold text-slate-700 dark:text-slate-200">
                        {fmtTeamSpreadLine(g.market_spread)}
                      </p>
                      <p className="text-[10px] text-slate-400">Market</p>
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Complete 2027 Game Log */}
      <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-[#111827]">
        <div className="border-b border-slate-200 px-4 py-3.5 sm:px-5 dark:border-slate-800">
          <h2 className="text-sm font-bold text-slate-900 dark:text-white">2026-27 Game Log</h2>
        </div>

        {historyNewestFirst.length === 0 ? (
          <p className="px-5 py-10 text-center text-xs text-slate-400">No completed games logged yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:border-slate-800 dark:bg-slate-900/70 dark:text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">Date</th>
                  <th className="px-3 py-2.5">Opponent</th>
                  <th className="px-2 py-2.5 text-center">Site</th>
                  <th className="px-3 py-2.5 text-center">Result</th>
                  <th className="px-3 py-2.5 text-right">Pre-Game</th>
                  <th className="px-3 py-2.5 text-right">Win%</th>
                  <th className="px-3 py-2.5 text-right">Elo Δ</th>
                  <th className="px-4 py-2.5 text-right">Post Elo</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {historyNewestFirst.map((entry, idx) => (
                  <tr key={`${entry.date}-${entry.opp_id}-${idx}`} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="tabular-nums whitespace-nowrap px-4 py-2.5 text-slate-500 dark:text-slate-400">
                      {fmtDateShort(entry.date)}
                    </td>
                    <td className="px-3 py-2.5">
                      <Link
                        to={`/team/${gender}/${encodeURIComponent(entry.opp_id)}`}
                        className="font-semibold text-slate-900 hover:text-blue-600 dark:text-white dark:hover:text-blue-400"
                      >
                        {entry.opp_rank ? `#${entry.opp_rank} ` : ''}
                        {entry.opp_name}
                      </Link>
                    </td>
                    <td className="px-2 py-2.5 text-center font-semibold text-slate-500 dark:text-slate-400">
                      {entry.loc}
                    </td>
                    <td className="tabular-nums whitespace-nowrap px-3 py-2.5 text-center">
                      <span
                        className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono font-bold ${
                          entry.won
                            ? 'bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300'
                            : 'bg-rose-50 text-rose-700 dark:bg-rose-500/15 dark:text-rose-300'
                        }`}
                      >
                        {entry.won ? 'W' : 'L'} {entry.team_score}-{entry.opp_score}
                      </span>
                    </td>
                    <td className="tabular-nums px-3 py-2.5 text-right font-mono text-slate-600 dark:text-slate-300">
                      {fmtTeamSpreadLine(entry.pred_spread)}
                    </td>
                    <td className="tabular-nums px-3 py-2.5 text-right font-mono text-slate-600 dark:text-slate-300">
                      {entry.win_prob !== null && entry.win_prob !== undefined ? fmtPercent(entry.win_prob, 0) : '—'}
                    </td>
                    <td
                      className={`tabular-nums px-3 py-2.5 text-right font-mono font-bold ${
                        entry.elo_change >= 0
                          ? 'text-emerald-600 dark:text-emerald-400'
                          : 'text-rose-600 dark:text-rose-400'
                      }`}
                    >
                      {fmtSigned(entry.elo_change, 1)}
                    </td>
                    <td className="tabular-nums px-4 py-2.5 text-right font-mono font-semibold text-slate-900 dark:text-white">
                      {fmtNumber(entry.elo, 1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
