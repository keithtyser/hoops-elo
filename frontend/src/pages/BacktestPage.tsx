import { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Award, Zap } from 'lucide-react';
import { api } from '../api';
import { useApp } from '../context/AppContext';
import type { BacktestData, NotableGame } from '../types';
import { fmtDateShort, fmtFavoriteSpread, fmtNumber, fmtPercent } from '../utils/format';
import { EmptyState, ErrorBanner, LoadingSpinner } from '../components/EmptyState';

export function BacktestPage() {
  const { gender, theme } = useApp();
  const [data, setData] = useState<BacktestData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [curveMetric, setCurveMetric] = useState<'mae' | 'brier'>('mae');

  const isDark = theme === 'dark';
  const gridColor = isDark ? '#1e293b' : '#e2e8f0';
  const axisColor = isDark ? '#94a3b8' : '#64748b';
  const tooltipStyle = {
    backgroundColor: isDark ? '#0f172a' : '#ffffff',
    borderColor: isDark ? '#334155' : '#e2e8f0',
    borderRadius: '10px',
    fontSize: '12px',
    color: isDark ? '#f8fafc' : '#0f172a',
  };

  const loadBacktest = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getBacktest(gender);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load backtest.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadBacktest();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gender]);

  if (loading) {
    return <LoadingSpinner label="Loading 2026-27 backtest analytics..." />;
  }
  if (error) {
    return <ErrorBanner message={error} onRetry={() => void loadBacktest()} />;
  }
  if (!data) {
    return (
      <EmptyState
        title="No backtest data yet"
        description="Backtest snapshots appear once completed 2026-27 games are published."
      />
    );
  }

  const m = data.model_metrics;
  const legacy = data.legacy_elo_metrics;
  const mkt = data.market_metrics;

  const calibrationChartData = (data.calibration_bins || []).map((b) => ({
    ...b,
    perfect: b.pred_mean,
    predPct: Number((b.pred_mean * 100).toFixed(1)),
    actualPct: Number((b.actual_rate * 100).toFixed(1)),
  }));

  const rollingData = (data.rolling_performance || []).map((p) => ({
    ...p,
    shortDate: fmtDateShort(p.date),
  }));

  const edgeBuckets = (data.edge_buckets_ats || []).map((b) => ({
    ...b,
    pctNum: b.pct !== null && b.pct !== undefined ? Number((b.pct * 100).toFixed(1)) : 0,
    record: `${b.wins}-${b.losses}${b.pushes ? `-${b.pushes}` : ''}`,
  }));

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-col gap-1 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-xl font-extrabold tracking-tight text-slate-900 sm:text-2xl dark:text-white">
            {gender === 'M' ? "Men's" : "Women's"} 2027 Live Backtest
          </h1>
          <p className="tabular-nums text-xs text-slate-500 sm:text-sm dark:text-slate-400">
            Out-of-sample evaluation across {data.n_d1_games.toLocaleString()} D1 games
            {data.n_market_matched > 0 ? ` (${data.n_market_matched.toLocaleString()} market-matched)` : ''} through{' '}
            {data.through_date}.
          </p>
        </div>
      </div>

      {/* Head-to-Head Model Comparison Cards */}
      <div className="grid grid-cols-1 gap-3.5 md:grid-cols-3">
        <MetricSummaryCard
          title="Our Model"
          badge="Primary"
          badgeColor="bg-blue-600 text-white"
          accentBorder="border-blue-300 dark:border-blue-500/50"
          mae={m.spread_mae}
          rmse={m.spread_rmse}
          brier={m.brier}
          logLoss={m.log_loss}
          suAcc={m.straight_up_acc}
          atsText={
            m.ats_pct !== null && m.ats_pct !== undefined
              ? `${m.ats_wins ?? 0}-${m.ats_losses ?? 0}${m.ats_pushes ? `-${m.ats_pushes}` : ''} (${fmtPercent(
                  m.ats_pct,
                  1
                )})`
              : undefined
          }
        />

        <MetricSummaryCard
          title="Legacy Hoops-Elo"
          badge="Baseline"
          badgeColor="bg-slate-200 text-slate-700 dark:bg-slate-700 dark:text-slate-200"
          accentBorder="border-slate-200 dark:border-slate-800"
          mae={legacy.spread_mae}
          rmse={legacy.spread_rmse}
          brier={legacy.brier}
          logLoss={legacy.log_loss}
          suAcc={legacy.straight_up_acc}
        />

        <MetricSummaryCard
          title="Consensus Market"
          badge={mkt.n_games > 0 ? `${mkt.n_games} games` : 'No lines'}
          badgeColor="bg-orange-100 text-orange-700 dark:bg-orange-500/20 dark:text-orange-300"
          accentBorder="border-slate-200 dark:border-slate-800"
          mae={mkt.spread_mae}
          rmse={mkt.spread_rmse}
          brier={mkt.brier}
          suAcc={mkt.straight_up_acc}
        />
      </div>

      {/* Charts Row 1 */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Calibration Reliability Plot */}
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
          <div className="mb-3">
            <h2 className="text-sm font-bold text-slate-900 dark:text-white">Calibration Reliability</h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Predicted win probability vs actual win rate. Closer to the dashed diagonal means sharper calibration.
            </p>
          </div>
          {calibrationChartData.length === 0 ? (
            <p className="py-16 text-center text-xs text-slate-400">No calibration bins published yet.</p>
          ) : (
            <div className="h-[260px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={calibrationChartData} margin={{ top: 10, right: 16, left: -12, bottom: 4 }}>
                  <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
                  <XAxis
                    dataKey="predPct"
                    type="number"
                    domain={[0, 100]}
                    tickFormatter={(v) => `${v}%`}
                    tick={{ fill: axisColor, fontSize: 11 }}
                  />
                  <YAxis
                    domain={[0, 100]}
                    tickFormatter={(v) => `${v}%`}
                    tick={{ fill: axisColor, fontSize: 11 }}
                  />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(val: number, name: string) => [`${val.toFixed(1)}%`, name]}
                    labelFormatter={(label) => `Predicted ${label}%`}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Line
                    type="linear"
                    dataKey="predPct"
                    name="Perfect calibration"
                    stroke={isDark ? '#475569' : '#94a3b8'}
                    strokeDasharray="4 4"
                    dot={false}
                    strokeWidth={1.5}
                  />
                  <Line
                    type="monotone"
                    dataKey="actualPct"
                    name="Actual win rate"
                    stroke="#2563eb"
                    strokeWidth={2.5}
                    dot={false}
                  />
                  <Scatter dataKey="actualPct" name="Bins" fill="#ea580c" />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* Cumulative Season Performance */}
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
          <div className="mb-3 flex items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold text-slate-900 dark:text-white">
                Cumulative {curveMetric === 'mae' ? 'Spread MAE' : 'Brier Score'}
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Our Model vs Legacy Hoops-Elo across the 2026-27 season (lower is better).
              </p>
            </div>
            <div className="inline-flex shrink-0 rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px] dark:border-slate-700 dark:bg-slate-800">
              <button
                type="button"
                onClick={() => setCurveMetric('mae')}
                className={`cursor-pointer rounded-md px-2 py-1 font-bold ${
                  curveMetric === 'mae'
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
                    : 'text-slate-500'
                }`}
              >
                MAE
              </button>
              <button
                type="button"
                onClick={() => setCurveMetric('brier')}
                className={`cursor-pointer rounded-md px-2 py-1 font-bold ${
                  curveMetric === 'brier'
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
                    : 'text-slate-500'
                }`}
              >
                Brier
              </button>
            </div>
          </div>
          {rollingData.length === 0 ? (
            <p className="py-16 text-center text-xs text-slate-400">No rolling performance curve published yet.</p>
          ) : (
            <div className="h-[260px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={rollingData} margin={{ top: 10, right: 16, left: -12, bottom: 4 }}>
                  <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
                  <XAxis dataKey="shortDate" tick={{ fill: axisColor, fontSize: 11 }} />
                  <YAxis
                    domain={['auto', 'auto']}
                    tickFormatter={(v) => (curveMetric === 'mae' ? `${Number(v).toFixed(1)}` : Number(v).toFixed(3))}
                    tick={{ fill: axisColor, fontSize: 11 }}
                  />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(val: number, name: string) => [
                      curveMetric === 'mae' ? `${val.toFixed(2)} pts` : val.toFixed(4),
                      name,
                    ]}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Line
                    type="monotone"
                    dataKey={curveMetric === 'mae' ? 'model_mae' : 'model_brier'}
                    name="Our Model"
                    stroke="#2563eb"
                    strokeWidth={2.5}
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey={curveMetric === 'mae' ? 'legacy_mae' : 'legacy_brier'}
                    name="Legacy Hoops-Elo"
                    stroke="#f97316"
                    strokeWidth={2}
                    strokeDasharray="5 3"
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Edge Bucket ATS Bar Chart */}
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
        <div className="mb-3">
          <h2 className="text-sm font-bold text-slate-900 dark:text-white">ATS Win Rate by Model Edge Bucket</h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Performance against consensus spread grouped by how far the model diverges from the market line.
          </p>
        </div>

        {edgeBuckets.length === 0 ? (
          <p className="py-10 text-center text-xs text-slate-400">
            No market-matched ATS buckets available for this division yet.
          </p>
        ) : (
          <div className="grid grid-cols-1 items-center gap-4 lg:grid-cols-12">
            <div className="h-[240px] w-full lg:col-span-8">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={edgeBuckets} margin={{ top: 10, right: 16, left: -12, bottom: 4 }}>
                  <CartesianGrid stroke={gridColor} strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="bucket" tick={{ fill: axisColor, fontSize: 12 }} />
                  <YAxis
                    domain={[0, 100]}
                    tickFormatter={(v) => `${v}%`}
                    tick={{ fill: axisColor, fontSize: 11 }}
                  />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(val: number, _name, item) => [
                      `${val.toFixed(1)}% (${(item?.payload as { record?: string })?.record ?? ''})`,
                      'ATS Hit Rate',
                    ]}
                  />
                  <ReferenceLine
                    y={52.4}
                    stroke="#f97316"
                    strokeDasharray="4 4"
                    label={{
                      value: '52.4% (-110 BE)',
                      fill: '#ea580c',
                      fontSize: 10,
                      position: 'insideTopRight',
                    }}
                  />
                  <Bar dataKey="pctNum" radius={[6, 6, 0, 0]} maxBarSize={68}>
                    {edgeBuckets.map((entry, idx) => (
                      <Cell
                        key={`cell-${idx}`}
                        fill={entry.pctNum >= 52.4 ? '#2563eb' : entry.pctNum >= 50 ? '#64748b' : '#f43f5e'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="space-y-2 lg:col-span-4">
              {edgeBuckets.map((b) => (
                <div
                  key={b.bucket}
                  className="tabular-nums flex items-center justify-between rounded-xl border border-slate-100 bg-slate-50 px-3.5 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-800/60"
                >
                  <div>
                    <p className="font-bold text-slate-900 dark:text-white">{b.bucket}</p>
                    <p className="text-[11px] text-slate-500 dark:text-slate-400">Record: {b.record}</p>
                  </div>
                  <span
                    className={`font-mono text-base font-extrabold ${
                      b.pctNum >= 52.4
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : b.pctNum >= 50
                        ? 'text-slate-700 dark:text-slate-200'
                        : 'text-rose-600 dark:text-rose-400'
                    }`}
                  >
                    {b.pct !== null ? fmtPercent(b.pct, 1) : '—'}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Notable Games */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <NotableGamesList
          title="Best Model Calls"
          icon={<Award className="h-4 w-4 text-emerald-500" />}
          games={data.best_calls || []}
          emptyText="No notable model calls recorded yet."
        />
        <NotableGamesList
          title="Biggest 2027 Upsets"
          icon={<Zap className="h-4 w-4 text-orange-500" />}
          games={data.biggest_upsets || []}
          emptyText="No upsets recorded yet."
        />
      </div>
    </div>
  );
}

function MetricSummaryCard({
  title,
  badge,
  badgeColor,
  accentBorder,
  mae,
  rmse,
  brier,
  logLoss,
  suAcc,
  atsText,
}: {
  title: string;
  badge: string;
  badgeColor: string;
  accentBorder: string;
  mae: number | null | undefined;
  rmse: number | null | undefined;
  brier: number | null | undefined;
  logLoss?: number | null | undefined;
  suAcc: number | null | undefined;
  atsText?: string;
}) {
  return (
    <div className={`rounded-2xl border bg-white p-4 shadow-xs sm:p-5 dark:bg-[#111827] ${accentBorder}`}>
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-sm font-extrabold text-slate-900 dark:text-white">{title}</h2>
        <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${badgeColor}`}>
          {badge}
        </span>
      </div>

      <div className="tabular-nums mt-4 grid grid-cols-2 gap-x-4 gap-y-3">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Spread MAE</p>
          <p className="font-mono text-xl font-extrabold text-slate-900 dark:text-white">
            {mae !== null && mae !== undefined ? fmtNumber(mae, 2) : '—'}
          </p>
        </div>
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Spread RMSE</p>
          <p className="font-mono text-xl font-extrabold text-slate-900 dark:text-white">
            {rmse !== null && rmse !== undefined ? fmtNumber(rmse, 2) : '—'}
          </p>
        </div>
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Brier Score</p>
          <p className="font-mono text-lg font-bold text-blue-600 dark:text-blue-400">
            {brier !== null && brier !== undefined ? fmtNumber(brier, 4) : '—'}
          </p>
        </div>
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Straight-Up %</p>
          <p className="font-mono text-lg font-bold text-emerald-600 dark:text-emerald-400">
            {suAcc !== null && suAcc !== undefined ? fmtPercent(suAcc, 1) : '—'}
          </p>
        </div>
      </div>

      {(logLoss !== undefined || atsText) && (
        <div className="tabular-nums mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-xs dark:border-slate-800">
          {logLoss !== undefined && logLoss !== null && (
            <span className="text-slate-500 dark:text-slate-400">
              Log Loss <strong className="font-mono text-slate-800 dark:text-slate-200">{fmtNumber(logLoss, 3)}</strong>
            </span>
          )}
          {atsText && (
            <span className="font-bold text-orange-600 dark:text-orange-400">ATS {atsText}</span>
          )}
        </div>
      )}
    </div>
  );
}

function NotableGamesList({
  title,
  icon,
  games,
  emptyText,
}: {
  title: string;
  icon: React.ReactNode;
  games: NotableGame[];
  emptyText: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
      <div className="mb-3 flex items-center gap-2">
        {icon}
        <h2 className="text-sm font-bold text-slate-900 dark:text-white">{title}</h2>
      </div>

      {games.length === 0 ? (
        <p className="py-6 text-center text-xs text-slate-400">{emptyText}</p>
      ) : (
        <div className="divide-y divide-slate-100 dark:divide-slate-800">
          {games.slice(0, 6).map((g, idx) => {
            const homeLabel = g.home_abbrev || g.home_name || 'Home';
            const awayLabel = g.away_abbrev || g.away_name || 'Away';
            const matchupTitle = `${g.away_name || awayLabel} @ ${g.home_name || homeLabel}`;
            const scoreStr =
              g.away_score !== null && g.away_score !== undefined && g.home_score !== null && g.home_score !== undefined
                ? `${g.away_score}–${g.home_score}`
                : null;
            return (
              <div key={g.game_id || idx} className="flex items-center justify-between gap-3 py-2.5 text-xs">
                <div className="min-w-0">
                  <p className="truncate font-semibold text-slate-900 dark:text-white">{matchupTitle}</p>
                  <p className="tabular-nums text-[11px] text-slate-500 dark:text-slate-400">
                    {fmtDateShort(g.date)}
                    {g.pred_home_spread !== null && g.pred_home_spread !== undefined
                      ? ` · Model ${fmtFavoriteSpread(g.pred_home_spread, homeLabel, awayLabel)}`
                      : ''}
                    {g.market_home_spread !== null && g.market_home_spread !== undefined
                      ? ` · Mkt ${fmtFavoriteSpread(g.market_home_spread, homeLabel, awayLabel)}`
                      : ''}
                  </p>
                </div>
                <div className="tabular-nums shrink-0 text-right">
                  {scoreStr && <p className="font-mono font-bold text-slate-900 dark:text-white">{scoreStr}</p>}
                  {g.spread_edge !== null && g.spread_edge !== undefined && (
                    <p className="text-[10px] font-bold text-orange-600 dark:text-orange-400">
                      Edge {Math.abs(g.spread_edge).toFixed(1)} pts
                    </p>
                  )}
                  {g.pred_home_win_prob !== null &&
                    g.pred_home_win_prob !== undefined &&
                    g.spread_edge === undefined && (
                      <p className="text-[10px] font-medium text-slate-500">
                        Home {fmtPercent(g.pred_home_win_prob, 0)}
                      </p>
                    )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
