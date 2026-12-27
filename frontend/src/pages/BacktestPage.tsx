import { useEffect, useMemo, useState } from 'react';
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
import { Award, Layers, ShieldCheck, TrendingUp, Zap } from 'lucide-react';
import { api } from '../api';
import { useApp } from '../context/AppContext';
import type {
  BacktestData,
  BacktestPortfolioData,
  BacktestSizingKey,
  NotableGame,
} from '../types';
import { fmtDateShort, fmtFavoriteSpread, fmtNumber, fmtPercent, fmtSigned } from '../utils/format';
import { EmptyState, ErrorBanner, LoadingSpinner } from '../components/EmptyState';

type EvalPeriod = 'blind_2027' | 'cv_2025_2026';
type PortfolioSeasonKey = '2027' | '2026' | '2025';

const SIZING_META: Record<BacktestSizingKey, { label: string; color: string; dotClass: string }> = {
  flat: { label: 'Flat ($10/bet)', color: '#64748b', dotClass: 'bg-slate-500' },
  k25: { label: '0.25x Kelly', color: '#0ea5e9', dotClass: 'bg-sky-500' },
  k50: { label: '0.50x Kelly', color: '#10b981', dotClass: 'bg-emerald-500' },
  k100: { label: '1.00x Kelly', color: '#f97316', dotClass: 'bg-orange-500' },
};

const SIZING_ORDER: BacktestSizingKey[] = ['flat', 'k25', 'k50', 'k100'];

function fmtCompactUsd(val: number): string {
  if (!Number.isFinite(val)) return '—';
  const abs = Math.abs(val);
  const sign = val < 0 ? '-' : '';
  if (abs >= 1e9) return `${sign}$${(abs / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(2)}M`;
  if (abs >= 1e4) return `${sign}$${(abs / 1e3).toFixed(1)}k`;
  if (abs >= 1e3) return `${sign}$${abs.toLocaleString('en-US', { maximumFractionDigits: 0 })}`;
  return `${sign}$${abs.toFixed(0)}`;
}

function fmtCompactPct(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  const sign = val > 0 ? '+' : val < 0 ? '-' : '';
  const abs = Math.abs(val);
  if (abs >= 1e6) return `${sign}${(abs / 1e6).toFixed(1)}M%`;
  if (abs >= 1e4) return `${sign}${(abs / 1e3).toFixed(1)}k%`;
  return `${sign}${abs.toFixed(1)}%`;
}

function fmtSignedPct(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return `${fmtSigned(val, digits)}%`;
}

export function BacktestPage() {
  const { gender, theme } = useApp();
  const [data, setData] = useState<BacktestData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [period, setPeriod] = useState<EvalPeriod>('blind_2027');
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

  const hasCv = Boolean(data?.cv_summary);
  const activePeriod: EvalPeriod = period === 'cv_2025_2026' && hasCv ? 'cv_2025_2026' : 'blind_2027';

  if (loading) {
    return <LoadingSpinner label="Loading out-of-sample backtest analytics..." />;
  }
  if (error) {
    return <ErrorBanner message={error} onRetry={() => void loadBacktest()} />;
  }
  if (!data) {
    return (
      <EmptyState
        title="No backtest data yet"
        description="Backtest snapshots appear once completed out-of-sample games are published."
      />
    );
  }

  const cv = data.cv_summary;
  const isCv = activePeriod === 'cv_2025_2026' && Boolean(cv);

  const m = isCv ? cv!.model_metrics : data.model_metrics;
  const mkt = isCv ? cv!.market_metrics : data.market_metrics;
  const legacy = data.legacy_elo_metrics;
  const activeMatched = isCv ? cv!.n_market_matched : data.n_market_matched;
  const activeTotal = isCv ? cv!.n_d1_games : data.n_d1_games;
  const activeDateText = isCv ? cv!.date_range : `through ${data.through_date}`;
  const modelTitle = data.model_version || (data.model_label ? 'Betting Model' : 'Our Model');
  const marketTitle = data.market_label || 'Consensus Market';

  const activeCalBins = (isCv ? cv!.calibration_bins : data.calibration_bins) || [];
  const calibrationChartData = activeCalBins.map((b) => ({
    ...b,
    perfect: b.pred_mean,
    predPct: Number((b.pred_mean * 100).toFixed(1)),
    actualPct: Number((b.actual_rate * 100).toFixed(1)),
  }));

  const rawRolling = (isCv ? cv!.rolling_performance : data.rolling_performance) || [];
  const rollingData = rawRolling.map((p) => ({
    ...p,
    shortDate: fmtDateShort(p.date),
  }));
  const hasMarketRolling = rollingData.some((p) => p.market_mae !== null && p.market_mae !== undefined);
  const hasLegacyRolling = rollingData.some((p) => p.legacy_mae !== null && p.legacy_mae !== undefined);

  const rawEdgeBuckets = (isCv ? cv!.edge_buckets_ats : data.edge_buckets_ats) || [];
  const edgeBuckets = rawEdgeBuckets.map((b) => ({
    ...b,
    pctNum: b.pct !== null && b.pct !== undefined ? Number((b.pct * 100).toFixed(1)) : 0,
    record: `${b.wins}-${b.losses}${b.pushes ? `-${b.pushes}` : ''}`,
  }));

  const maeDelta =
    m.spread_mae !== null && mkt.spread_mae !== null ? m.spread_mae - mkt.spread_mae : null;
  const rmseDelta =
    m.spread_rmse !== null && mkt.spread_rmse !== null ? m.spread_rmse - mkt.spread_rmse : null;
  const brierDelta = m.brier !== null && mkt.brier !== null ? m.brier - mkt.brier : null;
  const highEdgeBucket = edgeBuckets.length > 0 ? edgeBuckets[edgeBuckets.length - 1] : null;

  return (
    <div className="space-y-5">
      {/* Header + Evaluation Period Switcher */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <div className="mb-1 flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-emerald-700 ring-1 ring-emerald-200/80 dark:bg-emerald-500/15 dark:text-emerald-300 dark:ring-emerald-500/30">
              <ShieldCheck className="h-3 w-3" />
              {data.model_version || 'Out-of-Sample Evaluation'}
            </span>
          </div>
          <h1 className="text-xl font-extrabold tracking-tight text-slate-900 sm:text-2xl dark:text-white">
            {gender === 'M' ? "Men's" : "Women's"} {isCv ? '2025-2026 Expanding CV' : '2027 Blind Season'} Backtest
          </h1>
          <p className="tabular-nums text-xs text-slate-500 sm:text-sm dark:text-slate-400">
            {activeMatched.toLocaleString()} clean opening-line matched games ({activeTotal.toLocaleString()} total D1)
            {' '}({activeDateText}).
          </p>
        </div>

        {hasCv && (
          <div
            role="tablist"
            aria-label="Evaluation period"
            className="inline-flex shrink-0 self-start rounded-xl border border-slate-200 bg-white p-1 shadow-xs lg:self-auto dark:border-slate-800 dark:bg-[#111827]"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activePeriod === 'blind_2027'}
              onClick={() => setPeriod('blind_2027')}
              className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-bold transition ${
                activePeriod === 'blind_2027'
                  ? 'bg-slate-900 text-white shadow-xs dark:bg-white dark:text-slate-950'
                  : 'text-slate-600 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800'
              }`}
            >
              2027 Blind Season
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activePeriod === 'cv_2025_2026'}
              onClick={() => setPeriod('cv_2025_2026')}
              className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-bold transition ${
                activePeriod === 'cv_2025_2026'
                  ? 'bg-slate-900 text-white shadow-xs dark:bg-white dark:text-slate-950'
                  : 'text-slate-600 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800'
              }`}
            >
              2025-2026 Expanding CV
            </button>
          </div>
        )}
      </div>

      {/* Head-to-Head Model Comparison Cards */}
      <div className="grid grid-cols-1 gap-3.5 md:grid-cols-3">
        <MetricSummaryCard
          title={modelTitle}
          badge={isCv ? 'CV Out-of-Sample' : 'Primary'}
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
          roiPct={m.exact_roi_pct}
          clvPts={m.avg_clv_pts}
        />

        <MetricSummaryCard
          title={marketTitle}
          badge={mkt.n_games > 0 ? `${mkt.n_games.toLocaleString()} games` : 'No lines'}
          badgeColor="bg-orange-100 text-orange-700 dark:bg-orange-500/20 dark:text-orange-300"
          accentBorder="border-slate-200 dark:border-slate-800"
          mae={mkt.spread_mae}
          rmse={mkt.spread_rmse}
          brier={mkt.brier}
          logLoss={mkt.log_loss}
          suAcc={mkt.straight_up_acc}
          footerNote={
            maeDelta !== null && rmseDelta !== null
              ? `Model edge: ${fmtSigned(maeDelta, 3)} MAE, ${fmtSigned(rmseDelta, 3)} RMSE`
              : undefined
          }
          footerPositive={maeDelta !== null && maeDelta < 0}
        />

        {isCv ? (
          <EdgeDeltaCard
            maeDelta={maeDelta}
            rmseDelta={rmseDelta}
            brierDelta={brierDelta}
            clvPts={m.avg_clv_pts}
            highEdgeBucket={highEdgeBucket}
          />
        ) : (
          <MetricSummaryCard
            title="Legacy Hoops-Elo"
            badge={`Baseline · ${(legacy.n_games ?? data.n_d1_games).toLocaleString()} D1`}
            badgeColor="bg-slate-200 text-slate-700 dark:bg-slate-700 dark:text-slate-200"
            accentBorder="border-slate-200 dark:border-slate-800"
            mae={legacy.spread_mae}
            rmse={legacy.spread_rmse}
            brier={legacy.brier}
            logLoss={legacy.log_loss}
            suAcc={legacy.straight_up_acc}
            atsText={
              legacy.ats_pct !== null && legacy.ats_pct !== undefined
                ? `${legacy.ats_wins ?? 0}-${legacy.ats_losses ?? 0}${legacy.ats_pushes ? `-${legacy.ats_pushes}` : ''} (${fmtPercent(
                    legacy.ats_pct,
                    1
                  )})`
                : undefined
            }
          />
        )}
      </div>

      {/* All-Market Betting Backtest Scorecard */}
      {data.market_scorecard && data.market_scorecard.length > 0 && (
        <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
          <div className="mb-3 flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
                <Layers className="h-4 w-4 text-blue-600 dark:text-blue-400" />
                {gender === 'M' ? "Men's" : "Women's"} All-Market Backtest Scorecard
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Exact quoted-odds results across spreads, totals, and moneylines for{' '}
                {isCv ? '2025-2026 Expanding CV' : 'the 2027 Blind Season'}. Per-market Kelly ROI uses 0.50x single-bet sizing.
              </p>
            </div>
            <span className="inline-flex w-fit items-center rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-bold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
              {isCv ? '2025-2026 CV' : '2027 Blind'}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[10px] font-bold uppercase tracking-wider text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <th className="py-2.5 pr-3">Market</th>
                  <th className="px-3 py-2.5 text-right">Bets</th>
                  <th className="px-3 py-2.5 text-right">Win %</th>
                  <th className="px-3 py-2.5 text-right">Flat ROI</th>
                  <th className="px-3 py-2.5 text-right">Kelly ROI (0.5x)</th>
                  <th className="px-3 py-2.5 text-right">Avg CLV</th>
                  <th className="py-2.5 pl-3 text-right">P(Profit 1 Szn)</th>
                </tr>
              </thead>
              <tbody className="tabular-nums divide-y divide-slate-100 dark:divide-slate-800/80">
                {data.market_scorecard.map((row) => {
                  const s = isCv ? row.cv_2025_2026 : row.blind_2027;
                  return (
                    <tr key={row.market_key} className="transition hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                      <td className="py-2.5 pr-3">
                        <div className="flex items-center gap-2">
                          <span className="font-bold text-slate-900 dark:text-white">{row.label}</span>
                          <span
                            className={`rounded-full px-1.5 py-0.5 text-[9px] font-bold uppercase ${
                              row.enabled
                                ? 'bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300'
                                : 'bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-400'
                            }`}
                          >
                            {row.enabled ? 'Active' : 'Off'}
                          </span>
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono font-semibold text-slate-700 dark:text-slate-200">
                        {s.n_bets.toLocaleString()}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono font-semibold text-slate-900 dark:text-white">
                        {s.win_pct !== null ? `${s.win_pct.toFixed(1)}%` : '—'}
                      </td>
                      <td
                        className={`px-3 py-2.5 text-right font-mono font-bold ${
                          s.flat_roi_pct !== null && s.flat_roi_pct > 0
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : s.flat_roi_pct !== null && s.flat_roi_pct < 0
                            ? 'text-rose-600 dark:text-rose-400'
                            : 'text-slate-500'
                        }`}
                      >
                        {fmtSignedPct(s.flat_roi_pct)}
                      </td>
                      <td
                        className={`px-3 py-2.5 text-right font-mono font-bold ${
                          s.kelly_roi_pct !== null && s.kelly_roi_pct > 0
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : s.kelly_roi_pct !== null && s.kelly_roi_pct < 0
                            ? 'text-rose-600 dark:text-rose-400'
                            : 'text-slate-500'
                        }`}
                      >
                        {fmtSignedPct(s.kelly_roi_pct)}
                      </td>
                      <td
                        className={`px-3 py-2.5 text-right font-mono font-semibold ${
                          s.avg_clv_pts !== null && s.avg_clv_pts > 0
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : s.avg_clv_pts !== null && s.avg_clv_pts < 0
                            ? 'text-rose-600 dark:text-rose-400'
                            : 'text-slate-400'
                        }`}
                      >
                        {s.avg_clv_pts !== null ? `${fmtSigned(s.avg_clv_pts, 2)} pts` : '—'}
                      </td>
                      <td
                        className={`py-2.5 pl-3 text-right font-mono font-semibold ${
                          s.p_win_1szn_pct !== null && s.p_win_1szn_pct >= 80
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : s.p_win_1szn_pct !== null && s.p_win_1szn_pct < 50
                            ? 'text-rose-600 dark:text-rose-400'
                            : 'text-slate-700 dark:text-slate-200'
                        }`}
                      >
                        {s.p_win_1szn_pct !== null ? `${s.p_win_1szn_pct.toFixed(1)}%` : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Simulated $1,000 Empirical Portfolio Backtest Panel */}
      {data.portfolio_backtest && (
        <PortfolioBacktestPanel
          portfolio={data.portfolio_backtest}
          isDark={isDark}
          gridColor={gridColor}
          axisColor={axisColor}
          tooltipStyle={tooltipStyle}
        />
      )}

      {/* Edge Bucket ATS Bar Chart */}
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
        <div className="mb-3">
          <h2 className="text-sm font-bold text-slate-900 dark:text-white">
            ATS Win Rate &amp; Exact ROI by Model Edge Bucket
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Performance against the consensus opening spread grouped by model disagreement size (
            {isCv ? '2025-2026 Expanding CV' : '2027 Blind Season'}).
          </p>
        </div>

        {edgeBuckets.length === 0 ? (
          <p className="py-10 text-center text-xs text-slate-400">
            No market-matched ATS buckets available for this division yet.
          </p>
        ) : (
          <div className="grid grid-cols-1 items-center gap-4 lg:grid-cols-12">
            <div className="h-[260px] w-full lg:col-span-7">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={edgeBuckets} margin={{ top: 10, right: 16, left: -12, bottom: 4 }}>
                  <CartesianGrid stroke={gridColor} strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="bucket" tick={{ fill: axisColor, fontSize: 11 }} />
                  <YAxis
                    domain={[0, 100]}
                    tickFormatter={(v) => `${v}%`}
                    tick={{ fill: axisColor, fontSize: 11 }}
                  />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    content={({ active, payload }) => {
                      if (!active || !payload?.length) return null;
                      const b = payload[0].payload as (typeof edgeBuckets)[number];
                      return (
                        <div
                          className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs shadow-md dark:border-slate-700 dark:bg-slate-900"
                        >
                          <p className="font-bold text-slate-900 dark:text-white">{b.bucket}</p>
                          <div className="tabular-nums mt-1 space-y-0.5 text-[11px] text-slate-600 dark:text-slate-300">
                            <p>Record: <strong>{b.record}</strong> ({b.pct !== null ? fmtPercent(b.pct, 1) : '—'})</p>
                            {b.exact_roi_pct !== null && b.exact_roi_pct !== undefined && (
                              <p>Exact ROI: <strong>{fmtSignedPct(b.exact_roi_pct)}</strong></p>
                            )}
                            {b.avg_clv_pts !== null && b.avg_clv_pts !== undefined && (
                              <p>Avg CLV: <strong>{fmtSigned(b.avg_clv_pts, 2)} pts</strong></p>
                            )}
                          </div>
                        </div>
                      );
                    }}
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

            <div className="space-y-2 lg:col-span-5">
              {edgeBuckets.map((b) => (
                <div
                  key={b.bucket}
                  className="tabular-nums flex items-center justify-between gap-3 rounded-xl border border-slate-100 bg-slate-50 px-3.5 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-800/60"
                >
                  <div>
                    <p className="font-bold text-slate-900 dark:text-white">{b.bucket}</p>
                    <p className="text-[11px] text-slate-500 dark:text-slate-400">
                      Record: {b.record}
                      {b.avg_clv_pts !== null && b.avg_clv_pts !== undefined
                        ? ` · CLV ${fmtSigned(b.avg_clv_pts, 2)}`
                        : ''}
                    </p>
                  </div>
                  <div className="text-right">
                    <p
                      className={`font-mono text-base font-extrabold leading-tight ${
                        b.pctNum >= 52.4
                          ? 'text-emerald-600 dark:text-emerald-400'
                          : b.pctNum >= 50
                          ? 'text-slate-700 dark:text-slate-200'
                          : 'text-rose-600 dark:text-rose-400'
                      }`}
                    >
                      {b.pct !== null ? fmtPercent(b.pct, 1) : '—'}
                    </p>
                    {b.exact_roi_pct !== null && b.exact_roi_pct !== undefined && (
                      <p
                        className={`font-mono text-[11px] font-bold ${
                          b.exact_roi_pct > 0
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : b.exact_roi_pct < 0
                            ? 'text-rose-600 dark:text-rose-400'
                            : 'text-slate-500'
                        }`}
                      >
                        {fmtSignedPct(b.exact_roi_pct)} ROI
                      </p>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Charts Row: Calibration & Cumulative MAE/Brier */}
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

        {/* Cumulative Performance vs Opening Market (or Legacy fallback) */}
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
          <div className="mb-3 flex items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold text-slate-900 dark:text-white">
                Cumulative {curveMetric === 'mae' ? 'Spread MAE' : 'Brier Score'}
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {hasMarketRolling
                  ? `${modelTitle} vs ${marketTitle} (lower is better).`
                  : 'Model vs Legacy Hoops-Elo across the season (lower is better).'}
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
                      curveMetric === 'mae' ? `${val.toFixed(3)} pts` : val.toFixed(5),
                      name,
                    ]}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Line
                    type="monotone"
                    dataKey={curveMetric === 'mae' ? 'model_mae' : 'model_brier'}
                    name={modelTitle}
                    stroke="#2563eb"
                    strokeWidth={2.5}
                    dot={false}
                  />
                  {hasMarketRolling && (
                    <Line
                      type="monotone"
                      dataKey={curveMetric === 'mae' ? 'market_mae' : 'market_brier'}
                      name="Consensus Opening Market"
                      stroke="#f97316"
                      strokeWidth={2}
                      strokeDasharray="5 3"
                      dot={false}
                    />
                  )}
                  {!hasMarketRolling && hasLegacyRolling && (
                    <Line
                      type="monotone"
                      dataKey={curveMetric === 'mae' ? 'legacy_mae' : 'legacy_brier'}
                      name="Legacy Hoops-Elo"
                      stroke="#f97316"
                      strokeWidth={2}
                      strokeDasharray="5 3"
                      dot={false}
                    />
                  )}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Notable Games */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <NotableGamesList
          title="Best 2027 Model Calls"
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

function PortfolioBacktestPanel({
  portfolio,
  isDark,
  gridColor,
  axisColor,
  tooltipStyle,
}: {
  portfolio: BacktestPortfolioData;
  isDark: boolean;
  gridColor: string;
  axisColor: string;
  tooltipStyle: Record<string, string | number>;
}) {
  const [seasonKey, setSeasonKey] = useState<PortfolioSeasonKey>('2027');
  const [useLogScale, setUseLogScale] = useState(true);
  const [enabledKeys, setEnabledKeys] = useState<Record<BacktestSizingKey, boolean>>({
    flat: true,
    k25: true,
    k50: true,
    k100: true,
  });

  const seasonData = portfolio.seasons[seasonKey];
  const s = seasonData.summary;

  const toggleKey = (key: BacktestSizingKey) => {
    setEnabledKeys((prev) => {
      const next = { ...prev, [key]: !prev[key] };
      if (!SIZING_ORDER.some((k) => next[k])) return prev;
      return next;
    });
  };

  const chartData = useMemo(() => {
    return (seasonData.equity_curve || []).map((pt) => ({
      ...pt,
      shortDate: fmtDateShort(pt.date),
      flat: useLogScale ? Math.max(1, pt.flat) : pt.flat,
      k25: useLogScale ? Math.max(1, pt.k25) : pt.k25,
      k50: useLogScale ? Math.max(1, pt.k50) : pt.k50,
      k100: useLogScale ? Math.max(1, pt.k100) : pt.k100,
    }));
  }, [seasonData.equity_curve, useLogScale]);

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
      {/* Header + Controls */}
      <div className="mb-4 flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900 sm:text-base dark:text-white">
            <TrendingUp className="h-4 w-4 text-emerald-500" />
            Simulated $1,000 Empirical Portfolio Backtest
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            {portfolio.policy_label} · {seasonData.date_range}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px] dark:border-slate-700 dark:bg-slate-800">
            {(['2027', '2026', '2025'] as PortfolioSeasonKey[]).map((sk) => (
              <button
                key={sk}
                type="button"
                onClick={() => setSeasonKey(sk)}
                className={`cursor-pointer rounded-md px-2.5 py-1 font-bold transition ${
                  seasonKey === sk
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
                    : 'text-slate-500 hover:text-slate-700 dark:hover:text-slate-300'
                }`}
              >
                {portfolio.seasons[sk].label}
              </button>
            ))}
          </div>

          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px] dark:border-slate-700 dark:bg-slate-800">
            <button
              type="button"
              onClick={() => setUseLogScale(true)}
              className={`cursor-pointer rounded-md px-2 py-1 font-bold ${
                useLogScale
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
                  : 'text-slate-500'
              }`}
            >
              Log
            </button>
            <button
              type="button"
              onClick={() => setUseLogScale(false)}
              className={`cursor-pointer rounded-md px-2 py-1 font-bold ${
                !useLogScale
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
                  : 'text-slate-500'
              }`}
            >
              Linear
            </button>
          </div>
        </div>
      </div>

      {/* Stat Tiles */}
      <div className="tabular-nums mb-4 grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
        <PortfolioStatTile
          label="Win %"
          value={`${s.win_pct.toFixed(1)}%`}
          sub={`${s.wins.toLocaleString()}-${s.losses.toLocaleString()} (${s.n_bets.toLocaleString()} bets)`}
          tone="default"
        />
        <PortfolioStatTile
          label="Flat ROI"
          value={fmtSignedPct(s.flat_roi_pct)}
          sub={`$${portfolio.flat_unit_usd}/bet fixed`}
          tone={s.flat_roi_pct >= 0 ? 'emerald' : 'rose'}
        />
        <PortfolioStatTile
          label="Kelly ROI"
          value={fmtSignedPct(s.kelly_roi_pct)}
          sub="1.00x stake-weighted"
          tone={s.kelly_roi_pct >= 0 ? 'emerald' : 'rose'}
        />
        <PortfolioStatTile
          label="Avg CLV"
          value={s.avg_clv_pts !== null ? `${fmtSigned(s.avg_clv_pts, 2)} pts` : '—'}
          sub="vs closing spread/total"
          tone={s.avg_clv_pts !== null && s.avg_clv_pts > 0 ? 'emerald' : 'default'}
        />
        <PortfolioStatTile
          label="Annualized Sharpe"
          value={s.sharpe.toFixed(2)}
          sub={`${s.n_days} settled days`}
          tone="blue"
        />
        <PortfolioStatTile
          label="P(Winning Season)"
          value={`${s.p_win_1szn_kelly_pct.toFixed(1)}%`}
          sub={`Flat: ${s.p_win_1szn_flat_pct.toFixed(1)}%`}
          tone={s.p_win_1szn_kelly_pct >= 90 ? 'emerald' : 'default'}
        />
      </div>

      {/* Curve Toggle Pills */}
      <div className="mb-3 flex flex-wrap items-center gap-1.5">
        {SIZING_ORDER.map((key) => {
          const meta = SIZING_META[key];
          const active = enabledKeys[key];
          return (
            <button
              key={key}
              type="button"
              onClick={() => toggleKey(key)}
              aria-pressed={active}
              className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-bold transition ${
                active
                  ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-950'
                  : 'bg-slate-100 text-slate-500 line-through dark:bg-slate-800 dark:text-slate-400'
              }`}
            >
              <span className={`h-2 w-2 rounded-full ${active ? meta.dotClass : 'bg-slate-400'}`} />
              {meta.label}
            </button>
          );
        })}
      </div>

      {/* Equity Curve */}
      <div className="h-[290px] w-full sm:h-[320px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 10, right: 16, left: 4, bottom: 4 }}>
            <CartesianGrid stroke={gridColor} strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="shortDate" tick={{ fill: axisColor, fontSize: 11 }} minTickGap={24} />
            <YAxis
              scale={useLogScale ? 'log' : 'auto'}
              domain={useLogScale ? ['auto', 'auto'] : [0, 'auto']}
              allowDataOverflow={false}
              width={66}
              tickFormatter={(v) => fmtCompactUsd(Number(v))}
              tick={{ fill: axisColor, fontSize: 11 }}
            />
            <Tooltip
              contentStyle={tooltipStyle}
              formatter={(val: number, name: string) => [fmtCompactUsd(Number(val)), name]}
              labelFormatter={(label) => String(label)}
            />
            <ReferenceLine
              y={portfolio.starting_bankroll}
              stroke={isDark ? '#475569' : '#94a3b8'}
              strokeDasharray="4 4"
            />
            {SIZING_ORDER.map((key) =>
              enabledKeys[key] ? (
                <Line
                  key={key}
                  type="monotone"
                  dataKey={key}
                  name={SIZING_META[key].label}
                  stroke={SIZING_META[key].color}
                  strokeWidth={key === 'flat' ? 2 : 2.5}
                  dot={false}
                />
              ) : null
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Sizing Tiers Comparison Strip */}
      <div className="tabular-nums mt-4 grid grid-cols-2 gap-2.5 lg:grid-cols-4">
        {s.sizing_tiers.map((t) => (
          <div
            key={t.key}
            className="rounded-xl border border-slate-100 bg-slate-50/90 p-3 text-xs dark:border-slate-800 dark:bg-slate-900/60"
          >
            <div className="flex items-center gap-1.5">
              <span className={`h-2 w-2 rounded-full ${SIZING_META[t.key].dotClass}`} />
              <p className="font-bold text-slate-700 dark:text-slate-200">{t.label}</p>
            </div>
            <p className="mt-1 font-mono text-base font-extrabold text-slate-900 dark:text-white">
              {fmtCompactUsd(t.final_bankroll)}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
              {fmtCompactPct(t.total_return_pct)} · Max DD {t.max_drawdown_pct.toFixed(1)}%
            </p>
            <p className="text-[10px] text-slate-400">
              ROI {fmtSignedPct(t.roi_pct)}
              {t.avg_stake_pct !== null && t.avg_stake_pct !== undefined
                ? ` · Avg stake ${t.avg_stake_pct.toFixed(2)}%`
                : ''}
            </p>
          </div>
        ))}
      </div>

      {/* Honest Disclaimer */}
      <p className="mt-3 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
        {portfolio.disclaimer}
      </p>
    </section>
  );
}

function PortfolioStatTile({
  label,
  value,
  sub,
  tone,
}: {
  label: string;
  value: string;
  sub: string;
  tone: 'default' | 'emerald' | 'rose' | 'blue';
}) {
  const valueClass =
    tone === 'emerald'
      ? 'text-emerald-600 dark:text-emerald-400'
      : tone === 'rose'
      ? 'text-rose-600 dark:text-rose-400'
      : tone === 'blue'
      ? 'text-blue-600 dark:text-blue-400'
      : 'text-slate-900 dark:text-white';

  return (
    <div className="rounded-xl border border-slate-100 bg-slate-50/90 px-3 py-2.5 dark:border-slate-800 dark:bg-slate-900/50">
      <p className="text-[10px] font-bold uppercase tracking-wider text-slate-400">{label}</p>
      <p className={`mt-0.5 font-mono text-lg font-extrabold leading-tight ${valueClass}`}>{value}</p>
      <p className="mt-0.5 truncate text-[10px] text-slate-500 dark:text-slate-400">{sub}</p>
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
  roiPct,
  clvPts,
  footerNote,
  footerPositive,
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
  roiPct?: number | null | undefined;
  clvPts?: number | null | undefined;
  footerNote?: string;
  footerPositive?: boolean;
}) {
  const hasFooter =
    logLoss !== undefined ||
    Boolean(atsText) ||
    (roiPct !== undefined && roiPct !== null) ||
    (clvPts !== undefined && clvPts !== null) ||
    Boolean(footerNote);

  return (
    <div className={`rounded-2xl border bg-white p-4 shadow-xs sm:p-5 dark:bg-[#111827] ${accentBorder}`}>
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-sm font-extrabold text-slate-900 dark:text-white">{title}</h2>
        <span className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${badgeColor}`}>
          {badge}
        </span>
      </div>

      <div className="tabular-nums mt-4 grid grid-cols-2 gap-x-4 gap-y-3">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Spread MAE</p>
          <p className="font-mono text-xl font-extrabold text-slate-900 dark:text-white">
            {mae !== null && mae !== undefined ? fmtNumber(mae, 3) : '—'}
          </p>
        </div>
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Spread RMSE</p>
          <p className="font-mono text-xl font-extrabold text-slate-900 dark:text-white">
            {rmse !== null && rmse !== undefined ? fmtNumber(rmse, 3) : '—'}
          </p>
        </div>
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Brier Score</p>
          <p className="font-mono text-lg font-bold text-blue-600 dark:text-blue-400">
            {brier !== null && brier !== undefined ? fmtNumber(brier, 5) : '—'}
          </p>
        </div>
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Straight-Up %</p>
          <p className="font-mono text-lg font-bold text-emerald-600 dark:text-emerald-400">
            {suAcc !== null && suAcc !== undefined ? fmtPercent(suAcc, 1) : '—'}
          </p>
        </div>
      </div>

      {hasFooter && (
        <div className="tabular-nums mt-3 space-y-1 border-t border-slate-100 pt-2.5 text-xs dark:border-slate-800">
          <div className="flex flex-wrap items-center justify-between gap-2">
            {logLoss !== undefined && logLoss !== null && (
              <span className="text-slate-500 dark:text-slate-400">
                Log Loss{' '}
                <strong className="font-mono text-slate-800 dark:text-slate-200">{fmtNumber(logLoss, 3)}</strong>
              </span>
            )}
            {atsText && (
              <span className="font-bold text-orange-600 dark:text-orange-400">ATS {atsText}</span>
            )}
          </div>
          {(roiPct !== undefined && roiPct !== null) || (clvPts !== undefined && clvPts !== null) ? (
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
              {roiPct !== undefined && roiPct !== null && (
                <span className="text-slate-500 dark:text-slate-400">
                  All-game ROI{' '}
                  <strong
                    className={`font-mono ${
                      roiPct > 0
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : roiPct < 0
                        ? 'text-rose-600 dark:text-rose-400'
                        : 'text-slate-700 dark:text-slate-200'
                    }`}
                  >
                    {fmtSignedPct(roiPct)}
                  </strong>
                </span>
              )}
              {clvPts !== undefined && clvPts !== null && (
                <span className="text-slate-500 dark:text-slate-400">
                  Avg CLV{' '}
                  <strong className="font-mono text-emerald-600 dark:text-emerald-400">
                    {fmtSigned(clvPts, 2)} pts
                  </strong>
                </span>
              )}
            </div>
          ) : null}
          {footerNote && (
            <p
              className={`text-[11px] font-semibold ${
                footerPositive ? 'text-emerald-600 dark:text-emerald-400' : 'text-slate-500 dark:text-slate-400'
              }`}
            >
              {footerNote}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

function EdgeDeltaCard({
  maeDelta,
  rmseDelta,
  brierDelta,
  clvPts,
  highEdgeBucket,
}: {
  maeDelta: number | null;
  rmseDelta: number | null;
  brierDelta: number | null;
  clvPts: number | null | undefined;
  highEdgeBucket: { bucket: string; pct: number | null; record: string; exact_roi_pct?: number | null } | null;
}) {
  return (
    <div className="rounded-2xl border border-emerald-200/80 bg-white p-4 shadow-xs sm:p-5 dark:border-emerald-500/30 dark:bg-[#111827]">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-sm font-extrabold text-slate-900 dark:text-white">Model Advantage vs Market</h2>
        <span className="shrink-0 rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-bold uppercase text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300">
          Delta
        </span>
      </div>

      <div className="tabular-nums mt-4 grid grid-cols-2 gap-x-4 gap-y-3">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">MAE Change</p>
          <p
            className={`font-mono text-xl font-extrabold ${
              maeDelta !== null && maeDelta < 0
                ? 'text-emerald-600 dark:text-emerald-400'
                : 'text-slate-900 dark:text-white'
            }`}
          >
            {maeDelta !== null ? fmtSigned(maeDelta, 3) : '—'}
          </p>
        </div>
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">RMSE Change</p>
          <p
            className={`font-mono text-xl font-extrabold ${
              rmseDelta !== null && rmseDelta < 0
                ? 'text-emerald-600 dark:text-emerald-400'
                : 'text-slate-900 dark:text-white'
            }`}
          >
            {rmseDelta !== null ? fmtSigned(rmseDelta, 3) : '—'}
          </p>
        </div>
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Brier Change</p>
          <p
            className={`font-mono text-lg font-bold ${
              brierDelta !== null && brierDelta < 0
                ? 'text-emerald-600 dark:text-emerald-400'
                : 'text-slate-900 dark:text-white'
            }`}
          >
            {brierDelta !== null ? fmtSigned(brierDelta, 5) : '—'}
          </p>
        </div>
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Avg CLV</p>
          <p className="font-mono text-lg font-bold text-emerald-600 dark:text-emerald-400">
            {clvPts !== null && clvPts !== undefined ? `${fmtSigned(clvPts, 2)}` : '—'}
          </p>
        </div>
      </div>

      {highEdgeBucket && (
        <div className="tabular-nums mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-xs dark:border-slate-800">
          <span className="text-slate-500 dark:text-slate-400">
            Top bucket <strong className="text-slate-800 dark:text-slate-200">{highEdgeBucket.bucket}</strong>
          </span>
          <span className="font-mono font-bold text-emerald-600 dark:text-emerald-400">
            {highEdgeBucket.pct !== null ? fmtPercent(highEdgeBucket.pct, 1) : '—'} ({highEdgeBucket.record})
          </span>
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
                ? `${g.away_score}-${g.home_score}`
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
                      ? ` · Open ${fmtFavoriteSpread(g.market_home_spread, homeLabel, awayLabel)}`
                      : ''}
                  </p>
                </div>
                <div className="tabular-nums shrink-0 text-right">
                  {scoreStr && <p className="font-mono font-bold text-slate-900 dark:text-white">{scoreStr}</p>}
                  {g.spread_edge !== null && g.spread_edge !== undefined && (
                    <p className="text-[10px] font-bold text-orange-600 dark:text-orange-400">
                      Edge {Math.abs(g.spread_edge).toFixed(1)} pts
                      {g.clv_pts !== null && g.clv_pts !== undefined
                        ? ` · CLV ${fmtSigned(g.clv_pts, 1)}`
                        : ''}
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
