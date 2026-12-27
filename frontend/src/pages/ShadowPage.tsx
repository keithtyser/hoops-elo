import { useEffect, useMemo, useState } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Activity,
  Clock,
  Layers,
  Lock,
  ShieldCheck,
  Target,
  TrendingDown,
  TrendingUp,
  Wallet,
} from 'lucide-react';
import { api } from '../api';
import { useApp } from '../context/AppContext';
import type {
  ShadowBet,
  ShadowBetStatus,
  ShadowEquityPoint,
  ShadowMarketStats,
  ShadowMarketType,
  ShadowPortfolio,
} from '../types';
import {
  fmtAmericanOdds,
  fmtDateShort,
  fmtPercent,
  fmtSigned,
  fmtSignedUsd,
  fmtTipoff,
  fmtUpdatedRelative,
  fmtUsd,
  fmtUtcTimestamp,
} from '../utils/format';
import { EmptyState, ErrorBanner, LoadingSpinner } from '../components/EmptyState';
import { TeamBadge } from '../components/TeamBadge';

type StatusFilter = 'all' | ShadowBetStatus;
type DivisionFilter = 'all' | 'M' | 'W';
type MarketFilter = 'all' | ShadowMarketType;

function fmtMarketTypeLabel(mt: ShadowMarketType): string {
  if (mt === 'moneyline') return 'ML';
  if (mt === 'total') return 'Total';
  return 'Spread';
}

function fmtLineValue(line: number | null | undefined, marketType: ShadowMarketType, odds?: number): string {
  if (marketType === 'moneyline') {
    return odds !== undefined ? fmtAmericanOdds(odds) : 'ML';
  }
  if (line === null || line === undefined || Number.isNaN(line)) return '—';
  return line.toFixed(1);
}

function fmtModelLineValue(line: number | null | undefined, marketType: ShadowMarketType): string {
  if (line === null || line === undefined || Number.isNaN(line)) return '—';
  if (marketType === 'moneyline' && line >= 0 && line <= 1) {
    return fmtPercent(line, 1);
  }
  return line.toFixed(1);
}

function statusPillClasses(status: ShadowBetStatus): string {
  if (status === 'win') {
    return 'bg-emerald-100 text-emerald-700 dark:bg-emerald-500/20 dark:text-emerald-300';
  }
  if (status === 'loss') {
    return 'bg-rose-100 text-rose-700 dark:bg-rose-500/20 dark:text-rose-300';
  }
  if (status === 'push') {
    return 'bg-slate-200 text-slate-700 dark:bg-slate-700 dark:text-slate-200';
  }
  return 'bg-blue-100 text-blue-700 dark:bg-blue-500/20 dark:text-blue-300';
}

function statusLabel(status: ShadowBetStatus): string {
  if (status === 'win') return 'Won';
  if (status === 'loss') return 'Lost';
  if (status === 'push') return 'Push';
  return 'Pending';
}

function divisionBadgeClasses(gender: 'M' | 'W'): string {
  return gender === 'M'
    ? 'bg-blue-50 text-blue-700 ring-1 ring-blue-200/80 dark:bg-blue-500/15 dark:text-blue-300 dark:ring-blue-500/30'
    : 'bg-orange-50 text-orange-700 ring-1 ring-orange-200/80 dark:bg-orange-500/15 dark:text-orange-300 dark:ring-orange-500/30';
}

export function ShadowPage() {
  const { theme } = useApp();
  const [data, setData] = useState<ShadowPortfolio | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [curveMode, setCurveMode] = useState<'equity' | 'pnl'>('equity');

  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [divisionFilter, setDivisionFilter] = useState<DivisionFilter>('all');
  const [marketFilter, setMarketFilter] = useState<MarketFilter>('all');

  const isDark = theme === 'dark';
  const gridColor = isDark ? '#1e293b' : '#e2e8f0';
  const axisColor = isDark ? '#94a3b8' : '#64748b';

  const loadPortfolio = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getShadowPortfolio();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load shadow portfolio.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadPortfolio();
  }, []);

  const allLedgerBets = useMemo(() => {
    if (!data) return [] as ShadowBet[];
    const combined = [...(data.active_bets || []), ...(data.settled_bets || [])];
    return combined.sort((a, b) => {
      const ta = new Date(a.locked_at_utc || a.date || 0).getTime();
      const tb = new Date(b.locked_at_utc || b.date || 0).getTime();
      if (tb !== ta) return tb - ta;
      return String(b.bet_id).localeCompare(String(a.bet_id));
    });
  }, [data]);

  const filteredLedgerBets = useMemo(() => {
    return allLedgerBets.filter((bet) => {
      if (statusFilter !== 'all' && bet.status !== statusFilter) return false;
      if (divisionFilter !== 'all' && bet.gender !== divisionFilter) return false;
      if (marketFilter !== 'all' && bet.market_type !== marketFilter) return false;
      return true;
    });
  }, [allLedgerBets, statusFilter, divisionFilter, marketFilter]);

  const hasActiveFilters = statusFilter !== 'all' || divisionFilter !== 'all' || marketFilter !== 'all';

  if (loading) {
    return <LoadingSpinner label="Loading live shadow portfolio..." />;
  }
  if (error) {
    return <ErrorBanner message={error} onRetry={() => void loadPortfolio()} />;
  }
  if (!data) {
    return (
      <EmptyState
        icon={<Wallet className="h-5 w-5" />}
        title="Shadow portfolio unavailable"
        description="The simulated bankroll ledger will appear here once initialized."
      />
    );
  }

  const s = data.summary;
  const policy = data.sizing_policy;
  const startingBankroll = data.starting_bankroll || 1000;
  const netPnlPositive = s.net_pnl > 0.005;
  const netPnlNegative = s.net_pnl < -0.005;
  const deployedPct = s.current_equity > 0 ? Math.min(100, Math.max(0, (s.open_exposure / s.current_equity) * 100)) : 0;

  const equityData = (data.equity_curve || []).map((pt) => ({
    ...pt,
    shortDate: fmtDateShort(pt.date),
  }));
  const chartColor = netPnlNegative ? '#f43f5e' : '#10b981';
  const refLineValue = curveMode === 'equity' ? startingBankroll : 0;

  const activeBets = data.active_bets || [];
  const marketRows = data.by_market || [];

  const statusCounts: Record<StatusFilter, number> = {
    all: allLedgerBets.length,
    pending: allLedgerBets.filter((b) => b.status === 'pending').length,
    win: allLedgerBets.filter((b) => b.status === 'win').length,
    loss: allLedgerBets.filter((b) => b.status === 'loss').length,
    push: allLedgerBets.filter((b) => b.status === 'push').length,
  };

  return (
    <div className="space-y-5">
      {/* Hero Bankroll Banner */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-6 dark:border-slate-800 dark:bg-[#111827]">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-emerald-700 ring-1 ring-emerald-200/80 dark:bg-emerald-500/15 dark:text-emerald-300 dark:ring-emerald-500/30">
                <Lock className="h-3 w-3" />
                Live Paper Portfolio
              </span>
              <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
                {data.inception_date ? `Since ${fmtDateShort(data.inception_date)}` : 'Ready for Day 1'}
                {data.updated_at ? ` · Updated ${fmtUpdatedRelative(data.updated_at)}` : ''}
              </span>
            </div>

            <div className="flex flex-wrap items-baseline gap-3">
              <h1 className="tabular-nums font-mono text-3xl font-extrabold tracking-tight text-slate-900 sm:text-4xl dark:text-white">
                {fmtUsd(s.current_equity)}
              </h1>
              <span
                className={`tabular-nums inline-flex items-center gap-1 rounded-full px-2.5 py-1 font-mono text-xs font-bold sm:text-sm ${
                  netPnlPositive
                    ? 'bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300'
                    : netPnlNegative
                    ? 'bg-rose-50 text-rose-700 dark:bg-rose-500/15 dark:text-rose-300'
                    : 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300'
                }`}
              >
                {netPnlPositive ? (
                  <TrendingUp className="h-3.5 w-3.5" />
                ) : netPnlNegative ? (
                  <TrendingDown className="h-3.5 w-3.5" />
                ) : null}
                {fmtSignedUsd(s.net_pnl)} ({fmtSigned(s.roi_on_bankroll_pct, 2)}%)
              </span>
            </div>

            <p className="text-xs text-slate-500 sm:text-sm dark:text-slate-400">
              Simulated {fmtUsd(startingBankroll, 0)} bankroll tracking pre-tipoff locked picks across Men&apos;s and
              Women&apos;s D1 basketball. Paper ledger only.
            </p>
          </div>

          {/* Cash vs Exposure Box + Sizing Policy */}
          <div className="w-full space-y-3 rounded-xl border border-slate-200/80 bg-slate-50/80 p-3.5 lg:w-[340px] dark:border-slate-800 dark:bg-slate-900/60">
            <div className="tabular-nums flex items-center justify-between text-xs">
              <div>
                <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Cash Available
                </p>
                <p className="font-mono text-base font-bold text-slate-900 dark:text-white">
                  {fmtUsd(s.cash_available)}
                </p>
              </div>
              <div className="text-right">
                <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Open Exposure ({s.pending_bets})
                </p>
                <p className="font-mono text-base font-bold text-blue-600 dark:text-blue-400">
                  {fmtUsd(s.open_exposure)}
                </p>
              </div>
            </div>

            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
              <div
                className="h-full rounded-full bg-blue-600 transition-all duration-300 dark:bg-blue-500"
                style={{ width: `${deployedPct}%` }}
                aria-label={`${deployedPct.toFixed(1)}% of equity deployed`}
              />
            </div>

            <div className="tabular-nums flex flex-wrap items-center gap-1.5 text-[11px] text-slate-600 dark:text-slate-300">
              <span className="inline-flex items-center gap-1 rounded-md bg-white px-2 py-0.5 font-semibold ring-1 ring-slate-200 dark:bg-slate-800 dark:ring-slate-700">
                <ShieldCheck className="h-3 w-3 text-emerald-500" />
                {policy.method}
              </span>
              {policy.max_bet_pct != null && policy.max_bet_pct < 1 ? (
                <span className="rounded-md bg-white px-2 py-0.5 font-medium ring-1 ring-slate-200 dark:bg-slate-800 dark:ring-slate-700">
                  Cap {(policy.max_bet_pct * 100).toFixed(0)}% / bet
                </span>
              ) : (
                <span className="rounded-md bg-white px-2 py-0.5 font-medium ring-1 ring-slate-200 dark:bg-slate-800 dark:ring-slate-700">
                  No arbitrary bet cap
                </span>
              )}
              {policy.max_daily_exposure_pct != null && policy.max_daily_exposure_pct < 1 ? (
                <span className="rounded-md bg-white px-2 py-0.5 font-medium ring-1 ring-slate-200 dark:bg-slate-800 dark:ring-slate-700">
                  {(policy.max_daily_exposure_pct * 100).toFixed(0)}% / day
                </span>
              ) : null}
              {policy.min_bet_usd > 0 ? (
                <span className="rounded-md bg-white px-2 py-0.5 font-medium ring-1 ring-slate-200 dark:bg-slate-800 dark:ring-slate-700">
                  {fmtUsd(policy.min_bet_usd, 0)} min
                </span>
              ) : null}
            </div>
          </div>
        </div>
      </section>

      {/* KPI Strip */}
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <ShadowKpi
          label="Settled Record"
          value={`${s.wins}-${s.losses}-${s.pushes}`}
          sublabel={s.win_pct != null ? `${fmtPercent(s.win_pct, 1)} win rate` : `${s.settled_bets} settled`}
          tone="default"
        />
        <ShadowKpi
          label="Yield on Staked"
          value={s.total_staked > 0 ? `${fmtSigned(s.yield_on_staked_pct, 2)}%` : '—'}
          sublabel={`${fmtUsd(s.total_staked)} risked`}
          tone={s.yield_on_staked_pct > 0 ? 'emerald' : s.yield_on_staked_pct < 0 ? 'rose' : 'default'}
        />
        <ShadowKpi
          label="Average CLV"
          value={s.avg_clv_pts != null ? `${fmtSigned(s.avg_clv_pts, 2)} pts` : '—'}
          sublabel={s.beat_close_pct != null ? `${fmtPercent(s.beat_close_pct, 1)} beat close` : 'Awaiting closes'}
          tone={
            s.avg_clv_pts != null
              ? s.avg_clv_pts > 0
                ? 'emerald'
                : s.avg_clv_pts < 0
                ? 'rose'
                : 'default'
              : 'default'
          }
        />
        <ShadowKpi
          label="Open Exposure"
          value={fmtUsd(s.open_exposure)}
          sublabel={`${s.pending_bets} pending ${s.pending_bets === 1 ? 'bet' : 'bets'}`}
          tone="blue"
        />
        <ShadowKpi
          label="Max Drawdown"
          value={`${s.max_drawdown_pct.toFixed(2)}%`}
          sublabel={s.sharpe_est != null ? `Sharpe ${s.sharpe_est.toFixed(2)}` : 'Sharpe —'}
          tone={s.max_drawdown_pct >= 15 ? 'rose' : 'default'}
        />
        <ShadowKpi
          label="Starting Bankroll"
          value={fmtUsd(startingBankroll)}
          sublabel={data.updated_at ? fmtUtcTimestamp(data.updated_at) : 'Day 0 baseline'}
          tone="default"
        />
      </section>

      {/* Interactive Equity Curve */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
        <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
              <Activity className="h-4 w-4 text-emerald-500" />
              {curveMode === 'equity' ? 'Bankroll Equity Curve' : 'Cumulative PnL'}
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {curveMode === 'equity'
                ? `Daily settled bankroll vs ${fmtUsd(startingBankroll, 0)} starting baseline.`
                : 'Cumulative net profit and loss after each settled day.'}
            </p>
          </div>

          <div className="inline-flex shrink-0 rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px] dark:border-slate-700 dark:bg-slate-800">
            <button
              type="button"
              onClick={() => setCurveMode('equity')}
              className={`cursor-pointer rounded-md px-2.5 py-1 font-bold transition ${
                curveMode === 'equity'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
                  : 'text-slate-500 hover:text-slate-800 dark:text-slate-400'
              }`}
            >
              Equity
            </button>
            <button
              type="button"
              onClick={() => setCurveMode('pnl')}
              className={`cursor-pointer rounded-md px-2.5 py-1 font-bold transition ${
                curveMode === 'pnl'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
                  : 'text-slate-500 hover:text-slate-800 dark:text-slate-400'
              }`}
            >
              Cum. PnL
            </button>
          </div>
        </div>

        {equityData.length < 2 ? (
          <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/70 px-6 py-12 text-center dark:border-slate-800 dark:bg-slate-900/40">
            <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-full bg-white text-emerald-600 shadow-xs ring-1 ring-slate-200 dark:bg-slate-800 dark:text-emerald-400 dark:ring-slate-700">
              <TrendingUp className="h-5 w-5" />
            </div>
            <p className="text-sm font-bold text-slate-900 dark:text-white">
              Baseline locked at {fmtUsd(startingBankroll)}
            </p>
            <p className="mt-1 max-w-md text-xs text-slate-500 dark:text-slate-400">
              {activeBets.length > 0
                ? `${activeBets.length} pre-tipoff ${activeBets.length === 1 ? 'bet is' : 'bets are'} active right now. The equity curve plots automatically after the first slate settles.`
                : 'No games have settled yet. Daily bankroll points appear automatically once locked shadow bets are graded.'}
            </p>
          </div>
        ) : (
          <div className="h-[270px] w-full sm:h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={equityData} margin={{ top: 12, right: 16, left: 0, bottom: 4 }}>
                <defs>
                  <linearGradient id="shadowEquityFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor={chartColor} stopOpacity={0.28} />
                    <stop offset="95%" stopColor={chartColor} stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke={gridColor} strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="shortDate" tick={{ fill: axisColor, fontSize: 11 }} />
                <YAxis
                  domain={['auto', 'auto']}
                  width={58}
                  tickFormatter={(v) =>
                    curveMode === 'equity' ? `$${Math.round(Number(v))}` : fmtSignedUsd(Number(v), 0)
                  }
                  tick={{ fill: axisColor, fontSize: 11 }}
                />
                <Tooltip content={<EquityTooltip mode={curveMode} isDark={isDark} />} />
                <ReferenceLine
                  y={refLineValue}
                  stroke={isDark ? '#64748b' : '#94a3b8'}
                  strokeDasharray="4 4"
                  label={{
                    value: curveMode === 'equity' ? `${fmtUsd(startingBankroll, 0)} Start` : '$0',
                    fill: isDark ? '#94a3b8' : '#64748b',
                    fontSize: 10,
                    position: 'insideTopRight',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey={curveMode === 'equity' ? 'equity' : 'cumulative_pnl'}
                  stroke={chartColor}
                  strokeWidth={2.5}
                  fill="url(#shadowEquityFill)"
                  activeDot={{ r: 5, strokeWidth: 2, stroke: isDark ? '#0f172a' : '#ffffff' }}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>

      {/* Active Pre-Tipoff Shadow Bets */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="flex items-center gap-2 text-base font-extrabold tracking-tight text-slate-900 dark:text-white">
              <Clock className="h-4 w-4 text-blue-600 dark:text-blue-400" />
              Active Pre-Tipoff Bets
              <span className="tabular-nums rounded-full bg-blue-100 px-2 py-0.5 text-[11px] font-bold text-blue-700 dark:bg-blue-500/20 dark:text-blue-300">
                {activeBets.length}
              </span>
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Locked snapshots awaiting closing line and final score settlement.
            </p>
          </div>
          {activeBets.length > 0 && (
            <span className="tabular-nums rounded-lg bg-white px-3 py-1 font-mono text-xs font-bold text-slate-700 ring-1 ring-slate-200 dark:bg-[#111827] dark:text-slate-200 dark:ring-slate-800">
              Total Risk: {fmtUsd(s.open_exposure)}
            </span>
          )}
        </div>

        {activeBets.length === 0 ? (
          <EmptyState
            icon={<Target className="h-5 w-5" />}
            title="No active bets locked"
            description="New pre-tipoff shadow bets appear here automatically when a qualifying slate locks."
          />
        ) : (
          <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3">
            {activeBets.map((bet) => (
              <ActiveBetCard key={bet.bet_id} bet={bet} />
            ))}
          </div>
        )}
      </section>

      {/* Performance by Market */}
      <section className="rounded-2xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-[#111827]">
        <div className="flex items-center justify-between gap-2 border-b border-slate-100 px-4 py-3.5 sm:px-5 dark:border-slate-800">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
              <Layers className="h-4 w-4 text-orange-500" />
              Performance by Market
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Breakdown across Men&apos;s and Women&apos;s spreads, totals, and moneylines.
            </p>
          </div>
        </div>

        {marketRows.length === 0 ? (
          <p className="px-4 py-10 text-center text-xs text-slate-400">
            Market breakdown populates once the first shadow bets settle.
          </p>
        ) : (
          <>
            {/* Desktop Table */}
            <div className="hidden overflow-x-auto md:block">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-100 bg-slate-50/70 text-[10px] font-bold uppercase tracking-wider text-slate-500 dark:border-slate-800 dark:bg-slate-900/40 dark:text-slate-400">
                    <th className="px-4 py-2.5 sm:px-5">Market</th>
                    <th className="px-3 py-2.5 text-right">Bets</th>
                    <th className="px-3 py-2.5 text-right">W-L-P</th>
                    <th className="px-3 py-2.5 text-right">Win %</th>
                    <th className="px-3 py-2.5 text-right">Staked</th>
                    <th className="px-3 py-2.5 text-right">Net PnL</th>
                    <th className="px-3 py-2.5 text-right">ROI %</th>
                    <th className="px-4 py-2.5 text-right sm:px-5">Avg CLV</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {marketRows.map((row) => (
                    <MarketTableRow key={row.market_key} row={row} />
                  ))}
                </tbody>
              </table>
            </div>

            {/* Mobile Stacked Cards */}
            <div className="divide-y divide-slate-100 md:hidden dark:divide-slate-800">
              {marketRows.map((row) => (
                <div key={row.market_key} className="space-y-2 p-4">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <span className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-bold ${divisionBadgeClasses(row.gender)}`}>
                        {row.gender}
                      </span>
                      <span className="truncate text-xs font-bold text-slate-900 dark:text-white">{row.label}</span>
                    </div>
                    <span
                      className={`tabular-nums font-mono text-xs font-extrabold ${
                        row.net_pnl > 0.005
                          ? 'text-emerald-600 dark:text-emerald-400'
                          : row.net_pnl < -0.005
                          ? 'text-rose-600 dark:text-rose-400'
                          : 'text-slate-600 dark:text-slate-300'
                      }`}
                    >
                      {fmtSignedUsd(row.net_pnl)}
                    </span>
                  </div>
                  <div className="tabular-nums grid grid-cols-4 gap-2 text-[11px]">
                    <div>
                      <p className="text-[10px] text-slate-400">Record</p>
                      <p className="font-mono font-semibold text-slate-800 dark:text-slate-200">
                        {row.wins}-{row.losses}-{row.pushes}
                      </p>
                    </div>
                    <div>
                      <p className="text-[10px] text-slate-400">Win %</p>
                      <p className="font-mono font-semibold text-slate-800 dark:text-slate-200">
                        {row.win_pct != null ? fmtPercent(row.win_pct, 1) : '—'}
                      </p>
                    </div>
                    <div>
                      <p className="text-[10px] text-slate-400">ROI</p>
                      <p className="font-mono font-semibold text-slate-800 dark:text-slate-200">
                        {fmtSigned(row.roi_pct, 1)}%
                      </p>
                    </div>
                    <div className="text-right">
                      <p className="text-[10px] text-slate-400">CLV</p>
                      <p
                        className={`font-mono font-semibold ${
                          row.avg_clv_pts != null && row.avg_clv_pts > 0
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : row.avg_clv_pts != null && row.avg_clv_pts < 0
                            ? 'text-rose-600 dark:text-rose-400'
                            : 'text-slate-500'
                        }`}
                      >
                        {row.avg_clv_pts != null ? `${fmtSigned(row.avg_clv_pts, 2)}` : '—'}
                      </p>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </>
        )}
      </section>

      {/* Immutable Shadow Ledger */}
      <section className="rounded-2xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-[#111827]">
        <div className="space-y-3 border-b border-slate-100 p-4 sm:p-5 dark:border-slate-800">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
                <Lock className="h-4 w-4 text-slate-500 dark:text-slate-400" />
                Immutable Shadow Ledger
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Complete history of locked pre-tipoff picks, closing line value, final scores, and running equity.
              </p>
            </div>
            <span className="tabular-nums text-[11px] font-semibold text-slate-500 dark:text-slate-400">
              Showing {filteredLedgerBets.length} of {allLedgerBets.length}{' '}
              {allLedgerBets.length === 1 ? 'bet' : 'bets'}
            </span>
          </div>

          {/* Filter Pills */}
          <div className="flex flex-wrap items-center gap-2">
            <FilterGroup
              ariaLabel="Filter by status"
              value={statusFilter}
              onChange={(v) => setStatusFilter(v as StatusFilter)}
              options={[
                { value: 'all', label: `All (${statusCounts.all})` },
                { value: 'pending', label: `Pending (${statusCounts.pending})` },
                { value: 'win', label: `Won (${statusCounts.win})` },
                { value: 'loss', label: `Lost (${statusCounts.loss})` },
                { value: 'push', label: `Push (${statusCounts.push})` },
              ]}
            />
            <FilterGroup
              ariaLabel="Filter by division"
              value={divisionFilter}
              onChange={(v) => setDivisionFilter(v as DivisionFilter)}
              options={[
                { value: 'all', label: 'All Div' },
                { value: 'M', label: 'Men (M)' },
                { value: 'W', label: 'Women (W)' },
              ]}
            />
            <FilterGroup
              ariaLabel="Filter by market"
              value={marketFilter}
              onChange={(v) => setMarketFilter(v as MarketFilter)}
              options={[
                { value: 'all', label: 'All Mkts' },
                { value: 'spread', label: 'Spread' },
                { value: 'total', label: 'Total' },
                { value: 'moneyline', label: 'ML' },
              ]}
            />
            {hasActiveFilters && (
              <button
                type="button"
                onClick={() => {
                  setStatusFilter('all');
                  setDivisionFilter('all');
                  setMarketFilter('all');
                }}
                className="cursor-pointer rounded-lg px-2 py-1 text-[11px] font-semibold text-orange-600 transition hover:bg-orange-50 dark:text-orange-400 dark:hover:bg-orange-500/10"
              >
                Reset
              </button>
            )}
          </div>
        </div>

        {filteredLedgerBets.length === 0 ? (
          <div className="px-4 py-12 text-center">
            <p className="text-sm font-semibold text-slate-700 dark:text-slate-200">
              {allLedgerBets.length === 0 ? 'Ledger is empty' : 'No bets match the selected filters'}
            </p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              {allLedgerBets.length === 0
                ? 'Locked pre-tipoff entries will appear here once the first slate runs.'
                : 'Try broadening status, division, or market filters.'}
            </p>
          </div>
        ) : (
          <>
            {/* Desktop Ledger Table */}
            <div className="hidden overflow-x-auto lg:block">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-100 bg-slate-50/70 text-[10px] font-bold uppercase tracking-wider text-slate-500 dark:border-slate-800 dark:bg-slate-900/40 dark:text-slate-400">
                    <th className="px-4 py-2.5">Locked (UTC)</th>
                    <th className="px-3 py-2.5">Matchup</th>
                    <th className="px-3 py-2.5">Market</th>
                    <th className="px-3 py-2.5">Selection</th>
                    <th className="px-3 py-2.5 text-right">Lock / Close</th>
                    <th className="px-3 py-2.5 text-right">CLV</th>
                    <th className="px-3 py-2.5 text-right">Stake</th>
                    <th className="px-3 py-2.5 text-center">Score</th>
                    <th className="px-3 py-2.5 text-right">Status / PnL</th>
                    <th className="px-4 py-2.5 text-right">Equity</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {filteredLedgerBets.map((bet) => (
                    <LedgerTableRow key={bet.bet_id} bet={bet} />
                  ))}
                </tbody>
              </table>
            </div>

            {/* Mobile & Tablet Stacked Cards */}
            <div className="divide-y divide-slate-100 lg:hidden dark:divide-slate-800">
              {filteredLedgerBets.map((bet) => (
                <LedgerMobileCard key={bet.bet_id} bet={bet} />
              ))}
            </div>
          </>
        )}
      </section>
    </div>
  );
}

function ShadowKpi({
  label,
  value,
  sublabel,
  tone,
}: {
  label: string;
  value: string;
  sublabel?: string;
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
    <div className="rounded-xl border border-slate-200/90 bg-white p-3.5 shadow-xs dark:border-slate-800 dark:bg-[#111827]">
      <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
        {label}
      </p>
      <p className={`tabular-nums mt-1 font-mono text-lg font-extrabold tracking-tight sm:text-xl ${valueClass}`}>
        {value}
      </p>
      {sublabel && (
        <p className="tabular-nums mt-0.5 truncate text-[11px] text-slate-500 dark:text-slate-400">
          {sublabel}
        </p>
      )}
    </div>
  );
}

function EquityTooltip({
  active,
  payload,
  mode,
  isDark,
}: {
  active?: boolean;
  payload?: Array<{ payload: ShadowEquityPoint }>;
  mode: 'equity' | 'pnl';
  isDark: boolean;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const pt = payload[0].payload;
  return (
    <div
      className={`rounded-xl border px-3 py-2.5 text-xs shadow-lg ${
        isDark
          ? 'border-slate-700 bg-slate-900 text-slate-100'
          : 'border-slate-200 bg-white text-slate-900'
      }`}
    >
      <p className="mb-1.5 font-bold">{fmtDateShort(pt.date)}</p>
      <div className="tabular-nums space-y-1">
        <div className="flex items-center justify-between gap-4">
          <span className="text-slate-500 dark:text-slate-400">Equity</span>
          <span className="font-mono font-bold">{fmtUsd(pt.equity)}</span>
        </div>
        <div className="flex items-center justify-between gap-4">
          <span className="text-slate-500 dark:text-slate-400">
            {mode === 'pnl' ? 'Cum. PnL' : 'Total PnL'}
          </span>
          <span
            className={`font-mono font-bold ${
              pt.cumulative_pnl > 0.005
                ? 'text-emerald-600 dark:text-emerald-400'
                : pt.cumulative_pnl < -0.005
                ? 'text-rose-600 dark:text-rose-400'
                : ''
            }`}
          >
            {fmtSignedUsd(pt.cumulative_pnl)}
          </span>
        </div>
        <div className="flex items-center justify-between gap-4">
          <span className="text-slate-500 dark:text-slate-400">Daily PnL</span>
          <span className="font-mono font-semibold">{fmtSignedUsd(pt.daily_pnl)}</span>
        </div>
        <div className="flex items-center justify-between gap-4 border-t border-slate-200 pt-1 dark:border-slate-700">
          <span className="text-slate-500 dark:text-slate-400">Settled / CLV</span>
          <span className="font-mono text-[11px]">
            {pt.bets_settled} · {fmtSigned(pt.cumulative_clv_pts, 2)} pts
          </span>
        </div>
      </div>
    </div>
  );
}

function ActiveBetCard({ bet }: { bet: ShadowBet }) {
  return (
    <article className="flex flex-col justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-xs transition hover:border-blue-300 dark:border-slate-800 dark:bg-[#111827] dark:hover:border-blue-500/50">
      <div className="space-y-3">
        {/* Top Meta Pills */}
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
            <span className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${divisionBadgeClasses(bet.gender)}`}>
              {bet.gender}
            </span>
            <span className="truncate text-[11px] font-semibold text-slate-600 dark:text-slate-300">
              {bet.market_label}
            </span>
            <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wide text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              {bet.timing}
            </span>
          </div>
          <span className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${statusPillClasses(bet.status)}`}>
            {statusLabel(bet.status)}
          </span>
        </div>

        {/* Matchup */}
        <div className="space-y-1.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-900 dark:text-white">
            <TeamBadge name={bet.away_name} abbrev={bet.away_abbrev} logo={bet.away_logo} size="xs" />
            <span className="truncate">{bet.away_name}</span>
            <span className="text-slate-400">@</span>
            <TeamBadge name={bet.home_name} abbrev={bet.home_abbrev} logo={bet.home_logo} size="xs" />
            <span className="truncate">{bet.home_name}</span>
          </div>
          <p className="tabular-nums text-[11px] text-slate-500 dark:text-slate-400">
            Tipoff {fmtTipoff(bet.tipoff_utc, bet.date)}
            {bet.book ? ` · ${bet.book}` : ''}
          </p>
        </div>

        {/* Selection Highlight */}
        <div className="rounded-xl border border-blue-200/80 bg-blue-50/60 px-3 py-2.5 dark:border-blue-500/30 dark:bg-blue-500/10">
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-extrabold text-slate-900 dark:text-white">{bet.selection}</span>
            <span className="tabular-nums shrink-0 font-mono text-xs font-bold text-slate-700 dark:text-slate-200">
              {fmtAmericanOdds(bet.locked_odds)}
            </span>
          </div>
          <div className="tabular-nums mt-1 flex flex-wrap items-center gap-2 text-[11px]">
            {bet.edge_pts != null && (
              <span className="font-bold text-blue-700 dark:text-blue-300">
                Edge {fmtSigned(bet.edge_pts, 1)} pts
              </span>
            )}
            {bet.ev_pct != null && (
              <span className="font-bold text-emerald-700 dark:text-emerald-300">
                EV {fmtSigned(bet.ev_pct, 1)}%
              </span>
            )}
            {bet.cover_prob != null && (
              <span className="text-slate-600 dark:text-slate-300">
                Prob {fmtPercent(bet.cover_prob, 1)}
              </span>
            )}
          </div>
        </div>

        {/* Numerical Grid */}
        <div className="tabular-nums grid grid-cols-3 gap-2 text-xs">
          <div className="rounded-lg bg-slate-50 px-2.5 py-2 dark:bg-slate-800/60">
            <p className="text-[10px] font-semibold uppercase text-slate-400">Locked</p>
            <p className="font-mono font-bold text-slate-900 dark:text-white">
              {fmtLineValue(bet.locked_line, bet.market_type, bet.locked_odds)}
            </p>
          </div>
          <div className="rounded-lg bg-slate-50 px-2.5 py-2 dark:bg-slate-800/60">
            <p className="text-[10px] font-semibold uppercase text-slate-400">Model</p>
            <p className="font-mono font-bold text-slate-900 dark:text-white">
              {fmtModelLineValue(bet.model_line, bet.market_type)}
            </p>
          </div>
          <div className="rounded-lg bg-slate-50 px-2.5 py-2 dark:bg-slate-800/60">
            <p className="text-[10px] font-semibold uppercase text-slate-400">Stake</p>
            <p className="font-mono font-bold text-slate-900 dark:text-white">
              {fmtUsd(bet.stake_usd)}
            </p>
          </div>
        </div>
      </div>

      {/* Card Footer */}
      <div className="tabular-nums flex items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
        <span className="inline-flex items-center gap-1 truncate">
          <Lock className="h-3 w-3 shrink-0" />
          {fmtUtcTimestamp(bet.locked_at_utc)}
        </span>
        <span className="shrink-0 font-mono font-semibold text-emerald-600 dark:text-emerald-400">
          To win {fmtUsd(bet.to_win_usd)} ({(bet.stake_pct * 100).toFixed(2)}%)
        </span>
      </div>
    </article>
  );
}

function MarketTableRow({ row }: { row: ShadowMarketStats }) {
  const pnlClass =
    row.net_pnl > 0.005
      ? 'text-emerald-600 dark:text-emerald-400'
      : row.net_pnl < -0.005
      ? 'text-rose-600 dark:text-rose-400'
      : 'text-slate-700 dark:text-slate-300';
  const clvClass =
    row.avg_clv_pts != null && row.avg_clv_pts > 0
      ? 'text-emerald-600 dark:text-emerald-400'
      : row.avg_clv_pts != null && row.avg_clv_pts < 0
      ? 'text-rose-600 dark:text-rose-400'
      : 'text-slate-500 dark:text-slate-400';

  return (
    <tr className="tabular-nums transition hover:bg-slate-50/80 dark:hover:bg-slate-800/40">
      <td className="px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2">
          <span className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${divisionBadgeClasses(row.gender)}`}>
            {row.gender}
          </span>
          <span className="font-semibold text-slate-900 dark:text-white">{row.label}</span>
        </div>
      </td>
      <td className="px-3 py-3 text-right font-mono text-slate-700 dark:text-slate-300">{row.bets}</td>
      <td className="px-3 py-3 text-right font-mono text-slate-700 dark:text-slate-300">
        {row.wins}-{row.losses}-{row.pushes}
      </td>
      <td className="px-3 py-3 text-right font-mono text-slate-700 dark:text-slate-300">
        {row.win_pct != null ? fmtPercent(row.win_pct, 1) : '—'}
      </td>
      <td className="px-3 py-3 text-right font-mono text-slate-700 dark:text-slate-300">
        {fmtUsd(row.staked)}
      </td>
      <td className={`px-3 py-3 text-right font-mono font-bold ${pnlClass}`}>
        {fmtSignedUsd(row.net_pnl)}
      </td>
      <td className={`px-3 py-3 text-right font-mono font-bold ${pnlClass}`}>
        {fmtSigned(row.roi_pct, 2)}%
      </td>
      <td className={`px-4 py-3 text-right font-mono font-semibold sm:px-5 ${clvClass}`}>
        {row.avg_clv_pts != null ? `${fmtSigned(row.avg_clv_pts, 2)} pts` : '—'}
      </td>
    </tr>
  );
}

function FilterGroup({
  ariaLabel,
  value,
  onChange,
  options,
}: {
  ariaLabel: string;
  value: string;
  onChange: (next: string) => void;
  options: Array<{ value: string; label: string }>;
}) {
  return (
    <div
      role="group"
      aria-label={ariaLabel}
      className="inline-flex flex-wrap rounded-lg border border-slate-200 bg-slate-100 p-0.5 dark:border-slate-700 dark:bg-slate-800"
    >
      {options.map((opt) => (
        <button
          key={opt.value}
          type="button"
          onClick={() => onChange(opt.value)}
          className={`cursor-pointer rounded-md px-2 py-1 text-[11px] font-semibold transition ${
            value === opt.value
              ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
              : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
          }`}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}

function LedgerTableRow({ bet }: { bet: ShadowBet }) {
  const scoreText =
    bet.away_score != null && bet.home_score != null ? `${bet.away_score}–${bet.home_score}` : '—';
  const clvClass =
    bet.clv_pts != null && bet.clv_pts > 0
      ? 'text-emerald-600 dark:text-emerald-400'
      : bet.clv_pts != null && bet.clv_pts < 0
      ? 'text-rose-600 dark:text-rose-400'
      : 'text-slate-400';
  const pnlClass =
    bet.pnl_usd != null && bet.pnl_usd > 0.005
      ? 'text-emerald-600 dark:text-emerald-400'
      : bet.pnl_usd != null && bet.pnl_usd < -0.005
      ? 'text-rose-600 dark:text-rose-400'
      : 'text-slate-500 dark:text-slate-400';

  return (
    <tr className="tabular-nums transition hover:bg-slate-50/80 dark:hover:bg-slate-800/40">
      <td className="whitespace-nowrap px-4 py-3 text-[11px] text-slate-500 dark:text-slate-400">
        {fmtUtcTimestamp(bet.locked_at_utc)}
      </td>
      <td className="px-3 py-3">
        <div className="flex items-center gap-1.5 font-semibold text-slate-900 dark:text-white">
          <TeamBadge name={bet.away_name} abbrev={bet.away_abbrev} logo={bet.away_logo} size="xs" />
          <span className="truncate">{bet.away_abbrev || bet.away_name}</span>
          <span className="text-slate-400">@</span>
          <TeamBadge name={bet.home_name} abbrev={bet.home_abbrev} logo={bet.home_logo} size="xs" />
          <span className="truncate">{bet.home_abbrev || bet.home_name}</span>
        </div>
        {bet.book && <p className="mt-0.5 text-[10px] text-slate-400">{bet.book}</p>}
      </td>
      <td className="whitespace-nowrap px-3 py-3">
        <div className="flex items-center gap-1">
          <span className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${divisionBadgeClasses(bet.gender)}`}>
            {bet.gender}
          </span>
          <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
            {fmtMarketTypeLabel(bet.market_type)}
          </span>
          <span className="text-[10px] uppercase text-slate-400">{bet.timing}</span>
        </div>
      </td>
      <td className="px-3 py-3">
        <p className="font-bold text-slate-900 dark:text-white">{bet.selection}</p>
        <p className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
          {fmtAmericanOdds(bet.locked_odds)}
          {bet.ev_pct != null ? ` · EV ${fmtSigned(bet.ev_pct, 1)}%` : ''}
        </p>
      </td>
      <td className="whitespace-nowrap px-3 py-3 text-right font-mono">
        <span className="text-slate-700 dark:text-slate-300">
          {fmtLineValue(bet.locked_line, bet.market_type, bet.locked_odds)}
        </span>
        <span className="mx-1 text-slate-400">/</span>
        <span className="text-slate-500 dark:text-slate-400">
          {bet.closing_line != null
            ? fmtLineValue(bet.closing_line, bet.market_type, bet.closing_line)
            : '—'}
        </span>
      </td>
      <td className={`whitespace-nowrap px-3 py-3 text-right font-mono font-semibold ${clvClass}`}>
        {bet.clv_pts != null ? `${fmtSigned(bet.clv_pts, 2)} pts` : '—'}
      </td>
      <td className="whitespace-nowrap px-3 py-3 text-right font-mono font-semibold text-slate-800 dark:text-slate-200">
        {fmtUsd(bet.stake_usd)}
      </td>
      <td className="whitespace-nowrap px-3 py-3 text-center font-mono text-slate-700 dark:text-slate-300">
        {scoreText}
      </td>
      <td className="whitespace-nowrap px-3 py-3 text-right">
        <div className="flex flex-col items-end gap-0.5">
          <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${statusPillClasses(bet.status)}`}>
            {statusLabel(bet.status)}
          </span>
          <span className={`font-mono text-[11px] font-bold ${pnlClass}`}>
            {bet.pnl_usd != null ? fmtSignedUsd(bet.pnl_usd) : `To win ${fmtUsd(bet.to_win_usd)}`}
          </span>
        </div>
      </td>
      <td className="whitespace-nowrap px-4 py-3 text-right font-mono font-semibold text-slate-800 dark:text-slate-200">
        {bet.equity_after != null ? fmtUsd(bet.equity_after) : '—'}
      </td>
    </tr>
  );
}

function LedgerMobileCard({ bet }: { bet: ShadowBet }) {
  const scoreText =
    bet.away_score != null && bet.home_score != null ? `${bet.away_score}–${bet.home_score}` : null;
  const pnlClass =
    bet.pnl_usd != null && bet.pnl_usd > 0.005
      ? 'text-emerald-600 dark:text-emerald-400'
      : bet.pnl_usd != null && bet.pnl_usd < -0.005
      ? 'text-rose-600 dark:text-rose-400'
      : 'text-slate-600 dark:text-slate-300';
  const clvClass =
    bet.clv_pts != null && bet.clv_pts > 0
      ? 'text-emerald-600 dark:text-emerald-400'
      : bet.clv_pts != null && bet.clv_pts < 0
      ? 'text-rose-600 dark:text-rose-400'
      : 'text-slate-500';

  return (
    <div className="space-y-2.5 p-4">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1">
            <span className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${divisionBadgeClasses(bet.gender)}`}>
              {bet.gender}
            </span>
            <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
              {fmtMarketTypeLabel(bet.market_type)}
            </span>
            <span className="text-[10px] uppercase text-slate-400">{bet.timing}</span>
            {bet.book && <span className="text-[10px] text-slate-400">· {bet.book}</span>}
          </div>
          <p className="mt-1 text-sm font-extrabold text-slate-900 dark:text-white">{bet.selection}</p>
          <p className="text-xs text-slate-600 dark:text-slate-300">
            {bet.away_name} @ {bet.home_name}
            {scoreText ? ` (${scoreText})` : ''}
          </p>
        </div>

        <div className="shrink-0 text-right">
          <span className={`inline-block rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${statusPillClasses(bet.status)}`}>
            {statusLabel(bet.status)}
          </span>
          <p className={`tabular-nums mt-1 font-mono text-xs font-extrabold ${pnlClass}`}>
            {bet.pnl_usd != null ? fmtSignedUsd(bet.pnl_usd) : `To win ${fmtUsd(bet.to_win_usd)}`}
          </p>
        </div>
      </div>

      <div className="tabular-nums grid grid-cols-4 gap-2 rounded-lg bg-slate-50 px-2.5 py-2 text-[11px] dark:bg-slate-800/60">
        <div>
          <p className="text-[9px] uppercase text-slate-400">Lock / Close</p>
          <p className="font-mono font-semibold text-slate-800 dark:text-slate-200">
            {fmtLineValue(bet.locked_line, bet.market_type, bet.locked_odds)} /{' '}
            {bet.closing_line != null ? fmtLineValue(bet.closing_line, bet.market_type, bet.closing_line) : '—'}
          </p>
        </div>
        <div>
          <p className="text-[9px] uppercase text-slate-400">CLV</p>
          <p className={`font-mono font-semibold ${clvClass}`}>
            {bet.clv_pts != null ? `${fmtSigned(bet.clv_pts, 2)}` : '—'}
          </p>
        </div>
        <div>
          <p className="text-[9px] uppercase text-slate-400">Stake</p>
          <p className="font-mono font-semibold text-slate-800 dark:text-slate-200">{fmtUsd(bet.stake_usd)}</p>
        </div>
        <div className="text-right">
          <p className="text-[9px] uppercase text-slate-400">Equity</p>
          <p className="font-mono font-semibold text-slate-800 dark:text-slate-200">
            {bet.equity_after != null ? fmtUsd(bet.equity_after) : '—'}
          </p>
        </div>
      </div>

      <p className="tabular-nums text-[10px] text-slate-400">
        Locked {fmtUtcTimestamp(bet.locked_at_utc)} · Odds {fmtAmericanOdds(bet.locked_odds)}
      </p>
    </div>
  );
}
