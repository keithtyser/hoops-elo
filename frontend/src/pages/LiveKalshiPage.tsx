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
  CheckCircle2,
  Clock,
  Layers,
  Lock,
  Search,
  ShieldCheck,
  Target,
  TrendingDown,
  TrendingUp,
  Wallet,
  X,
} from 'lucide-react';
import { api } from '../api';
import { useApp } from '../context/AppContext';
import type {
  LiveKalshiBet,
  LiveKalshiMode,
  LiveKalshiPortfolio,
  ShadowBetStatus,
  ShadowEquityPoint,
  ShadowMarketStats,
  ShadowMarketType,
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

type SettledStatusFilter = 'all' | 'win' | 'loss' | 'push';
type DivisionFilter = 'all' | 'M' | 'W';

interface CanonicalMarketSpec {
  key: string;
  gender: 'M' | 'W';
  marketType: ShadowMarketType;
  label: string;
}

const CANONICAL_MARKETS: CanonicalMarketSpec[] = [
  { key: 'M_spread', gender: 'M', marketType: 'spread', label: 'Men Spread' },
  { key: 'M_total', gender: 'M', marketType: 'total', label: 'Men Total' },
  { key: 'M_ml', gender: 'M', marketType: 'moneyline', label: 'Men ML' },
  { key: 'W_spread', gender: 'W', marketType: 'spread', label: 'Women Spread' },
  { key: 'W_total', gender: 'W', marketType: 'total', label: 'Women Total' },
  { key: 'W_ml', gender: 'W', marketType: 'moneyline', label: 'Women ML' },
];

function normalizeMarketBucket(row: ShadowMarketStats): string {
  const key = (row.market_key || '').toLowerCase();
  const label = (row.label || '').toLowerCase();
  const gender = row.gender === 'W' ? 'W' : 'M';
  if (key.includes('spread') || label.includes('spread')) return `${gender}_spread`;
  if (key.includes('total') || label.includes('total')) return `${gender}_total`;
  if (key.includes('moneyline') || key.includes('_ml') || key.endsWith('ml') || label.includes('ml') || label.includes('moneyline')) {
    return `${gender}_ml`;
  }
  return row.market_key || `${gender}_${label}`;
}

function buildCanonicalMarketRows(rawRows: ShadowMarketStats[]): ShadowMarketStats[] {
  const buckets = new Map<string, ShadowMarketStats[]>();
  for (const row of rawRows) {
    const bucket = normalizeMarketBucket(row);
    const list = buckets.get(bucket);
    if (list) list.push(row);
    else buckets.set(bucket, [row]);
  }

  const mergeRows = (spec: CanonicalMarketSpec, rows: ShadowMarketStats[]): ShadowMarketStats => {
    if (rows.length === 0) {
      return {
        market_key: spec.key,
        label: spec.label,
        gender: spec.gender,
        bets: 0,
        wins: 0,
        losses: 0,
        pushes: 0,
        win_pct: null,
        staked: 0,
        net_pnl: 0,
        roi_pct: 0,
        avg_clv_pts: null,
      };
    }
    if (rows.length === 1) {
      return { ...rows[0], market_key: spec.key, label: spec.label, gender: spec.gender };
    }
    let bets = 0;
    let wins = 0;
    let losses = 0;
    let pushes = 0;
    let staked = 0;
    let netPnl = 0;
    let clvWeightedSum = 0;
    let clvWeight = 0;
    for (const r of rows) {
      bets += r.bets;
      wins += r.wins;
      losses += r.losses;
      pushes += r.pushes;
      staked += r.staked;
      netPnl += r.net_pnl;
      if (r.avg_clv_pts != null && r.bets > 0) {
        clvWeightedSum += r.avg_clv_pts * r.bets;
        clvWeight += r.bets;
      }
    }
    const decided = wins + losses;
    return {
      market_key: spec.key,
      label: spec.label,
      gender: spec.gender,
      bets,
      wins,
      losses,
      pushes,
      win_pct: decided > 0 ? wins / decided : null,
      staked,
      net_pnl: netPnl,
      roi_pct: staked > 0 ? (netPnl / staked) * 100 : 0,
      avg_clv_pts: clvWeight > 0 ? clvWeightedSum / clvWeight : null,
    };
  };

  const result = CANONICAL_MARKETS.map((spec) => {
    const matched = buckets.get(spec.key) || [];
    buckets.delete(spec.key);
    return mergeRows(spec, matched);
  });

  // Preserve any extra non-canonical market rows if ever exported.
  for (const rows of buckets.values()) {
    for (const extra of rows) {
      result.push(extra);
    }
  }
  return result;
}

function modeBadgeStyle(mode: LiveKalshiMode): {
  label: string;
  className: string;
  dotClass: string;
  pulse: boolean;
} {
  if (mode === 'live') {
    return {
      label: 'LIVE TRADING',
      className:
        'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200 dark:bg-emerald-500/15 dark:text-emerald-300 dark:ring-emerald-500/30',
      dotClass: 'bg-emerald-500',
      pulse: true,
    };
  }
  if (mode === 'dry_run') {
    return {
      label: 'DRY RUN',
      className:
        'bg-blue-50 text-blue-700 ring-1 ring-blue-200 dark:bg-blue-500/15 dark:text-blue-300 dark:ring-blue-500/30',
      dotClass: 'bg-blue-500',
      pulse: false,
    };
  }
  if (mode === 'read_only') {
    return {
      label: 'READ ONLY',
      className:
        'bg-slate-100 text-slate-700 ring-1 ring-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:ring-slate-700',
      dotClass: 'bg-slate-500',
      pulse: false,
    };
  }
  return {
    label: 'STANDBY',
    className:
      'bg-amber-50 text-amber-800 ring-1 ring-amber-200 dark:bg-amber-500/15 dark:text-amber-300 dark:ring-amber-500/30',
    dotClass: 'bg-amber-500',
    pulse: false,
  };
}

function divisionBadgeClasses(gender: 'M' | 'W'): string {
  return gender === 'M'
    ? 'bg-blue-50 text-blue-700 ring-1 ring-blue-200/80 dark:bg-blue-500/15 dark:text-blue-300 dark:ring-blue-500/30'
    : 'bg-orange-50 text-orange-700 ring-1 ring-orange-200/80 dark:bg-orange-500/15 dark:text-orange-300 dark:ring-orange-500/30';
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
  return 'Open';
}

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

function fmtCents(cents: number | null | undefined): string {
  if (cents === null || cents === undefined || Number.isNaN(cents)) return '—';
  return Number.isInteger(cents) ? `${cents}¢` : `${cents.toFixed(1)}¢`;
}

function fmtContractsAndFill(contracts: number | null | undefined, cents: number | null | undefined): string {
  if (contracts == null && cents == null) return '—';
  if (contracts != null && cents != null) {
    return `${contracts} @ ${fmtCents(cents)}`;
  }
  if (contracts != null) return `${contracts} contracts`;
  return fmtCents(cents);
}

function SideBadge({ side }: { side?: string | null }) {
  if (!side) return null;
  const normalized = side.trim().toUpperCase();
  const isYes = normalized === 'YES';
  return (
    <span
      className={`inline-flex shrink-0 items-center rounded px-1.5 py-0.5 font-mono text-[10px] font-extrabold uppercase tracking-wide ${
        isYes
          ? 'bg-emerald-100 text-emerald-800 ring-1 ring-emerald-200 dark:bg-emerald-500/20 dark:text-emerald-300 dark:ring-emerald-500/30'
          : 'bg-rose-100 text-rose-800 ring-1 ring-rose-200 dark:bg-rose-500/20 dark:text-rose-300 dark:ring-rose-500/30'
      }`}
    >
      {normalized}
    </span>
  );
}

function VerifiedBadge() {
  return (
    <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-teal-50 px-2 py-0.5 text-[10px] font-bold text-teal-700 ring-1 ring-teal-200/80 dark:bg-teal-500/15 dark:text-teal-300 dark:ring-teal-500/30">
      <CheckCircle2 className="h-3 w-3 shrink-0" />
      Kalshi Verified
    </span>
  );
}

function shortOrderId(orderId: string): string {
  const clean = orderId.trim();
  if (clean.length <= 12) return clean;
  return `…${clean.slice(-8)}`;
}

export function LiveKalshiPage() {
  const { theme } = useApp();
  const [data, setData] = useState<LiveKalshiPortfolio | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [curveMode, setCurveMode] = useState<'equity' | 'pnl'>('equity');
  const [statusFilter, setStatusFilter] = useState<SettledStatusFilter>('all');
  const [divisionFilter, setDivisionFilter] = useState<DivisionFilter>('all');
  const [searchQuery, setSearchQuery] = useState('');

  const isDark = theme === 'dark';

  const loadLiveKalshi = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getLiveKalshi();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load live Kalshi portfolio.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadLiveKalshi();
  }, []);

  const settledBets = useMemo(() => {
    const items = [...(data?.settled_bets || [])];
    return items.sort((a, b) => {
      const ta = new Date(a.settled_at_utc || a.locked_at_utc || a.date || 0).getTime();
      const tb = new Date(b.settled_at_utc || b.locked_at_utc || b.date || 0).getTime();
      if (tb !== ta) return tb - ta;
      return String(b.bet_id).localeCompare(String(a.bet_id));
    });
  }, [data?.settled_bets]);

  const filteredSettled = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return settledBets.filter((bet) => {
      if (statusFilter !== 'all' && bet.status !== statusFilter) return false;
      if (divisionFilter !== 'all' && bet.gender !== divisionFilter) return false;
      if (q) {
        const haystack = [
          bet.away_name,
          bet.away_abbrev,
          bet.home_name,
          bet.home_abbrev,
          bet.selection,
          bet.market_label,
          bet.ticker || '',
          bet.order_id || '',
        ]
          .join(' ')
          .toLowerCase();
        if (!haystack.includes(q)) return false;
      }
      return true;
    });
  }, [settledBets, statusFilter, divisionFilter, searchQuery]);

  const marketRows = useMemo(
    () => buildCanonicalMarketRows(data?.by_market || []),
    [data?.by_market]
  );

  const equityData = useMemo(() => {
    if (!data) return [] as Array<ShadowEquityPoint & { shortDate: string }>;
    const raw = data.equity_curve || [];
    const baseline = data.starting_bankroll || 101.82;
    if (raw.length === 1 && Math.abs(raw[0].equity - baseline) > 0.005) {
      const startPt: ShadowEquityPoint & { shortDate: string } = {
        date: data.inception_date || raw[0].date,
        equity: baseline,
        cumulative_pnl: 0,
        daily_pnl: 0,
        bets_settled: 0,
        cumulative_clv_pts: 0,
        shortDate: 'Start',
      };
      return [startPt, { ...raw[0], shortDate: fmtDateShort(raw[0].date) }];
    }
    return raw.map((pt) => ({ ...pt, shortDate: fmtDateShort(pt.date) }));
  }, [data]);

  if (loading) {
    return <LoadingSpinner label="Syncing live Kalshi portfolio..." />;
  }
  if (error) {
    return <ErrorBanner message={error} onRetry={() => void loadLiveKalshi()} />;
  }
  if (!data) {
    return (
      <EmptyState
        icon={<Wallet className="h-5 w-5" />}
        title="Live Kalshi portfolio unavailable"
        description="Real-money basketball positions and balance sync will appear here once online."
      />
    );
  }

  const s = data.summary;
  const acct = data.account;
  const modeMeta = modeBadgeStyle(data.mode || 'standby');
  const startingBankroll = data.starting_bankroll ?? 101.82;
  const basketballEquity = acct?.basketball_equity_usd ?? s.current_equity ?? startingBankroll;
  const cashAvailable = acct?.basketball_cash_available_usd ?? s.cash_available ?? startingBankroll;
  const openExposure = acct?.open_exposure_usd ?? s.open_exposure ?? 0;
  const totalFeesPaid = acct?.total_fees_paid_usd ?? s.total_fees_paid_usd ?? 0;
  const totalContractsFilled = acct?.total_contracts_filled ?? s.total_contracts_filled ?? 0;
  const ignoredNonBasketball = acct?.non_basketball_positions_ignored ?? 0;
  const syncedAt = acct?.api_synced_at || data.updated_at;
  const sizingMethod = data.sizing_policy?.method || '1.00x Simultaneous Kelly · IOC Limit Orders';

  const netPnlPositive = s.net_pnl > 0.005;
  const netPnlNegative = s.net_pnl < -0.005;
  const deployedPct =
    basketballEquity > 0 ? Math.min(100, Math.max(0, (openExposure / basketballEquity) * 100)) : 0;

  const activeBets = data.active_bets || [];
  const gridColor = isDark ? '#1e293b' : '#e2e8f0';
  const axisColor = isDark ? '#94a3b8' : '#64748b';
  const chartColor = netPnlNegative ? '#f43f5e' : '#10b981';
  const refLineValue = curveMode === 'equity' ? startingBankroll : 0;

  const statusCounts: Record<SettledStatusFilter, number> = {
    all: settledBets.length,
    win: settledBets.filter((b) => b.status === 'win').length,
    loss: settledBets.filter((b) => b.status === 'loss').length,
    push: settledBets.filter((b) => b.status === 'push').length,
  };
  const hasActiveFilters = statusFilter !== 'all' || divisionFilter !== 'all' || searchQuery.trim().length > 0;

  return (
    <div className="space-y-5">
      {/* Live Status Banner */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-6 dark:border-slate-800 dark:bg-[#111827]">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-900 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-white dark:bg-slate-800 dark:text-slate-100 dark:ring-1 dark:ring-slate-700">
                REAL MONEY · KALSHI CFTC EXCHANGE
              </span>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider ${modeMeta.className}`}
              >
                <span className="relative flex h-2 w-2" aria-hidden="true">
                  {modeMeta.pulse && (
                    <span
                      className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-75 ${modeMeta.dotClass}`}
                    />
                  )}
                  <span className={`relative inline-flex h-2 w-2 rounded-full ${modeMeta.dotClass}`} />
                </span>
                {modeMeta.label}
              </span>
              <span className="tabular-nums text-xs font-medium text-slate-500 dark:text-slate-400">
                {syncedAt
                  ? `Synced ${fmtUpdatedRelative(syncedAt)} (${fmtUtcTimestamp(syncedAt)})`
                  : 'Awaiting first API sync'}
              </span>
            </div>

            <div className="flex flex-wrap items-baseline gap-3">
              <h1 className="tabular-nums font-mono text-3xl font-extrabold tracking-tight text-slate-900 sm:text-4xl dark:text-white">
                {fmtUsd(basketballEquity)}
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

            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              <span className="inline-flex items-center gap-1 rounded-md bg-slate-50 px-2 py-0.5 font-semibold text-slate-700 ring-1 ring-slate-200 dark:bg-slate-800/80 dark:text-slate-200 dark:ring-slate-700">
                <ShieldCheck className="h-3 w-3 text-emerald-500" />
                {sizingMethod}
              </span>
              <span className="inline-flex items-center gap-1 rounded-md bg-teal-50 px-2 py-0.5 font-semibold text-teal-800 ring-1 ring-teal-200/80 dark:bg-teal-500/15 dark:text-teal-300 dark:ring-teal-500/30">
                <Lock className="h-3 w-3" />
                Non-basketball Kalshi positions isolated &amp; ignored
                {ignoredNonBasketball > 0 ? ` (${ignoredNonBasketball})` : ''}
              </span>
              {data.inception_date && (
                <span className="text-slate-500 dark:text-slate-400">
                  Live since {fmtDateShort(data.inception_date)}
                </span>
              )}
            </div>
          </div>

          {/* Cash vs Exposure Card */}
          <div className="w-full space-y-3 rounded-xl border border-slate-200/80 bg-slate-50/80 p-3.5 lg:w-[340px] dark:border-slate-800 dark:bg-slate-900/60">
            <div className="tabular-nums flex items-center justify-between text-xs">
              <div>
                <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Cash Available
                </p>
                <p className="font-mono text-base font-bold text-slate-900 dark:text-white">
                  {fmtUsd(cashAvailable)}
                </p>
              </div>
              <div className="text-right">
                <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Open Exposure ({activeBets.length || s.pending_bets})
                </p>
                <p className="font-mono text-base font-bold text-emerald-600 dark:text-emerald-400">
                  {fmtUsd(openExposure)}
                </p>
              </div>
            </div>

            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
              <div
                className="h-full rounded-full bg-emerald-500 transition-all duration-300"
                style={{ width: `${deployedPct}%` }}
                aria-label={`${deployedPct.toFixed(1)}% of basketball equity deployed`}
              />
            </div>

            <div className="tabular-nums flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
              <span>{deployedPct.toFixed(1)}% deployed</span>
              <span>Start {fmtUsd(startingBankroll)}</span>
            </div>
          </div>
        </div>
      </section>

      {/* Top KPI Strip */}
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <LiveKpi
          label="Basketball Equity"
          value={fmtUsd(basketballEquity)}
          sublabel={`Start ${fmtUsd(startingBankroll)}`}
          tone="default"
        />
        <LiveKpi
          label="Net Realized P&L"
          value={fmtSignedUsd(s.net_pnl)}
          sublabel={`${fmtSigned(s.roi_on_bankroll_pct, 2)}% ROI on bankroll`}
          tone={netPnlPositive ? 'emerald' : netPnlNegative ? 'rose' : 'default'}
        />
        <LiveKpi
          label="Cash vs Exposure"
          value={fmtUsd(cashAvailable)}
          sublabel={`Open ${fmtUsd(openExposure)} (${activeBets.length || s.pending_bets})`}
          tone="blue"
        />
        <LiveKpi
          label="Win Rate & Record"
          value={`${s.wins}-${s.losses}-${s.pushes}`}
          sublabel={s.win_pct != null ? `${fmtPercent(s.win_pct, 1)} win rate` : `${s.settled_bets} settled`}
          tone="default"
        />
        <LiveKpi
          label="Avg CLV"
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
        <LiveKpi
          label="Kalshi Taker Fees"
          value={fmtUsd(totalFeesPaid)}
          sublabel={
            s.fill_rate_pct != null
              ? `${totalContractsFilled.toLocaleString('en-US')} contracts · ${s.fill_rate_pct.toFixed(1)}% fill`
              : `${totalContractsFilled.toLocaleString('en-US')} filled contracts`
          }
          tone="default"
        />
      </section>

      {/* Live Bankroll Equity Curve */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
        <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
              <Activity className="h-4 w-4 text-emerald-500" />
              {curveMode === 'equity' ? 'Live Bankroll Equity Curve' : 'Cumulative Realized P&L'}
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {curveMode === 'equity'
                ? `Daily settled basketball equity vs ${fmtUsd(startingBankroll)} starting bankroll.`
                : 'Cumulative net realized P&L on Kalshi after fees.'}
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
              Baseline initialized at {fmtUsd(startingBankroll)}
            </p>
            <p className="mt-1 max-w-md text-xs text-slate-500 dark:text-slate-400">
              {activeBets.length > 0
                ? `${activeBets.length} filled Kalshi ${activeBets.length === 1 ? 'position is' : 'positions are'} open right now (${fmtUsd(openExposure)} exposure). The equity curve plots automatically after the first settlement.`
                : 'Real-money equity trajectory plots automatically once the first filled Kalshi basketball contract settles.'}
            </p>
          </div>
        ) : (
          <div className="h-[270px] w-full sm:h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={equityData} margin={{ top: 12, right: 16, left: 0, bottom: 4 }}>
                <defs>
                  <linearGradient id="liveKalshiEquityFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor={chartColor} stopOpacity={0.28} />
                    <stop offset="95%" stopColor={chartColor} stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke={gridColor} strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="shortDate" tick={{ fill: axisColor, fontSize: 11 }} />
                <YAxis
                  domain={['auto', 'auto']}
                  width={60}
                  tickFormatter={(v) =>
                    curveMode === 'equity' ? `$${Number(v).toFixed(0)}` : fmtSignedUsd(Number(v), 0)
                  }
                  tick={{ fill: axisColor, fontSize: 11 }}
                />
                <Tooltip content={<LiveEquityTooltip mode={curveMode} isDark={isDark} />} />
                <ReferenceLine
                  y={refLineValue}
                  stroke={isDark ? '#64748b' : '#94a3b8'}
                  strokeDasharray="4 4"
                  label={{
                    value: curveMode === 'equity' ? `${fmtUsd(startingBankroll)} Start` : '$0',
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
                  fill="url(#liveKalshiEquityFill)"
                  activeDot={{ r: 5, strokeWidth: 2, stroke: isDark ? '#0f172a' : '#ffffff' }}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>

      {/* Active Filled Kalshi Positions */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="flex items-center gap-2 text-base font-extrabold tracking-tight text-slate-900 dark:text-white">
              <Clock className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
              Active Filled Kalshi Positions
              <span className="tabular-nums rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-bold text-emerald-700 dark:bg-emerald-500/20 dark:text-emerald-300">
                {activeBets.length}
              </span>
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Live filled IOC limit orders reconciled strictly against basketball contracts on Kalshi.
            </p>
          </div>
          {activeBets.length > 0 && (
            <span className="tabular-nums rounded-lg bg-white px-3 py-1 font-mono text-xs font-bold text-slate-700 ring-1 ring-slate-200 dark:bg-[#111827] dark:text-slate-200 dark:ring-slate-800">
              Total Outlay: {fmtUsd(openExposure)}
            </span>
          )}
        </div>

        {activeBets.length === 0 ? (
          <EmptyState
            icon={<Target className="h-5 w-5" />}
            title="No open Kalshi basketball positions"
            description="Filled IOC limit orders appear here automatically with ticker, contract count, fill price, and verification badge."
          />
        ) : (
          <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3">
            {activeBets.map((bet) => (
              <ActiveKalshiCard key={bet.bet_id} bet={bet} />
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
              Real-money Kalshi results across Men&apos;s and Women&apos;s spreads, totals, and moneylines.
            </p>
          </div>
        </div>

        <div className="hidden overflow-x-auto md:block">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-100 bg-slate-50/70 text-[10px] font-bold uppercase tracking-wider text-slate-500 dark:border-slate-800 dark:bg-slate-900/40 dark:text-slate-400">
                <th className="px-4 py-2.5 sm:px-5">Market</th>
                <th className="px-3 py-2.5 text-right">Bets</th>
                <th className="px-3 py-2.5 text-right">Record</th>
                <th className="px-3 py-2.5 text-right">Win %</th>
                <th className="px-3 py-2.5 text-right">Staked</th>
                <th className="px-3 py-2.5 text-right">Net P&amp;L</th>
                <th className="px-3 py-2.5 text-right">ROI %</th>
                <th className="px-4 py-2.5 text-right sm:px-5">Avg CLV</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {marketRows.map((row) => {
                const pnlClass =
                  row.net_pnl > 0.005
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : row.net_pnl < -0.005
                    ? 'text-rose-600 dark:text-rose-400'
                    : 'text-slate-600 dark:text-slate-300';
                const clvClass =
                  row.avg_clv_pts != null && row.avg_clv_pts > 0
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : row.avg_clv_pts != null && row.avg_clv_pts < 0
                    ? 'text-rose-600 dark:text-rose-400'
                    : 'text-slate-500 dark:text-slate-400';
                return (
                  <tr
                    key={row.market_key}
                    className="tabular-nums transition hover:bg-slate-50/80 dark:hover:bg-slate-800/40"
                  >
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
                      {row.staked > 0 ? `${fmtSigned(row.roi_pct, 2)}%` : '—'}
                    </td>
                    <td className={`px-4 py-3 text-right font-mono font-semibold sm:px-5 ${clvClass}`}>
                      {row.avg_clv_pts != null ? `${fmtSigned(row.avg_clv_pts, 2)} pts` : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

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
                    {row.staked > 0 ? `${fmtSigned(row.roi_pct, 1)}%` : '—'}
                  </p>
                </div>
                <div className="text-right">
                  <p className="text-[10px] text-slate-400">CLV</p>
                  <p className="font-mono font-semibold text-slate-800 dark:text-slate-200">
                    {row.avg_clv_pts != null ? `${fmtSigned(row.avg_clv_pts, 2)}` : '—'}
                  </p>
                </div>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Settled Real-Money Ledger */}
      <section className="rounded-2xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-[#111827]">
        <div className="space-y-3 border-b border-slate-100 p-4 sm:p-5 dark:border-slate-800">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
                <Lock className="h-4 w-4 text-slate-500 dark:text-slate-400" />
                Settled Real-Money Ledger
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Actual Kalshi settlement P&amp;L, filled contracts, fill price, taker fees, and final score.
              </p>
            </div>
            <span className="tabular-nums text-[11px] font-semibold text-slate-500 dark:text-slate-400">
              Showing {filteredSettled.length} of {settledBets.length}{' '}
              {settledBets.length === 1 ? 'bet' : 'bets'}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <FilterGroup
              ariaLabel="Filter settled bets by status"
              value={statusFilter}
              onChange={(v) => setStatusFilter(v as SettledStatusFilter)}
              options={[
                { value: 'all', label: `All (${statusCounts.all})` },
                { value: 'win', label: `Won (${statusCounts.win})` },
                { value: 'loss', label: `Lost (${statusCounts.loss})` },
                { value: 'push', label: `Push (${statusCounts.push})` },
              ]}
            />
            <FilterGroup
              ariaLabel="Filter settled bets by division"
              value={divisionFilter}
              onChange={(v) => setDivisionFilter(v as DivisionFilter)}
              options={[
                { value: 'all', label: 'All Div' },
                { value: 'M', label: 'Men (M)' },
                { value: 'W', label: 'Women (W)' },
              ]}
            />
            <div className="relative min-w-[180px] flex-1 sm:max-w-xs">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search team, ticker, order…"
                className="w-full rounded-lg border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-7 text-xs text-slate-900 placeholder:text-slate-400 focus:border-emerald-500 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800/80 dark:text-slate-100 dark:focus:border-emerald-400 dark:focus:bg-slate-900"
              />
              {searchQuery && (
                <button
                  type="button"
                  onClick={() => setSearchQuery('')}
                  aria-label="Clear search"
                  className="absolute right-2 top-1/2 -translate-y-1/2 cursor-pointer text-slate-400 hover:text-slate-600 dark:hover:text-slate-200"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
            {hasActiveFilters && (
              <button
                type="button"
                onClick={() => {
                  setStatusFilter('all');
                  setDivisionFilter('all');
                  setSearchQuery('');
                }}
                className="cursor-pointer rounded-lg px-2 py-1 text-[11px] font-semibold text-orange-600 transition hover:bg-orange-50 dark:text-orange-400 dark:hover:bg-orange-500/10"
              >
                Reset
              </button>
            )}
          </div>
        </div>

        {filteredSettled.length === 0 ? (
          <div className="px-4 py-12 text-center">
            <p className="text-sm font-semibold text-slate-700 dark:text-slate-200">
              {settledBets.length === 0 ? 'No settled trades yet' : 'No settled trades match your filters'}
            </p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              {settledBets.length === 0
                ? 'Graded real-money Kalshi contracts will appear here automatically once games go final.'
                : 'Try clearing the search query or broadening status and division filters.'}
            </p>
          </div>
        ) : (
          <>
            <div className="hidden overflow-x-auto lg:block">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-100 bg-slate-50/70 text-[10px] font-bold uppercase tracking-wider text-slate-500 dark:border-slate-800 dark:bg-slate-900/40 dark:text-slate-400">
                    <th className="px-4 py-2.5">Settled (UTC)</th>
                    <th className="px-3 py-2.5">Matchup &amp; Ticker</th>
                    <th className="px-3 py-2.5">Market</th>
                    <th className="px-3 py-2.5">Selection</th>
                    <th className="px-3 py-2.5 text-right">Contracts @ Fill</th>
                    <th className="px-3 py-2.5 text-right">Fee</th>
                    <th className="px-3 py-2.5 text-right">Outlay</th>
                    <th className="px-3 py-2.5 text-right">CLV</th>
                    <th className="px-3 py-2.5 text-center">Score</th>
                    <th className="px-3 py-2.5 text-right">Status / P&amp;L</th>
                    <th className="px-4 py-2.5 text-right">Equity</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {filteredSettled.map((bet) => (
                    <SettledTableRow key={bet.bet_id} bet={bet} />
                  ))}
                </tbody>
              </table>
            </div>

            <div className="divide-y divide-slate-100 lg:hidden dark:divide-slate-800">
              {filteredSettled.map((bet) => (
                <SettledMobileCard key={bet.bet_id} bet={bet} />
              ))}
            </div>
          </>
        )}
      </section>
    </div>
  );
}

function LiveKpi({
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

function LiveEquityTooltip({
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
        isDark ? 'border-slate-700 bg-slate-900 text-slate-100' : 'border-slate-200 bg-white text-slate-900'
      }`}
    >
      <p className="mb-1.5 font-bold">{fmtDateShort(pt.date)}</p>
      <div className="tabular-nums space-y-1">
        <div className="flex items-center justify-between gap-4">
          <span className="text-slate-500 dark:text-slate-400">Equity</span>
          <span className="font-mono font-bold">{fmtUsd(pt.equity)}</span>
        </div>
        <div className="flex items-center justify-between gap-4">
          <span className="text-slate-500 dark:text-slate-400">{mode === 'pnl' ? 'Cum. PnL' : 'Total PnL'}</span>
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

function ActiveKalshiCard({ bet }: { bet: LiveKalshiBet }) {
  const clvClass =
    bet.clv_pts != null && bet.clv_pts > 0
      ? 'text-emerald-600 dark:text-emerald-400'
      : bet.clv_pts != null && bet.clv_pts < 0
      ? 'text-rose-600 dark:text-rose-400'
      : 'text-slate-700 dark:text-slate-300';

  return (
    <article className="flex flex-col justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-xs transition hover:border-emerald-300 dark:border-slate-800 dark:bg-[#111827] dark:hover:border-emerald-500/50">
      <div className="space-y-3">
        {/* Top Meta Pills */}
        <div className="flex flex-wrap items-center justify-between gap-2">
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
          {bet.reconciled_with_kalshi ? (
            <VerifiedBadge />
          ) : (
            <span className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${statusPillClasses(bet.status)}`}>
              {statusLabel(bet.status)}
            </span>
          )}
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
          <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
            <span className="tabular-nums">Tipoff {fmtTipoff(bet.tipoff_utc, bet.date)}</span>
            {bet.ticker && (
              <span className="max-w-full truncate rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                {bet.ticker}
              </span>
            )}
          </div>
        </div>

        {/* Selection + Side + Fill Highlight */}
        <div className="rounded-xl border border-emerald-200/80 bg-emerald-50/60 px-3 py-2.5 dark:border-emerald-500/30 dark:bg-emerald-500/10">
          <div className="flex items-center justify-between gap-2">
            <span className="truncate text-sm font-extrabold text-slate-900 dark:text-white">{bet.selection}</span>
            <div className="flex shrink-0 items-center gap-1.5">
              <SideBadge side={bet.side} />
              <span className="tabular-nums font-mono text-xs font-bold text-slate-700 dark:text-slate-200">
                {bet.contracts_filled != null && bet.avg_fill_cents != null
                  ? fmtContractsAndFill(bet.contracts_filled, bet.avg_fill_cents)
                  : fmtAmericanOdds(bet.locked_odds)}
              </span>
            </div>
          </div>
          <div className="tabular-nums mt-1 flex flex-wrap items-center gap-2 text-[11px]">
            {bet.cover_prob != null && (
              <span className="text-slate-700 dark:text-slate-300">
                Model Prob <strong>{fmtPercent(bet.cover_prob, 1)}</strong>
              </span>
            )}
            {bet.ev_pct != null && (
              <span className="font-bold text-emerald-700 dark:text-emerald-300">
                EV {fmtSigned(bet.ev_pct, 1)}%
              </span>
            )}
            {bet.closing_line != null && (
              <span className="text-slate-600 dark:text-slate-300">
                Close {fmtLineValue(bet.closing_line, bet.market_type, bet.closing_line)}
              </span>
            )}
            {bet.clv_pts != null && (
              <span className={`font-bold ${clvClass}`}>CLV {fmtSigned(bet.clv_pts, 2)} pts</span>
            )}
          </div>
        </div>

        {/* Outlay / Fee / Potential Payout Grid */}
        <div className="tabular-nums grid grid-cols-3 gap-2 text-xs">
          <div className="rounded-lg bg-slate-50 px-2.5 py-2 dark:bg-slate-800/60">
            <p className="text-[10px] font-semibold uppercase text-slate-400">Fee</p>
            <p className="font-mono font-bold text-slate-900 dark:text-white">
              {bet.fee_usd != null ? fmtUsd(bet.fee_usd) : '—'}
            </p>
          </div>
          <div className="rounded-lg bg-slate-50 px-2.5 py-2 dark:bg-slate-800/60">
            <p className="text-[10px] font-semibold uppercase text-slate-400">Total Outlay</p>
            <p className="font-mono font-bold text-slate-900 dark:text-white">{fmtUsd(bet.stake_usd)}</p>
          </div>
          <div className="rounded-lg bg-slate-50 px-2.5 py-2 dark:bg-slate-800/60">
            <p className="text-[10px] font-semibold uppercase text-slate-400">To Win</p>
            <p className="font-mono font-bold text-emerald-600 dark:text-emerald-400">{fmtUsd(bet.to_win_usd)}</p>
          </div>
        </div>
      </div>

      {/* Footer */}
      <div className="tabular-nums flex items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
        <span className="inline-flex items-center gap-1 truncate">
          <Lock className="h-3 w-3 shrink-0" />
          {fmtUtcTimestamp(bet.locked_at_utc)}
        </span>
        {bet.order_id ? (
          <span className="shrink-0 truncate font-mono text-[10px]" title={bet.order_id}>
            Order {shortOrderId(bet.order_id)}
          </span>
        ) : (
          <span className="shrink-0 font-mono font-semibold text-slate-600 dark:text-slate-300">
            {(bet.stake_pct * 100).toFixed(1)}% bankroll
          </span>
        )}
      </div>
    </article>
  );
}

function SettledTableRow({ bet }: { bet: LiveKalshiBet }) {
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
        {fmtUtcTimestamp(bet.settled_at_utc || bet.locked_at_utc)}
      </td>
      <td className="px-3 py-3">
        <div className="flex items-center gap-1.5 font-semibold text-slate-900 dark:text-white">
          <TeamBadge name={bet.away_name} abbrev={bet.away_abbrev} logo={bet.away_logo} size="xs" />
          <span className="truncate">{bet.away_abbrev || bet.away_name}</span>
          <span className="text-slate-400">@</span>
          <TeamBadge name={bet.home_name} abbrev={bet.home_abbrev} logo={bet.home_logo} size="xs" />
          <span className="truncate">{bet.home_abbrev || bet.home_name}</span>
        </div>
        <div className="mt-1 flex flex-wrap items-center gap-1.5">
          <SideBadge side={bet.side} />
          {bet.ticker && (
            <span className="truncate font-mono text-[10px] text-slate-500 dark:text-slate-400">
              {bet.ticker}
            </span>
          )}
          {bet.reconciled_with_kalshi && (
            <CheckCircle2 className="h-3 w-3 shrink-0 text-teal-600 dark:text-teal-400" aria-label="Kalshi verified" />
          )}
        </div>
      </td>
      <td className="whitespace-nowrap px-3 py-3">
        <div className="flex items-center gap-1">
          <span className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${divisionBadgeClasses(bet.gender)}`}>
            {bet.gender}
          </span>
          <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
            {fmtMarketTypeLabel(bet.market_type)}
          </span>
        </div>
      </td>
      <td className="px-3 py-3">
        <p className="font-bold text-slate-900 dark:text-white">{bet.selection}</p>
        <p className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
          {fmtAmericanOdds(bet.locked_odds)}
          {bet.ev_pct != null ? ` · EV ${fmtSigned(bet.ev_pct, 1)}%` : ''}
        </p>
      </td>
      <td className="whitespace-nowrap px-3 py-3 text-right font-mono text-slate-700 dark:text-slate-300">
        {fmtContractsAndFill(bet.contracts_filled, bet.avg_fill_cents)}
      </td>
      <td className="whitespace-nowrap px-3 py-3 text-right font-mono text-slate-600 dark:text-slate-400">
        {bet.fee_usd != null ? fmtUsd(bet.fee_usd) : '—'}
      </td>
      <td className="whitespace-nowrap px-3 py-3 text-right font-mono font-semibold text-slate-800 dark:text-slate-200">
        {fmtUsd(bet.stake_usd)}
      </td>
      <td className={`whitespace-nowrap px-3 py-3 text-right font-mono font-semibold ${clvClass}`}>
        {bet.clv_pts != null ? `${fmtSigned(bet.clv_pts, 2)} pts` : '—'}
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
            {bet.pnl_usd != null ? fmtSignedUsd(bet.pnl_usd) : '—'}
          </span>
        </div>
      </td>
      <td className="whitespace-nowrap px-4 py-3 text-right font-mono font-semibold text-slate-800 dark:text-slate-200">
        {bet.equity_after != null ? fmtUsd(bet.equity_after) : '—'}
      </td>
    </tr>
  );
}

function SettledMobileCard({ bet }: { bet: LiveKalshiBet }) {
  const scoreText =
    bet.away_score != null && bet.home_score != null ? `${bet.away_score}–${bet.home_score}` : null;
  const pnlClass =
    bet.pnl_usd != null && bet.pnl_usd > 0.005
      ? 'text-emerald-600 dark:text-emerald-400'
      : bet.pnl_usd != null && bet.pnl_usd < -0.005
      ? 'text-rose-600 dark:text-rose-400'
      : 'text-slate-600 dark:text-slate-300';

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
            <SideBadge side={bet.side} />
            {bet.reconciled_with_kalshi && <VerifiedBadge />}
          </div>
          <p className="mt-1 text-sm font-extrabold text-slate-900 dark:text-white">{bet.selection}</p>
          <p className="text-xs text-slate-600 dark:text-slate-300">
            {bet.away_name} @ {bet.home_name}
            {scoreText ? ` (${scoreText})` : ''}
          </p>
          {bet.ticker && (
            <p className="mt-0.5 truncate font-mono text-[10px] text-slate-500 dark:text-slate-400">
              {bet.ticker}
            </p>
          )}
        </div>

        <div className="shrink-0 text-right">
          <span className={`inline-block rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${statusPillClasses(bet.status)}`}>
            {statusLabel(bet.status)}
          </span>
          <p className={`tabular-nums mt-1 font-mono text-xs font-extrabold ${pnlClass}`}>
            {bet.pnl_usd != null ? fmtSignedUsd(bet.pnl_usd) : '—'}
          </p>
        </div>
      </div>

      <div className="tabular-nums grid grid-cols-4 gap-2 rounded-lg bg-slate-50 px-2.5 py-2 text-[11px] dark:bg-slate-800/60">
        <div>
          <p className="text-[9px] uppercase text-slate-400">Fill</p>
          <p className="font-mono font-semibold text-slate-800 dark:text-slate-200">
            {fmtContractsAndFill(bet.contracts_filled, bet.avg_fill_cents)}
          </p>
        </div>
        <div>
          <p className="text-[9px] uppercase text-slate-400">Fee</p>
          <p className="font-mono font-semibold text-slate-800 dark:text-slate-200">
            {bet.fee_usd != null ? fmtUsd(bet.fee_usd) : '—'}
          </p>
        </div>
        <div>
          <p className="text-[9px] uppercase text-slate-400">Outlay</p>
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
        Settled {fmtUtcTimestamp(bet.settled_at_utc || bet.locked_at_utc)}
        {bet.clv_pts != null ? ` · CLV ${fmtSigned(bet.clv_pts, 2)} pts` : ''}
      </p>
    </div>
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
