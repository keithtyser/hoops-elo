import { useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { ArrowLeftRight, Bookmark, Check, Info, Search } from 'lucide-react';
import { api } from '../api';
import { useApp } from '../context/AppContext';
import { useAuth } from '../context/AuthContext';
import type { MatchupResponse, MatchupSite, TeamRating } from '../types';
import {
  fmtAmericanOdds,
  fmtDecimalOdds,
  fmtFavoriteSpread,
  fmtNumber,
  fmtPercent,
  fmtSigned,
} from '../utils/format';
import { ErrorBanner, LoadingSpinner } from '../components/EmptyState';
import { TeamBadge } from '../components/TeamBadge';

export function MatchupPage() {
  const { gender, setGender } = useApp();
  const { canSave, saveMatchup, notify } = useAuth();
  const [searchParams] = useSearchParams();

  const [teams, setTeams] = useState<TeamRating[]>([]);
  const [teamsLoading, setTeamsLoading] = useState(true);
  const [teamsError, setTeamsError] = useState<string | null>(null);

  const [teamAId, setTeamAId] = useState<string>('');
  const [teamBId, setTeamBId] = useState<string>('');
  const [site, setSite] = useState<MatchupSite>('neutral');
  const [marketSpreadInput, setMarketSpreadInput] = useState<string>('');
  const [longshotBias, setLongshotBias] = useState<boolean>(false);

  const [result, setResult] = useState<MatchupResponse | null>(null);
  const [calcLoading, setCalcLoading] = useState(false);
  const [calcError, setCalcError] = useState<string | null>(null);
  const [justSaved, setJustSaved] = useState(false);
  const consumedParamsRef = useRef(false);

  // Sync gender if deep-linked from Saved Matchups.
  useEffect(() => {
    const gParam = searchParams.get('g')?.toUpperCase();
    if ((gParam === 'M' || gParam === 'W') && gParam !== gender) {
      setGender(gParam);
    }
    const siteParam = searchParams.get('site');
    if (siteParam === 'home' || siteParam === 'neutral' || siteParam === 'away') {
      setSite(siteParam);
    }
    const mktParam = searchParams.get('mkt');
    if (mktParam !== null) setMarketSpreadInput(mktParam);
    const lsParam = searchParams.get('ls');
    if (lsParam === '1') setLongshotBias(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    let active = true;
    setTeamsLoading(true);
    setTeamsError(null);

    const gParam = searchParams.get('g')?.toUpperCase();
    const waitForTargetGender =
      !consumedParamsRef.current && (gParam === 'M' || gParam === 'W') && gParam !== gender;

    api
      .getRatings(gender)
      .then((res) => {
        if (!active) return;
        const sorted = [...(res.teams || [])].sort((a, b) => a.rank - b.rank);
        setTeams(sorted);

        if (waitForTargetGender) return;

        const paramA = !consumedParamsRef.current ? searchParams.get('a') : null;
        const paramB = !consumedParamsRef.current ? searchParams.get('b') : null;
        consumedParamsRef.current = true;
        const hasA = paramA && sorted.some((t) => t.team_id === paramA);
        const hasB = paramB && sorted.some((t) => t.team_id === paramB);

        if (hasA && hasB && paramA !== paramB) {
          setTeamAId(paramA!);
          setTeamBId(paramB!);
        } else if (hasA && sorted.length >= 2) {
          setTeamAId(paramA!);
          setTeamBId(sorted.find((t) => t.team_id !== paramA)!.team_id);
        } else if (sorted.length >= 2) {
          setTeamAId(sorted[0].team_id);
          setTeamBId(sorted[1].team_id);
        } else {
          setTeamAId('');
          setTeamBId('');
        }
      })
      .catch((err) => {
        if (!active) return;
        setTeamsError(err instanceof Error ? err.message : 'Unable to load teams.');
      })
      .finally(() => {
        if (active) setTeamsLoading(false);
      });

    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gender]);

  const parsedMarket = useMemo(() => {
    if (marketSpreadInput.trim() === '') return null;
    const n = Number(marketSpreadInput);
    if (!Number.isFinite(n) || Math.abs(n) > 80) return null;
    return n;
  }, [marketSpreadInput]);

  const currentRequestKey = useMemo(
    () => JSON.stringify({ gender, teamAId, teamBId, site, parsedMarket, longshotBias }),
    [gender, teamAId, teamBId, site, parsedMarket, longshotBias]
  );
  const [resultKey, setResultKey] = useState<string | null>(null);

  useEffect(() => {
    if (!teamAId || !teamBId || teamAId === teamBId) {
      setResult(null);
      setResultKey(null);
      return;
    }

    let cancelled = false;
    const reqKey = currentRequestKey;
    setJustSaved(false);
    const timer = window.setTimeout(() => {
      setCalcLoading(true);
      setCalcError(null);
      api
        .computeMatchup({
          gender,
          team_a_id: teamAId,
          team_b_id: teamBId,
          site,
          market_spread_a: parsedMarket,
          longshot_bias: longshotBias,
        })
        .then((res) => {
          if (!cancelled) {
            setResult(res);
            setResultKey(reqKey);
          }
        })
        .catch((err) => {
          if (!cancelled) {
            setResult(null);
            setResultKey(null);
            setCalcError(err instanceof Error ? err.message : 'Calculation failed.');
          }
        })
        .finally(() => {
          if (!cancelled) setCalcLoading(false);
        });
    }, 80);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [gender, teamAId, teamBId, site, parsedMarket, longshotBias, currentRequestKey]);

  const isResultCurrent = Boolean(result && !calcLoading && !calcError && resultKey === currentRequestKey);

  const teamAObj = useMemo(() => teams.find((t) => t.team_id === teamAId), [teams, teamAId]);
  const teamBObj = useMemo(() => teams.find((t) => t.team_id === teamBId), [teams, teamBId]);

  const handleSwap = () => {
    const prevA = teamAId;
    setTeamAId(teamBId);
    setTeamBId(prevA);
    if (site === 'home') setSite('away');
    else if (site === 'away') setSite('home');
    if (parsedMarket !== null) setMarketSpreadInput(String(-parsedMarket));
  };

  const handleSave = async () => {
    if (!result || !isResultCurrent) return;
    if (!canSave) {
      notify('Sign in with Google to save matchups to My Board.');
      return;
    }
    await saveMatchup({
      gender: result.gender,
      team_a_id: result.team_a.team_id,
      team_a_name: result.team_a.name,
      team_a_abbrev: result.team_a.abbrev,
      team_b_id: result.team_b.team_id,
      team_b_name: result.team_b.name,
      team_b_abbrev: result.team_b.abbrev,
      site: result.site,
      pred_spread_a: result.pred_spread_a,
      win_prob_a: result.win_prob_a,
      market_spread_a: result.market?.market_spread_a ?? null,
      longshot_bias: result.longshot_bias,
    });
    setJustSaved(true);
  };

  if (teamsLoading) {
    return <LoadingSpinner label="Loading teams for Matchup Lab..." />;
  }
  if (teamsError) {
    return <ErrorBanner message={teamsError} />;
  }

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-xl font-extrabold tracking-tight text-slate-900 sm:text-2xl dark:text-white">
            Matchup Lab
          </h1>
          <p className="text-xs text-slate-500 sm:text-sm dark:text-slate-400">
            Transparent Elo head-to-head simulator with venue adjustment, fair odds, efficiency splits, and Goto longshot bias.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void handleSave()}
          disabled={!isResultCurrent}
          className="inline-flex cursor-pointer items-center justify-center gap-1.5 self-start rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-bold text-white shadow-xs transition hover:bg-slate-800 disabled:opacity-40 sm:self-auto dark:bg-orange-600 dark:hover:bg-orange-700"
        >
          {justSaved ? <Check className="h-3.5 w-3.5" /> : <Bookmark className="h-3.5 w-3.5" />}
          <span>{justSaved ? 'Saved to My Board' : 'Save Matchup'}</span>
        </button>
      </div>

      {/* Controls Card */}
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 dark:border-slate-800 dark:bg-[#111827]">
        <div className="grid grid-cols-1 items-end gap-3 md:grid-cols-[1fr_auto_1fr]">
          <TeamPicker
            label="Team A"
            teams={teams}
            selected={teamAObj}
            excludeId={teamBId}
            onSelect={(t) => setTeamAId(t.team_id)}
          />

          <div className="flex justify-center pb-0.5">
            <button
              type="button"
              onClick={handleSwap}
              aria-label="Swap Team A and Team B"
              title="Swap teams"
              className="inline-flex h-10 w-10 cursor-pointer items-center justify-center rounded-full border border-slate-200 bg-slate-50 text-slate-600 transition hover:border-orange-300 hover:bg-orange-50 hover:text-orange-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
            >
              <ArrowLeftRight className="h-4 w-4" />
            </button>
          </div>

          <TeamPicker
            label="Team B"
            teams={teams}
            selected={teamBObj}
            excludeId={teamAId}
            onSelect={(t) => setTeamBId(t.team_id)}
          />
        </div>

        {/* Venue + Market + Longshot Row */}
        <div className="mt-4 grid grid-cols-1 gap-3 border-t border-slate-100 pt-4 sm:grid-cols-3 dark:border-slate-800">
          <div>
            <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Site (Team A Perspective)
            </p>
            <div className="grid grid-cols-3 rounded-lg border border-slate-200 bg-slate-100 p-0.5 dark:border-slate-700 dark:bg-slate-800">
              {(
                [
                  ['home', 'Home'],
                  ['neutral', 'Neutral'],
                  ['away', 'Away'],
                ] as const
              ).map(([val, label]) => (
                <button
                  key={val}
                  type="button"
                  onClick={() => setSite(val)}
                  className={`cursor-pointer rounded-md py-1.5 text-xs font-bold transition ${
                    site === val
                      ? 'bg-white text-blue-600 shadow-xs dark:bg-slate-900 dark:text-blue-400'
                      : 'text-slate-500 hover:text-slate-800 dark:text-slate-400'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label
              htmlFor="market-spread-input"
              className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400"
            >
              Market Spread ({teamAObj?.abbrev || 'Team A'} fav = +)
            </label>
            <input
              id="market-spread-input"
              type="number"
              step="0.5"
              value={marketSpreadInput}
              onChange={(e) => setMarketSpreadInput(e.target.value)}
              placeholder="Optional, e.g. 3.5 or -2.0"
              className="tabular-nums w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm text-slate-900 focus:border-blue-500 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            />
          </div>

          <div>
            <p className="mb-1.5 flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              <span>Longshot Bias</span>
              <span
                title="Applies the inverse Goto favorite-longshot adjustment (4.5% symmetric overround weighted by binary SE), nudging heavy favorites slightly toward 50%."
                className="inline-flex text-slate-400"
              >
                <Info className="h-3.5 w-3.5" />
              </span>
            </p>
            <button
              type="button"
              onClick={() => setLongshotBias((v) => !v)}
              aria-pressed={longshotBias}
              className={`flex w-full cursor-pointer items-center justify-between rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                longshotBias
                  ? 'border-orange-400 bg-orange-50 text-orange-800 dark:border-orange-500/70 dark:bg-orange-500/15 dark:text-orange-200'
                  : 'border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
              }`}
            >
              <span>{longshotBias ? 'Goto bias ON' : 'Raw fair probability'}</span>
              <span
                className={`relative inline-flex h-4 w-7 items-center rounded-full transition ${
                  longshotBias ? 'bg-orange-500' : 'bg-slate-300 dark:bg-slate-600'
                }`}
              >
                <span
                  className={`inline-block h-3 w-3 rounded-full bg-white shadow transition-transform ${
                    longshotBias ? 'translate-x-3.5' : 'translate-x-0.5'
                  }`}
                />
              </span>
            </button>
          </div>
        </div>
      </div>

      {calcError && <ErrorBanner message={calcError} />}

      {result && (
        <div className={`space-y-4 transition-opacity ${calcLoading ? 'opacity-65' : 'opacity-100'}`}>
          {/* Hero Projection Panel */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* Win Probability Gauge Card */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-7 dark:border-slate-800 dark:bg-[#111827]">
              <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
                <span className="font-semibold uppercase tracking-wider">Projected Spread &amp; Win Probability</span>
                <span className="capitalize">
                  {result.site === 'neutral'
                    ? 'Neutral court'
                    : result.site === 'home'
                    ? `At ${result.team_a.name}`
                    : `At ${result.team_b.name}`}
                </span>
              </div>

              <div className="mt-4 flex flex-col items-center">
                <div className="flex w-full items-center justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <TeamBadge
                      name={result.team_a.name}
                      abbrev={result.team_a.abbrev}
                      logo={result.team_a.logo}
                      color={result.team_a.color}
                      size="lg"
                    />
                    <div>
                      <p className="text-sm font-extrabold text-slate-900 sm:text-base dark:text-white">
                        {result.team_a.name}
                      </p>
                      <p className="tabular-nums text-xs text-slate-500 dark:text-slate-400">
                        #{result.team_a.rank ?? '—'} · {result.team_a.record} · {fmtNumber(result.team_a.elo, 1)}
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center gap-2.5 text-right">
                    <div>
                      <p className="text-sm font-extrabold text-slate-900 sm:text-base dark:text-white">
                        {result.team_b.name}
                      </p>
                      <p className="tabular-nums text-xs text-slate-500 dark:text-slate-400">
                        {fmtNumber(result.team_b.elo, 1)} · {result.team_b.record} · #{result.team_b.rank ?? '—'}
                      </p>
                    </div>
                    <TeamBadge
                      name={result.team_b.name}
                      abbrev={result.team_b.abbrev}
                      logo={result.team_b.logo}
                      color={result.team_b.color}
                      size="lg"
                    />
                  </div>
                </div>

                {/* Semi-circular Win Prob Gauge */}
                <WinProbGauge
                  probA={result.win_prob_a}
                  labelA={result.team_a.abbrev}
                  labelB={result.team_b.abbrev}
                  spreadLabel={fmtFavoriteSpread(
                    result.pred_spread_a,
                    result.team_a.abbrev,
                    result.team_b.abbrev
                  )}
                />

                {result.longshot_bias && (
                  <p className="tabular-nums mt-2 rounded-full bg-orange-50 px-3 py-1 text-[11px] font-medium text-orange-700 dark:bg-orange-500/15 dark:text-orange-300">
                    Raw {fmtPercent(result.raw_win_prob_a, 1)} → Goto-adjusted {fmtPercent(result.win_prob_a, 1)} for{' '}
                    {result.team_a.abbrev}
                  </p>
                )}
              </div>
            </div>

            {/* Odds + Projected Score Panel */}
            <div className="flex flex-col gap-4 lg:col-span-5">
              {/* Projected Score */}
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-[#111827]">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Projected Final Score &amp; Pace
                </p>
                <div className="mt-3 grid grid-cols-3 items-center text-center">
                  <div>
                    <p className="text-xs font-bold text-blue-600 dark:text-blue-400">{result.team_a.abbrev}</p>
                    <p className="tabular-nums font-mono text-3xl font-extrabold text-slate-900 dark:text-white">
                      {fmtNumber(result.projected_score_a, 1)}
                    </p>
                  </div>
                  <div className="text-slate-400">
                    <p className="text-[10px] font-bold uppercase tracking-wider">Total</p>
                    <p className="tabular-nums font-mono text-lg font-bold text-slate-700 dark:text-slate-200">
                      {fmtNumber(result.projected_total, 1)}
                    </p>
                    <p className="tabular-nums text-[10px]">Pace {fmtNumber(result.projected_pace, 1)}</p>
                  </div>
                  <div>
                    <p className="text-xs font-bold text-orange-600 dark:text-orange-400">{result.team_b.abbrev}</p>
                    <p className="tabular-nums font-mono text-3xl font-extrabold text-slate-900 dark:text-white">
                      {fmtNumber(result.projected_score_b, 1)}
                    </p>
                  </div>
                </div>
              </div>

              {/* Fair Moneyline Odds */}
              <div className="flex-1 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-[#111827]">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Fair Odds ({result.longshot_bias ? 'Goto Adjusted' : 'No-Vig'})
                </p>
                <div className="mt-3 grid grid-cols-2 gap-3">
                  <div className="rounded-xl bg-slate-50 p-3 text-center dark:bg-slate-800/70">
                    <p className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">
                      {result.team_a.abbrev}
                    </p>
                    <p className="tabular-nums font-mono mt-1 text-xl font-extrabold text-slate-900 dark:text-white">
                      {fmtAmericanOdds(result.fair_american_odds_a)}
                    </p>
                    <p className="tabular-nums text-[11px] text-slate-500 dark:text-slate-400">
                      Dec {fmtDecimalOdds(result.fair_decimal_odds_a)}
                    </p>
                  </div>
                  <div className="rounded-xl bg-slate-50 p-3 text-center dark:bg-slate-800/70">
                    <p className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">
                      {result.team_b.abbrev}
                    </p>
                    <p className="tabular-nums font-mono mt-1 text-xl font-extrabold text-slate-900 dark:text-white">
                      {fmtAmericanOdds(result.fair_american_odds_b)}
                    </p>
                    <p className="tabular-nums text-[11px] text-slate-500 dark:text-slate-400">
                      Dec {fmtDecimalOdds(result.fair_decimal_odds_b)}
                    </p>
                  </div>
                </div>
                <p className="tabular-nums mt-2.5 text-center text-[11px] text-slate-400">
                  Classic 400-scale Elo win prob: {fmtPercent(result.logistic_elo_win_prob_a, 1)} ({result.team_a.abbrev})
                </p>
              </div>
            </div>
          </div>

          {/* Market Edge Comparison (when entered) */}
          {result.market && (
            <div className="rounded-2xl border border-orange-200 bg-orange-50/60 p-5 shadow-xs dark:border-orange-500/30 dark:bg-orange-950/20">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <p className="text-[11px] font-bold uppercase tracking-wider text-orange-700 dark:text-orange-300">
                    Market Spread Comparison
                  </p>
                  <p className="tabular-nums mt-1 text-lg font-extrabold text-slate-900 dark:text-white">
                    {result.market.recommended_side === 'even'
                      ? 'Model matches the market line'
                      : `Edge on ${
                          result.market.recommended_side === 'A' ? result.team_a.name : result.team_b.name
                        }: +${result.market.recommended_edge.toFixed(2)} pts`}
                  </p>
                  <p className="tabular-nums text-xs text-slate-600 dark:text-slate-300">
                    Market:{' '}
                    {fmtFavoriteSpread(
                      result.market.market_spread_a,
                      result.team_a.abbrev,
                      result.team_b.abbrev
                    )}{' '}
                    vs Model:{' '}
                    {fmtFavoriteSpread(result.pred_spread_a, result.team_a.abbrev, result.team_b.abbrev)}
                  </p>
                </div>

                <div className="flex gap-3">
                  <div className="rounded-xl bg-white px-4 py-2.5 text-center shadow-xs dark:bg-slate-900">
                    <p className="text-[10px] font-bold uppercase text-slate-400">{result.team_a.abbrev} Cover</p>
                    <p className="tabular-nums font-mono text-lg font-extrabold text-blue-600 dark:text-blue-400">
                      {fmtPercent(result.market.cover_prob_a, 1)}
                    </p>
                  </div>
                  <div className="rounded-xl bg-white px-4 py-2.5 text-center shadow-xs dark:bg-slate-900">
                    <p className="text-[10px] font-bold uppercase text-slate-400">{result.team_b.abbrev} Cover</p>
                    <p className="tabular-nums font-mono text-lg font-extrabold text-orange-600 dark:text-orange-400">
                      {fmtPercent(result.market.cover_prob_b, 1)}
                    </p>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Breakdown & Off/Def Comparison */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {/* Elo Delta Breakdown */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-[#111827]">
              <h2 className="text-sm font-bold text-slate-900 dark:text-white">Elo Delta Breakdown</h2>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                1 point ≈ {fmtNumber(result.params.elo_per_point, 1)} Elo · σ = {fmtNumber(result.params.spread_sigma, 1)} pts
              </p>

              <div className="tabular-nums mt-4 space-y-2.5 text-sm">
                <BreakdownRow
                  label={`${result.team_a.abbrev} Elo − ${result.team_b.abbrev} Elo`}
                  value={`${fmtSigned(result.elo_diff, 1)} Elo`}
                  sub={`${fmtSigned(result.elo_diff / result.params.elo_per_point, 2)} pts`}
                />
                <BreakdownRow
                  label="Home Court Adjustment"
                  value={`${fmtSigned(result.hca_elo_adj, 1)} Elo`}
                  sub={`${fmtSigned(result.hca_points, 2)} pts`}
                />
                <div className="border-t border-slate-200 pt-2.5 dark:border-slate-800">
                  <BreakdownRow
                    label="Effective Differential"
                    value={`${fmtSigned(result.effective_elo_diff, 1)} Elo`}
                    sub={fmtFavoriteSpread(
                      result.pred_spread_a,
                      result.team_a.abbrev,
                      result.team_b.abbrev,
                      2
                    )}
                    bold
                  />
                </div>
              </div>
            </div>

            {/* Offense vs Defense Bars */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-[#111827]">
              <h2 className="text-sm font-bold text-slate-900 dark:text-white">Offense vs Defense Profile</h2>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                Comparing {result.team_a.abbrev} (blue) vs {result.team_b.abbrev} (orange)
              </p>

              <div className="mt-4 space-y-3.5">
                <ComparisonBar
                  label="Offensive Elo"
                  valA={result.team_a.off_elo}
                  valB={result.team_b.off_elo}
                  digits={0}
                  higherBetter
                />
                <ComparisonBar
                  label="Defensive Elo"
                  valA={result.team_a.def_elo}
                  valB={result.team_b.def_elo}
                  digits={0}
                  higherBetter
                />
                <ComparisonBar
                  label="Off Pts / 100"
                  valA={result.team_a.off_pts_per_100}
                  valB={result.team_b.off_pts_per_100}
                  digits={1}
                  higherBetter
                />
                <ComparisonBar
                  label="Def Pts / 100 Allowed (lower better)"
                  valA={result.team_a.def_pts_per_100}
                  valB={result.team_b.def_pts_per_100}
                  digits={1}
                  higherBetter={false}
                />
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function BreakdownRow({
  label,
  value,
  sub,
  bold,
}: {
  label: string;
  value: string;
  sub: string;
  bold?: boolean;
}) {
  return (
    <div className="flex items-center justify-between gap-2">
      <span className={bold ? 'font-bold text-slate-900 dark:text-white' : 'text-slate-600 dark:text-slate-400'}>
        {label}
      </span>
      <div className="text-right">
        <span
          className={`font-mono ${
            bold ? 'font-extrabold text-blue-600 dark:text-blue-400' : 'font-semibold text-slate-800 dark:text-slate-200'
          }`}
        >
          {value}
        </span>
        <span className="ml-2 text-xs text-slate-500 dark:text-slate-400">({sub})</span>
      </div>
    </div>
  );
}

function ComparisonBar({
  label,
  valA,
  valB,
  digits,
  higherBetter,
}: {
  label: string;
  valA?: number | null;
  valB?: number | null;
  digits: number;
  higherBetter: boolean;
}) {
  const a = valA ?? 0;
  const b = valB ?? 0;
  const hasBoth = valA !== null && valA !== undefined && valB !== null && valB !== undefined;
  const sum = Math.abs(a) + Math.abs(b);
  let pctA = sum > 0 ? (Math.abs(a) / sum) * 100 : 50;
  if (!higherBetter && hasBoth && sum > 0) {
    // Give larger share to the better (lower) defensive rating.
    pctA = (Math.abs(b) / sum) * 100;
  }

  return (
    <div>
      <div className="tabular-nums mb-1 flex items-center justify-between text-xs">
        <span className="font-mono font-bold text-blue-600 dark:text-blue-400">
          {hasBoth ? fmtNumber(valA, digits) : '—'}
        </span>
        <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">{label}</span>
        <span className="font-mono font-bold text-orange-600 dark:text-orange-400">
          {hasBoth ? fmtNumber(valB, digits) : '—'}
        </span>
      </div>
      <div className="flex h-2 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
        <div
          className="bg-blue-500 transition-all duration-300"
          style={{ width: `${Math.min(Math.max(pctA, 8), 92).toFixed(1)}%` }}
        />
        <div
          className="bg-orange-500 transition-all duration-300"
          style={{ width: `${(100 - Math.min(Math.max(pctA, 8), 92)).toFixed(1)}%` }}
        />
      </div>
    </div>
  );
}

function WinProbGauge({
  probA,
  labelA,
  labelB,
  spreadLabel,
}: {
  probA: number;
  labelA: string;
  labelB: string;
  spreadLabel: string;
}) {
  const displayProbA = Math.min(Math.max(probA, 0), 1);
  const displayProbB = 1 - displayProbA;
  const gaugeProbA = Math.min(Math.max(displayProbA, 0.01), 0.99);
  const r = 74;
  const cx = 100;
  const cy = 92;
  const circumference = Math.PI * r;
  const dashA = gaugeProbA * circumference;

  return (
    <div className="mt-4 flex flex-col items-center">
      <svg viewBox="0 0 200 108" className="w-full max-w-[260px]" aria-hidden="true">
        <path
          d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
          fill="none"
          stroke="#f97316"
          strokeWidth="16"
          strokeLinecap="butt"
        />
        <path
          d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
          fill="none"
          stroke="#2563eb"
          strokeWidth="16"
          strokeDasharray={`${dashA} ${circumference}`}
          strokeLinecap="butt"
        />
        <text
          x={cx}
          y={cy - 26}
          textAnchor="middle"
          className="fill-slate-400 text-[9px] font-bold uppercase tracking-widest"
        >
          Projected Spread
        </text>
        <text
          x={cx}
          y={cy - 4}
          textAnchor="middle"
          className="fill-slate-900 font-mono text-[19px] font-extrabold dark:fill-white"
        >
          {spreadLabel}
        </text>
      </svg>

      <div className="tabular-nums -mt-1 flex w-full max-w-[280px] items-center justify-between text-xs font-bold">
        <span className="text-blue-600 dark:text-blue-400">
          {labelA} {fmtPercent(displayProbA, 1)}
        </span>
        <span className="text-orange-600 dark:text-orange-400">
          {labelB} {fmtPercent(displayProbB, 1)}
        </span>
      </div>
    </div>
  );
}

function TeamPicker({
  label,
  teams,
  selected,
  excludeId,
  onSelect,
}: {
  label: string;
  teams: TeamRating[];
  selected?: TeamRating;
  excludeId: string;
  onSelect: (team: TeamRating) => void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const wrapperRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDoc = (e: MouseEvent) => {
      if (wrapperRef.current && !wrapperRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', onDoc);
    return () => document.removeEventListener('mousedown', onDoc);
  }, []);

  const options = useMemo(() => {
    const q = query.trim().toLowerCase();
    return teams
      .filter((t) => t.team_id !== excludeId)
      .filter((t) => {
        if (!q) return true;
        return `${t.name} ${t.display_name} ${t.abbrev} ${t.conference}`.toLowerCase().includes(q);
      })
      .slice(0, 40);
  }, [teams, excludeId, query]);

  return (
    <div className="relative" ref={wrapperRef}>
      <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
        {label}
      </p>
      <button
        type="button"
        onClick={() => {
          setOpen((v) => !v);
          setQuery('');
        }}
        className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-left transition hover:border-slate-300 dark:border-slate-700 dark:bg-slate-800"
      >
        {selected ? (
          <div className="flex min-w-0 items-center gap-2.5">
            <TeamBadge
              name={selected.name}
              abbrev={selected.abbrev}
              logo={selected.logo}
              color={selected.color}
              size="sm"
            />
            <div className="min-w-0">
              <p className="truncate text-sm font-bold text-slate-900 dark:text-white">{selected.name}</p>
              <p className="tabular-nums truncate text-[11px] text-slate-500 dark:text-slate-400">
                #{selected.rank} · {selected.conference} · Elo {fmtNumber(selected.elo, 0)}
              </p>
            </div>
          </div>
        ) : (
          <span className="text-sm text-slate-400">Select team...</span>
        )}
        <Search className="h-4 w-4 shrink-0 text-slate-400" />
      </button>

      {open && (
        <div className="absolute inset-x-0 top-[74px] z-40 overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xl dark:border-slate-700 dark:bg-slate-900">
          <div className="border-b border-slate-100 p-2 dark:border-slate-800">
            <input
              type="search"
              autoFocus
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search team..."
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            />
          </div>
          <ul className="max-h-64 overflow-y-auto py-1">
            {options.length === 0 ? (
              <li className="px-3 py-4 text-center text-xs text-slate-400">No teams found</li>
            ) : (
              options.map((t) => (
                <li key={t.team_id}>
                  <button
                    type="button"
                    onClick={() => {
                      onSelect(t);
                      setOpen(false);
                    }}
                    className="flex w-full cursor-pointer items-center justify-between gap-2 px-3 py-2 text-left text-xs transition hover:bg-slate-50 dark:hover:bg-slate-800"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <span className="tabular-nums w-6 shrink-0 font-bold text-slate-400">#{t.rank}</span>
                      <TeamBadge name={t.name} abbrev={t.abbrev} logo={t.logo} color={t.color} size="xs" />
                      <span className="truncate font-semibold text-slate-900 dark:text-white">{t.name}</span>
                    </div>
                    <span className="tabular-nums shrink-0 font-mono text-[11px] font-semibold text-slate-500 dark:text-slate-400">
                      {fmtNumber(t.elo, 0)}
                    </span>
                  </button>
                </li>
              ))
            )}
          </ul>
        </div>
      )}
    </div>
  );
}
