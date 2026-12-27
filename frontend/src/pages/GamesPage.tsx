import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  BookmarkCheck,
  BookmarkPlus,
  Calendar,
  CheckCircle2,
  Flame,
  Search,
  XCircle,
} from 'lucide-react';
import { api } from '../api';
import { useApp } from '../context/AppContext';
import { useAuth } from '../context/AuthContext';
import type { GameItem, GameScope, UserPick } from '../types';
import {
  fmtFavoriteSpread,
  fmtNumber,
  fmtPercent,
  fmtTeamSpreadLine,
  fmtTipoff,
  todayLocalDateKey,
} from '../utils/format';
import { EmptyState, ErrorBanner, LoadingSpinner } from '../components/EmptyState';
import { PickModal } from '../components/PickModal';
import { TeamBadge } from '../components/TeamBadge';

type DateFilter = 'all' | 'today' | 'tomorrow' | 'week';

export function GamesPage() {
  const { gender } = useApp();
  const { canSave, picks, savePick, deletePick, notify } = useAuth();

  const [scope, setScope] = useState<GameScope>('upcoming');
  const [games, setGames] = useState<GameItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [dateFilter, setDateFilter] = useState<DateFilter>('all');
  const [confOnly, setConfOnly] = useState(false);
  const [edgeOnly, setEdgeOnly] = useState(false);
  const [search, setSearch] = useState('');
  const [selectedGame, setSelectedGame] = useState<GameItem | null>(null);

  const loadGames = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getGames(gender, scope);
      setGames(data.games || []);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load games.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadGames();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gender, scope]);

  const pickByGameId = useMemo(() => {
    const map = new Map<string, UserPick>();
    picks.forEach((p) => map.set(p.game_id, p));
    return map;
  }, [picks]);

  const todayKey = todayLocalDateKey(0);
  const tomorrowKey = todayLocalDateKey(1);
  const weekEndKey = todayLocalDateKey(7);

  const filteredGames = useMemo(() => {
    const q = search.trim().toLowerCase();
    return games.filter((g) => {
      if (scope === 'upcoming') {
        if (dateFilter === 'today' && g.date !== todayKey) return false;
        if (dateFilter === 'tomorrow' && g.date !== tomorrowKey) return false;
        if (dateFilter === 'week' && (g.date < todayKey || g.date > weekEndKey)) return false;
      }
      if (confOnly && !g.conference_game) return false;
      if (edgeOnly) {
        if (g.spread_edge === null || g.spread_edge === undefined || Math.abs(g.spread_edge) < 2.0) {
          return false;
        }
      }
      if (q) {
        const hay = `${g.away_name} ${g.home_name} ${g.away_abbrev} ${g.home_abbrev}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [games, scope, dateFilter, confOnly, edgeOnly, search, todayKey, tomorrowKey, weekEndKey]);

  const edgeCount = useMemo(
    () =>
      games.filter((g) => g.spread_edge !== null && g.spread_edge !== undefined && Math.abs(g.spread_edge) >= 2.0)
        .length,
    [games]
  );

  const handleOpenPick = (game: GameItem) => {
    if (!canSave) {
      notify('Sign in with Google to track picks in My Board.');
      return;
    }
    setSelectedGame(game);
  };

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-xl font-extrabold tracking-tight text-slate-900 sm:text-2xl dark:text-white">
            {gender === 'M' ? "Men's" : "Women's"} Games &amp; Spreads
          </h1>
          <p className="text-xs text-slate-500 sm:text-sm dark:text-slate-400">
            Model projections, win probabilities, market edges, and live pick tracking.
          </p>
        </div>

        {/* Upcoming / Recent Switch */}
        <div className="inline-flex self-start rounded-xl border border-slate-200 bg-slate-100 p-1 sm:self-auto dark:border-slate-700 dark:bg-slate-800">
          <button
            type="button"
            onClick={() => setScope('upcoming')}
            className={`cursor-pointer rounded-lg px-3.5 py-1.5 text-xs font-bold transition ${
              scope === 'upcoming'
                ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
                : 'text-slate-500 hover:text-slate-800 dark:text-slate-400'
            }`}
          >
            Upcoming Slate
          </button>
          <button
            type="button"
            onClick={() => setScope('recent')}
            className={`cursor-pointer rounded-lg px-3.5 py-1.5 text-xs font-bold transition ${
              scope === 'recent'
                ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
                : 'text-slate-500 hover:text-slate-800 dark:text-slate-400'
            }`}
          >
            Recent Results
          </button>
        </div>
      </div>

      {/* Filters & Chips */}
      <div className="space-y-2.5 rounded-xl border border-slate-200 bg-white p-3 shadow-xs dark:border-slate-800 dark:bg-[#111827]">
        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter by team name or abbreviation..."
            className="w-full rounded-lg border border-slate-200 bg-slate-50 py-2 pl-9 pr-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-white"
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {scope === 'upcoming' &&
            (
              [
                ['all', 'All Upcoming'],
                ['today', 'Today'],
                ['tomorrow', 'Tomorrow'],
                ['week', 'Next 7 Days'],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setDateFilter(val)}
                className={`cursor-pointer rounded-full border px-3 py-1 text-xs font-semibold transition ${
                  dateFilter === val
                    ? 'border-slate-900 bg-slate-900 text-white dark:border-blue-500 dark:bg-blue-600'
                    : 'border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
                }`}
              >
                {label}
              </button>
            ))}

          <button
            type="button"
            onClick={() => setConfOnly((v) => !v)}
            className={`cursor-pointer rounded-full border px-3 py-1 text-xs font-semibold transition ${
              confOnly
                ? 'border-blue-500 bg-blue-50 text-blue-700 dark:bg-blue-500/20 dark:text-blue-300'
                : 'border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
            }`}
          >
            Conference Games
          </button>

          <button
            type="button"
            onClick={() => setEdgeOnly((v) => !v)}
            className={`inline-flex cursor-pointer items-center gap-1 rounded-full border px-3 py-1 text-xs font-semibold transition ${
              edgeOnly
                ? 'border-orange-500 bg-orange-50 text-orange-700 dark:bg-orange-500/20 dark:text-orange-300'
                : 'border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
            }`}
          >
            <Flame className="h-3 w-3" />
            <span>Market Edge ≥ 2.0</span>
            {edgeCount > 0 && (
              <span className="tabular-nums ml-0.5 rounded-full bg-orange-500/15 px-1.5 text-[10px] font-bold text-orange-600 dark:text-orange-300">
                {edgeCount}
              </span>
            )}
          </button>

          <span className="tabular-nums ml-auto text-[11px] font-medium text-slate-400">
            {filteredGames.length} games
          </span>
        </div>
      </div>

      {/* Cards */}
      {loading ? (
        <LoadingSpinner label={`Loading ${scope} ${gender === 'M' ? "Men's" : "Women's"} games...`} />
      ) : error ? (
        <ErrorBanner message={error} onRetry={() => void loadGames()} />
      ) : filteredGames.length === 0 ? (
        <EmptyState
          icon={<Calendar className="h-5 w-5" />}
          title="No games match these filters"
          description="Try widening the date window or clearing the conference and edge filters."
          action={
            <button
              type="button"
              onClick={() => {
                setDateFilter('all');
                setConfOnly(false);
                setEdgeOnly(false);
                setSearch('');
              }}
              className="cursor-pointer rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white dark:bg-blue-600"
            >
              Show all games
            </button>
          }
        />
      ) : (
        <div className="grid grid-cols-1 gap-3.5 lg:grid-cols-2">
          {filteredGames.map((game) => (
            <GameCard
              key={game.game_id}
              game={game}
              scope={scope}
              existingPick={pickByGameId.get(game.game_id)}
              onPick={() => handleOpenPick(game)}
            />
          ))}
        </div>
      )}

      {selectedGame && (
        <PickModal
          game={selectedGame}
          existingPick={pickByGameId.get(selectedGame.game_id)}
          onClose={() => setSelectedGame(null)}
          onSave={savePick}
          onDelete={deletePick}
        />
      )}
    </div>
  );
}

function GameCard({
  game,
  scope,
  existingPick,
  onPick,
}: {
  game: GameItem;
  scope: GameScope;
  existingPick?: UserPick;
  onPick: () => void;
}) {
  const homeProb = Math.min(Math.max(game.pred_home_win_prob ?? 0.5, 0), 1);
  const awayProb = 1 - homeProb;
  const homeBarProb = Math.min(Math.max(homeProb, 0.01), 0.99);
  const awayBarProb = 1 - homeBarProb;
  const edge = game.spread_edge;
  const bigEdge = edge !== null && edge !== undefined && Math.abs(edge) >= 2.0;
  const edgeSideLabel =
    edge === null || edge === undefined
      ? null
      : Math.abs(edge) < 0.05
      ? 'Even'
      : edge > 0
      ? `${game.home_abbrev} +${edge.toFixed(1)}`
      : `${game.away_abbrev} +${Math.abs(edge).toFixed(1)}`;

  const isFinal =
    scope === 'recent' ||
    (game.home_score !== null && game.home_score !== undefined && game.away_score !== null && game.away_score !== undefined);

  const homeWon = isFinal && (game.home_score ?? 0) > (game.away_score ?? 0);
  const awayWon = isFinal && (game.away_score ?? 0) > (game.home_score ?? 0);

  return (
    <article className="flex flex-col rounded-xl border border-slate-200 bg-white p-4 shadow-xs transition hover:border-slate-300 dark:border-slate-800 dark:bg-[#111827] dark:hover:border-slate-700">
      {/* Top Meta Row */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-1.5 text-slate-500 dark:text-slate-400">
          <span className="tabular-nums font-semibold">{fmtTipoff(game.tipoff_utc, game.date)}</span>
          {game.neutral_site && (
            <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-bold uppercase text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              Neutral
            </span>
          )}
          {game.conference_game && (
            <span className="rounded bg-blue-50 px-1.5 py-0.5 text-[10px] font-bold uppercase text-blue-700 dark:bg-blue-500/15 dark:text-blue-300">
              Conf
            </span>
          )}
          {isFinal && (
            <span className="rounded bg-slate-900 px-1.5 py-0.5 text-[10px] font-bold uppercase text-white dark:bg-slate-700">
              Final
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          {edgeSideLabel && bigEdge && (
            <span className="tabular-nums inline-flex items-center gap-1 rounded-full bg-orange-50 px-2 py-0.5 text-[10px] font-bold text-orange-700 ring-1 ring-orange-200 dark:bg-orange-500/15 dark:text-orange-300 dark:ring-orange-500/30">
              <Flame className="h-3 w-3" />
              Edge {edgeSideLabel}
            </span>
          )}
          {!isFinal && (
            <button
              type="button"
              onClick={onPick}
              className={`inline-flex cursor-pointer items-center gap-1 rounded-full px-2.5 py-1 text-[10px] font-bold transition ${
                existingPick
                  ? 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200 hover:bg-emerald-100 dark:bg-emerald-500/15 dark:text-emerald-300 dark:ring-emerald-500/30'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700'
              }`}
            >
              {existingPick ? (
                <>
                  <BookmarkCheck className="h-3 w-3" />
                  <span>
                    {existingPick.pick_side === 'home' ? game.home_abbrev : game.away_abbrev}{' '}
                    {existingPick.pick_type === 'ml'
                      ? 'ML'
                      : fmtTeamSpreadLine(
                          existingPick.line_home_spread !== null && existingPick.line_home_spread !== undefined
                            ? existingPick.pick_side === 'home'
                              ? existingPick.line_home_spread
                              : -existingPick.line_home_spread
                            : null
                        )}
                  </span>
                </>
              ) : (
                <>
                  <BookmarkPlus className="h-3 w-3" />
                  <span>Pick</span>
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {/* Teams */}
      <div className="space-y-2">
        <TeamRow
          gender={game.gender}
          id={game.away_id}
          name={game.away_name}
          abbrev={game.away_abbrev}
          logo={game.away_logo}
          rank={game.away_rank}
          record={game.away_record}
          elo={game.away_elo}
          score={isFinal ? game.away_score : undefined}
          winProb={awayProb}
          isWinner={awayWon}
          tag={game.neutral_site ? undefined : 'Away'}
        />
        <TeamRow
          gender={game.gender}
          id={game.home_id}
          name={game.home_name}
          abbrev={game.home_abbrev}
          logo={game.home_logo}
          rank={game.home_rank}
          record={game.home_record}
          elo={game.home_elo}
          score={isFinal ? game.home_score : undefined}
          winProb={homeProb}
          isWinner={homeWon}
          tag={game.neutral_site ? undefined : 'Home'}
        />
      </div>

      {/* Win Probability Split Bar */}
      <div className="mt-3">
        <div className="tabular-nums mb-1 flex items-center justify-between text-[10px] font-semibold text-slate-500 dark:text-slate-400">
          <span>
            {game.away_abbrev} {fmtPercent(awayProb, 0)}
          </span>
          <span className="uppercase tracking-wide text-slate-400">Win Prob</span>
          <span>
            {game.home_abbrev} {fmtPercent(homeProb, 0)}
          </span>
        </div>
        <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
          <div
            className="bg-slate-400 transition-all dark:bg-slate-500"
            style={{ width: `${(awayBarProb * 100).toFixed(1)}%` }}
          />
          <div
            className="bg-blue-600 transition-all dark:bg-blue-500"
            style={{ width: `${(homeBarProb * 100).toFixed(1)}%` }}
          />
        </div>
      </div>

      {/* Metrics Footer */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-xs dark:border-slate-800">
        <div className="tabular-nums flex flex-wrap items-center gap-x-3 gap-y-1">
          <span>
            <span className="text-[11px] text-slate-400">Model </span>
            <strong className="font-bold text-blue-600 dark:text-blue-400">
              {fmtFavoriteSpread(game.pred_home_spread, game.home_abbrev, game.away_abbrev)}
            </strong>
          </span>

          {game.market_home_spread !== null && game.market_home_spread !== undefined && (
            <span>
              <span className="text-[11px] text-slate-400">Mkt </span>
              <strong className="font-semibold text-slate-700 dark:text-slate-200">
                {fmtFavoriteSpread(game.market_home_spread, game.home_abbrev, game.away_abbrev)}
              </strong>
            </span>
          )}

          {edgeSideLabel && !bigEdge && (
            <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
              Edge {edgeSideLabel}
            </span>
          )}

          {game.pred_home_score !== null &&
            game.pred_home_score !== undefined &&
            game.pred_away_score !== null &&
            game.pred_away_score !== undefined && (
              <span className="text-[11px] text-slate-500 dark:text-slate-400">
                Proj {fmtNumber(game.pred_away_score, 0)}–{fmtNumber(game.pred_home_score, 0)}
                {game.pred_total ? ` (${fmtNumber(game.pred_total, 1)})` : ''}
              </span>
            )}
        </div>

        {/* Outcomes for Final games */}
        {isFinal && (
          <div className="flex items-center gap-1.5">
            {game.model_correct !== null && game.model_correct !== undefined && (
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-bold ${
                  game.model_correct
                    ? 'bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300'
                    : 'bg-rose-50 text-rose-700 dark:bg-rose-500/15 dark:text-rose-300'
                }`}
              >
                {game.model_correct ? (
                  <CheckCircle2 className="h-3 w-3" />
                ) : (
                  <XCircle className="h-3 w-3" />
                )}
                Model
              </span>
            )}
            {game.ats_result && (
              <span
                className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${
                  game.ats_result.toLowerCase().includes('push')
                    ? 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300'
                    : game.ats_result.toLowerCase().includes('home')
                    ? 'bg-blue-50 text-blue-700 dark:bg-blue-500/15 dark:text-blue-300'
                    : 'bg-amber-50 text-amber-700 dark:bg-amber-500/15 dark:text-amber-300'
                }`}
              >
                {formatAtsBadge(game.ats_result, game.home_abbrev, game.away_abbrev)}
              </span>
            )}
          </div>
        )}
      </div>
    </article>
  );
}

function formatAtsBadge(ats: string, homeAbbrev: string, awayAbbrev: string): string {
  const low = ats.toLowerCase();
  if (low.includes('push')) return 'ATS Push';
  if (low.includes('home')) return `${homeAbbrev} ATS`;
  if (low.includes('away')) return `${awayAbbrev} ATS`;
  return ats;
}

function TeamRow({
  gender,
  id,
  name,
  abbrev,
  logo,
  rank,
  record,
  elo,
  score,
  isWinner,
  tag,
}: {
  gender: 'M' | 'W';
  id: string;
  name: string;
  abbrev: string;
  logo?: string | null;
  rank?: number | null;
  record?: string | null;
  elo?: number | null;
  score?: number | null;
  winProb: number;
  isWinner: boolean;
  tag?: string;
}) {
  return (
    <div className="flex items-center justify-between gap-2">
      <Link
        to={`/team/${gender}/${encodeURIComponent(id)}`}
        className="flex min-w-0 flex-1 items-center gap-2.5 group"
      >
        <TeamBadge name={name} abbrev={abbrev} logo={logo} size="sm" />
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            {rank && (
              <span className="tabular-nums text-[11px] font-bold text-slate-400">#{rank}</span>
            )}
            <p
              className={`truncate text-sm group-hover:text-blue-600 dark:group-hover:text-blue-400 ${
                isWinner ? 'font-extrabold text-slate-900 dark:text-white' : 'font-semibold text-slate-800 dark:text-slate-100'
              }`}
            >
              {name}
            </p>
            {tag && (
              <span className="hidden text-[9px] font-bold uppercase tracking-wider text-slate-400 sm:inline">
                {tag}
              </span>
            )}
          </div>
          <p className="tabular-nums truncate text-[11px] text-slate-500 dark:text-slate-400">
            {record || '—'}
            {elo !== null && elo !== undefined ? ` · Elo ${fmtNumber(elo, 0)}` : ''}
          </p>
        </div>
      </Link>

      {score !== undefined && score !== null && (
        <span
          className={`tabular-nums font-mono text-lg ${
            isWinner ? 'font-extrabold text-slate-900 dark:text-white' : 'font-semibold text-slate-400'
          }`}
        >
          {score}
        </span>
      )}
    </div>
  );
}
