import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Bookmark, ExternalLink, Lock, Scale, Star, Trash2 } from 'lucide-react';
import { api } from '../api';
import { useAuth } from '../context/AuthContext';
import type { GameItem, TeamRating } from '../types';
import {
  fmtDateShort,
  fmtNumber,
  fmtPercent,
  fmtSigned,
  fmtTeamSpreadLine,
  gradeAtsPick,
} from '../utils/format';
import { EmptyState } from '../components/EmptyState';
import { TeamBadge } from '../components/TeamBadge';

export function MyBoardPage() {
  const {
    user,
    authLoading,
    firebaseEnabled,
    canSave,
    signInWithGoogle,
    favorites,
    picks,
    savedMatchups,
    toggleFavorite,
    deletePick,
    deleteMatchup,
  } = useAuth();

  const [ratingsM, setRatingsM] = useState<Map<string, TeamRating>>(new Map());
  const [ratingsW, setRatingsW] = useState<Map<string, TeamRating>>(new Map());
  const [gamesById, setGamesById] = useState<Map<string, GameItem>>(new Map());
  const [nextGameByTeam, setNextGameByTeam] = useState<Map<string, GameItem>>(new Map());

  useEffect(() => {
    if (!canSave) return;
    let active = true;

    Promise.all([
      api.getRatings('M').catch(() => null),
      api.getRatings('W').catch(() => null),
      api.getGames('M', 'upcoming').catch(() => null),
      api.getGames('M', 'recent').catch(() => null),
      api.getGames('W', 'upcoming').catch(() => null),
      api.getGames('W', 'recent').catch(() => null),
    ]).then(([rm, rw, mu, mr, wu, wr]) => {
      if (!active) return;

      const mMap = new Map<string, TeamRating>();
      rm?.teams?.forEach((t) => mMap.set(t.team_id, t));
      setRatingsM(mMap);

      const wMap = new Map<string, TeamRating>();
      rw?.teams?.forEach((t) => wMap.set(t.team_id, t));
      setRatingsW(wMap);

      const gMap = new Map<string, GameItem>();
      [mu, mr, wu, wr].forEach((snap) => {
        snap?.games?.forEach((g) => gMap.set(g.game_id, g));
      });
      setGamesById(gMap);

      const nextMap = new Map<string, GameItem>();
      const registerUpcoming = (gender: 'M' | 'W', list: GameItem[]) => {
        const sorted = [...list].sort((a, b) => (a.date || '').localeCompare(b.date || ''));
        for (const g of sorted) {
          if (!nextMap.has(`${gender}_${g.home_id}`)) nextMap.set(`${gender}_${g.home_id}`, g);
          if (!nextMap.has(`${gender}_${g.away_id}`)) nextMap.set(`${gender}_${g.away_id}`, g);
        }
      };
      if (mu?.games) registerUpcoming('M', mu.games);
      if (wu?.games) registerUpcoming('W', wu.games);
      setNextGameByTeam(nextMap);
    });

    return () => {
      active = false;
    };
  }, [canSave]);

  const gradedPicks = useMemo(() => {
    return picks.map((pick) => {
      const liveGame = gamesById.get(pick.game_id);
      const outcome = gradeAtsPick(
        pick.pick_side,
        pick.pick_type,
        pick.line_home_spread,
        liveGame?.home_score,
        liveGame?.away_score
      );
      return { pick, liveGame, outcome };
    });
  }, [picks, gamesById]);

  const pickRecord = useMemo(() => {
    let wins = 0;
    let losses = 0;
    let pushes = 0;
    let pending = 0;
    gradedPicks.forEach(({ outcome }) => {
      if (outcome === 'WIN') wins += 1;
      else if (outcome === 'LOSS') losses += 1;
      else if (outcome === 'PUSH') pushes += 1;
      else pending += 1;
    });
    return { wins, losses, pushes, pending };
  }, [gradedPicks]);

  if (authLoading) {
    return <div className="h-56 animate-pulse rounded-2xl bg-slate-200 dark:bg-slate-800" />;
  }

  if (!canSave) {
    return (
      <div className="mx-auto max-w-xl py-8">
        <div className="rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-xs dark:border-slate-800 dark:bg-[#111827]">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-orange-50 text-orange-600 dark:bg-orange-500/15 dark:text-orange-400">
            <Lock className="h-6 w-6" />
          </div>
          <h1 className="mt-4 text-xl font-extrabold text-slate-900 dark:text-white">
            Sign in to unlock My Board
          </h1>
          <p className="mt-2 text-sm text-slate-500 dark:text-slate-400">
            Sync your favorite Men&apos;s and Women&apos;s teams, track game picks with automatic grading, and save
            head-to-head matchups across every device via Cloud Firestore.
          </p>

          <button
            type="button"
            onClick={() => void signInWithGoogle()}
            className="mt-6 inline-flex cursor-pointer items-center gap-2.5 rounded-xl bg-slate-900 px-5 py-2.5 text-sm font-bold text-white shadow-sm transition hover:bg-slate-800 dark:bg-orange-600 dark:hover:bg-orange-700"
          >
            <svg className="h-4 w-4" viewBox="0 0 24 24" aria-hidden="true">
              <path
                fill="#4285F4"
                d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"
              />
              <path
                fill="#34A853"
                d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
              />
              <path
                fill="#FBBC05"
                d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"
              />
              <path
                fill="#EA4335"
                d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"
              />
            </svg>
            Continue with Google
          </button>

          {!firebaseEnabled && (
            <p className="mt-4 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
              Note: Firebase Web config env vars are not attached in this local instance yet. Production Cloud Run
              injects them dynamically via <code className="font-mono">/api/config</code>.
            </p>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-xl font-extrabold tracking-tight text-slate-900 sm:text-2xl dark:text-white">
            My Board
          </h1>
          <p className="text-xs text-slate-500 sm:text-sm dark:text-slate-400">
            {firebaseEnabled && user
              ? `Synced live for ${user.displayName || user.email}.`
              : 'Saved locally on this device (favorites, graded picks, and saved matchups).'}
          </p>
        </div>

        <div className="tabular-nums flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs shadow-xs dark:border-slate-800 dark:bg-[#111827]">
          <span className="font-semibold text-slate-500 dark:text-slate-400">Graded Record:</span>
          <span className="font-mono font-extrabold text-slate-900 dark:text-white">
            {pickRecord.wins}-{pickRecord.losses}
            {pickRecord.pushes ? `-${pickRecord.pushes}` : ''}
          </span>
          {pickRecord.pending > 0 && (
            <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              {pickRecord.pending} pending
            </span>
          )}
        </div>
      </div>

      {/* Favorite Teams */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
            <Star className="h-4 w-4 fill-amber-400 text-amber-500" />
            Favorite Teams ({favorites.length})
          </h2>
          <Link to="/" className="text-xs font-semibold text-blue-600 hover:underline dark:text-blue-400">
            Browse rankings
          </Link>
        </div>

        {favorites.length === 0 ? (
          <EmptyState
            icon={<Star className="h-5 w-5" />}
            title="No favorites yet"
            description="Tap the star beside any team in Rankings or Team Detail to pin them here."
          />
        ) : (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {favorites.map((fav) => {
              const rating = (fav.gender === 'M' ? ratingsM : ratingsW).get(fav.team_id);
              const nextGame = nextGameByTeam.get(`${fav.gender}_${fav.team_id}`);
              const isHomeNext = nextGame?.home_id === fav.team_id;
              return (
                <div
                  key={fav.id}
                  className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-[#111827]"
                >
                  <div className="flex items-start justify-between gap-2">
                    <Link
                      to={`/team/${fav.gender}/${encodeURIComponent(fav.team_id)}`}
                      className="flex min-w-0 items-center gap-2.5"
                    >
                      <TeamBadge
                        name={rating?.name || fav.team_id}
                        abbrev={rating?.abbrev}
                        logo={rating?.logo}
                        color={rating?.color}
                        size="md"
                      />
                      <div className="min-w-0">
                        <p className="truncate text-sm font-bold text-slate-900 hover:text-blue-600 dark:text-white">
                          {rating?.name || `Team ${fav.team_id}`}
                        </p>
                        <p className="tabular-nums text-[11px] text-slate-500 dark:text-slate-400">
                          {fav.gender === 'M' ? "Men's" : "Women's"}
                          {rating ? ` · #${rating.rank} · ${rating.wins}-${rating.losses}` : ''}
                        </p>
                      </div>
                    </Link>
                    <button
                      type="button"
                      onClick={() => void toggleFavorite(fav.gender, fav.team_id)}
                      className="cursor-pointer rounded p-1 text-amber-400 hover:bg-slate-100 dark:hover:bg-slate-800"
                      aria-label="Remove favorite"
                    >
                      <Star className="h-4 w-4 fill-amber-400" />
                    </button>
                  </div>

                  {rating && (
                    <div className="tabular-nums mt-3 flex items-center justify-between border-t border-slate-100 pt-2.5 text-xs dark:border-slate-800">
                      <span className="font-mono font-bold text-slate-900 dark:text-white">
                        Elo {fmtNumber(rating.elo, 1)}
                      </span>
                      <span
                        className={`font-semibold ${
                          rating.elo_delta_7d >= 0
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : 'text-rose-600 dark:text-rose-400'
                        }`}
                      >
                        {fmtSigned(rating.elo_delta_7d, 1)} (7d)
                      </span>
                    </div>
                  )}

                  {nextGame && (
                    <p className="tabular-nums mt-1.5 truncate text-[11px] text-slate-500 dark:text-slate-400">
                      Next: {fmtDateShort(nextGame.date)} {isHomeNext ? 'vs' : '@'}{' '}
                      {isHomeNext ? nextGame.away_name : nextGame.home_name}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Tracked Picks */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
            <Bookmark className="h-4 w-4 text-orange-500" />
            Tracked Picks ({picks.length})
          </h2>
          <Link to="/games" className="text-xs font-semibold text-blue-600 hover:underline dark:text-blue-400">
            Browse games
          </Link>
        </div>

        {gradedPicks.length === 0 ? (
          <EmptyState
            icon={<Bookmark className="h-5 w-5" />}
            title="No picks tracked yet"
            description="Open the Games page and tap Pick on any upcoming matchup to track it here."
          />
        ) : (
          <div className="space-y-2">
            {gradedPicks.map(({ pick, liveGame, outcome }) => {
              const sideName = pick.pick_side === 'home' ? pick.home_name : pick.away_name;
              const sideSpread =
                pick.pick_type === 'spread' && pick.line_home_spread !== null && pick.line_home_spread !== undefined
                  ? fmtTeamSpreadLine(pick.pick_side === 'home' ? pick.line_home_spread : -pick.line_home_spread)
                  : 'ML';
              return (
                <div
                  key={pick.game_id}
                  className="flex flex-col justify-between gap-2 rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs sm:flex-row sm:items-center dark:border-slate-800 dark:bg-[#111827]"
                >
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${
                          outcome === 'WIN'
                            ? 'bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300'
                            : outcome === 'LOSS'
                            ? 'bg-rose-50 text-rose-700 dark:bg-rose-500/15 dark:text-rose-300'
                            : outcome === 'PUSH'
                            ? 'bg-slate-200 text-slate-700 dark:bg-slate-700 dark:text-slate-200'
                            : 'bg-blue-50 text-blue-700 dark:bg-blue-500/15 dark:text-blue-300'
                        }`}
                      >
                        {outcome}
                      </span>
                      <p className="tabular-nums text-sm font-bold text-slate-900 dark:text-white">
                        {sideName} {sideSpread}
                      </p>
                      <span className="text-[10px] font-semibold uppercase text-slate-400">
                        {pick.gender === 'M' ? 'Men' : 'Women'}
                      </span>
                    </div>
                    <p className="tabular-nums mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                      {fmtDateShort(pick.date)} · {pick.away_name} @ {pick.home_name}
                      {liveGame?.away_score !== null &&
                      liveGame?.away_score !== undefined &&
                      liveGame?.home_score !== null &&
                      liveGame?.home_score !== undefined
                        ? ` · Final ${liveGame.away_score}-${liveGame.home_score}`
                        : ''}
                    </p>
                    {pick.note && (
                      <p className="mt-1 text-xs italic text-slate-500 dark:text-slate-400">&ldquo;{pick.note}&rdquo;</p>
                    )}
                  </div>

                  <button
                    type="button"
                    onClick={() => void deletePick(pick.game_id)}
                    aria-label="Delete pick"
                    className="inline-flex cursor-pointer items-center gap-1 self-end rounded-lg px-2.5 py-1.5 text-xs font-medium text-slate-400 transition hover:bg-rose-50 hover:text-rose-600 sm:self-center dark:hover:bg-rose-950/40 dark:hover:text-rose-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    <span className="sm:hidden">Delete</span>
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Saved Matchups */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
            <Scale className="h-4 w-4 text-blue-500" />
            Saved Matchups ({savedMatchups.length})
          </h2>
          <Link to="/matchup" className="text-xs font-semibold text-blue-600 hover:underline dark:text-blue-400">
            Open Matchup Lab
          </Link>
        </div>

        {savedMatchups.length === 0 ? (
          <EmptyState
            icon={<Scale className="h-5 w-5" />}
            title="No saved matchups"
            description="Compare any two teams in Matchup Lab and click Save Matchup to keep it handy."
          />
        ) : (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {savedMatchups.map((m) => {
              const labUrl = `/matchup?g=${m.gender}&a=${encodeURIComponent(m.team_a_id)}&b=${encodeURIComponent(
                m.team_b_id
              )}&site=${m.site}${
                m.market_spread_a !== null && m.market_spread_a !== undefined ? `&mkt=${m.market_spread_a}` : ''
              }${m.longshot_bias ? '&ls=1' : ''}`;
              return (
                <div
                  key={m.id}
                  className="flex items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-[#111827]"
                >
                  <div className="min-w-0">
                    <p className="truncate text-sm font-bold text-slate-900 dark:text-white">
                      {m.team_a_name} vs {m.team_b_name}
                    </p>
                    <p className="tabular-nums mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                      {m.gender === 'M' ? "Men's" : "Women's"} · {m.site} · {fmtTeamSpreadLine(m.pred_spread_a)} (
                      {fmtPercent(m.win_prob_a, 0)})
                    </p>
                  </div>
                  <div className="flex shrink-0 items-center gap-1">
                    <Link
                      to={labUrl}
                      className="rounded-lg p-2 text-blue-600 transition hover:bg-blue-50 dark:text-blue-400 dark:hover:bg-blue-500/15"
                      title="Open in Matchup Lab"
                    >
                      <ExternalLink className="h-4 w-4" />
                    </Link>
                    <button
                      type="button"
                      onClick={() => void deleteMatchup(m.id)}
                      className="cursor-pointer rounded-lg p-2 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/40 dark:hover:text-rose-400"
                      title="Delete saved matchup"
                      aria-label="Delete saved matchup"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
