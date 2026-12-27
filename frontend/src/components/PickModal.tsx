import { useEffect, useState } from 'react';
import { Trash2, X } from 'lucide-react';
import type { GameItem, UserPick } from '../types';
import { fmtFavoriteSpread, fmtTeamSpreadLine } from '../utils/format';

interface PickModalProps {
  game: GameItem;
  existingPick?: UserPick | null;
  onClose: () => void;
  onSave: (pick: Omit<UserPick, 'created_at' | 'updated_at'>) => Promise<void>;
  onDelete?: (gameId: string) => Promise<void>;
}

export function PickModal({ game, existingPick, onClose, onSave, onDelete }: PickModalProps) {
  const defaultSide: 'home' | 'away' =
    existingPick?.pick_side ??
    (game.spread_edge !== null && game.spread_edge !== undefined && game.spread_edge < 0
      ? 'away'
      : game.pred_home_spread >= 0
      ? 'home'
      : 'away');

  const [pickSide, setPickSide] = useState<'home' | 'away'>(defaultSide);
  const [pickType, setPickType] = useState<'spread' | 'ml'>(existingPick?.pick_type ?? 'spread');
  const [lineInput, setLineInput] = useState<string>(
    existingPick?.line_home_spread !== null && existingPick?.line_home_spread !== undefined
      ? String(existingPick.line_home_spread)
      : game.market_home_spread !== null && game.market_home_spread !== undefined
      ? String(game.market_home_spread)
      : String(Number(game.pred_home_spread.toFixed(1)))
  );
  const [note, setNote] = useState(existingPick?.note ?? '');
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const parsedLine = lineInput.trim() === '' ? null : Number(lineInput);
  const validLine = parsedLine === null || Number.isFinite(parsedLine);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!validLine) return;
    setSaving(true);
    try {
      await onSave({
        game_id: game.game_id,
        gender: game.gender,
        date: game.date,
        away_id: game.away_id,
        away_name: game.away_name,
        away_abbrev: game.away_abbrev,
        home_id: game.home_id,
        home_name: game.home_name,
        home_abbrev: game.home_abbrev,
        pick_side: pickSide,
        pick_type: pickType,
        line_home_spread: pickType === 'spread' ? parsedLine : null,
        market_home_spread: game.market_home_spread ?? null,
        pred_home_spread: game.pred_home_spread,
        note: note.trim(),
      });
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-end justify-center bg-slate-950/60 p-0 backdrop-blur-xs sm:items-center sm:p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="pick-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-md rounded-t-2xl border border-slate-200 bg-white p-5 shadow-2xl sm:rounded-2xl dark:border-slate-700 dark:bg-slate-900">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 id="pick-modal-title" className="text-base font-bold text-slate-900 dark:text-white">
              Track Pick
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              {game.away_name} {game.neutral_site ? 'vs' : '@'} {game.home_name}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="cursor-pointer rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600 dark:hover:bg-slate-800 dark:hover:text-slate-200"
            aria-label="Close modal"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2 rounded-lg bg-slate-50 px-3 py-2 text-xs dark:bg-slate-800/70">
          <span className="text-slate-500 dark:text-slate-400">Model:</span>
          <span className="tabular-nums font-bold text-blue-600 dark:text-blue-400">
            {fmtFavoriteSpread(game.pred_home_spread, game.home_abbrev, game.away_abbrev)}
          </span>
          {game.market_home_spread !== null && game.market_home_spread !== undefined && (
            <>
              <span className="text-slate-300 dark:text-slate-600">·</span>
              <span className="text-slate-500 dark:text-slate-400">Market:</span>
              <span className="tabular-nums font-semibold text-slate-800 dark:text-slate-200">
                {fmtFavoriteSpread(game.market_home_spread, game.home_abbrev, game.away_abbrev)}
              </span>
            </>
          )}
        </div>

        <form onSubmit={(e) => void handleSubmit(e)} className="mt-4 space-y-4">
          {/* Side */}
          <div>
            <p className="mb-1.5 text-xs font-semibold text-slate-700 dark:text-slate-300">Pick side</p>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setPickSide('away')}
                className={`cursor-pointer rounded-xl border px-3 py-2.5 text-left transition ${
                  pickSide === 'away'
                    ? 'border-blue-500 bg-blue-50 text-blue-900 ring-1 ring-blue-500 dark:bg-blue-500/15 dark:text-blue-100'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
                }`}
              >
                <p className="truncate text-xs font-bold">{game.away_name}</p>
                <p className="tabular-nums mt-0.5 text-[11px] opacity-80">
                  {pickType === 'spread' && validLine && parsedLine !== null
                    ? fmtTeamSpreadLine(-parsedLine)
                    : 'Moneyline'}
                </p>
              </button>
              <button
                type="button"
                onClick={() => setPickSide('home')}
                className={`cursor-pointer rounded-xl border px-3 py-2.5 text-left transition ${
                  pickSide === 'home'
                    ? 'border-blue-500 bg-blue-50 text-blue-900 ring-1 ring-blue-500 dark:bg-blue-500/15 dark:text-blue-100'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
                }`}
              >
                <p className="truncate text-xs font-bold">{game.home_name}</p>
                <p className="tabular-nums mt-0.5 text-[11px] opacity-80">
                  {pickType === 'spread' && validLine && parsedLine !== null
                    ? fmtTeamSpreadLine(parsedLine)
                    : 'Moneyline'}
                </p>
              </button>
            </div>
          </div>

          {/* Type + Line */}
          <div className="grid grid-cols-2 gap-3">
            <div>
              <p className="mb-1.5 text-xs font-semibold text-slate-700 dark:text-slate-300">Market</p>
              <div className="grid grid-cols-2 rounded-lg border border-slate-200 bg-slate-100 p-0.5 dark:border-slate-700 dark:bg-slate-800">
                <button
                  type="button"
                  onClick={() => setPickType('spread')}
                  className={`cursor-pointer rounded-md py-1.5 text-xs font-semibold transition ${
                    pickType === 'spread'
                      ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
                      : 'text-slate-500 dark:text-slate-400'
                  }`}
                >
                  Spread
                </button>
                <button
                  type="button"
                  onClick={() => setPickType('ml')}
                  className={`cursor-pointer rounded-md py-1.5 text-xs font-semibold transition ${
                    pickType === 'ml'
                      ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-white'
                      : 'text-slate-500 dark:text-slate-400'
                  }`}
                >
                  ML
                </button>
              </div>
            </div>

            {pickType === 'spread' && (
              <div>
                <label
                  htmlFor="pick-line-input"
                  className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300"
                >
                  Home margin line (+fav)
                </label>
                <input
                  id="pick-line-input"
                  type="number"
                  step="0.5"
                  value={lineInput}
                  onChange={(e) => setLineInput(e.target.value)}
                  className="tabular-nums w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-white"
                  placeholder="e.g. 3.5"
                />
              </div>
            )}
          </div>

          {/* Note */}
          <div>
            <label
              htmlFor="pick-note-input"
              className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300"
            >
              Note (optional)
            </label>
            <textarea
              id="pick-note-input"
              rows={2}
              maxLength={240}
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="Pace edge, injury watch, revenge spot..."
              className="w-full resize-none rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            />
          </div>

          <div className="flex items-center justify-between gap-2 pt-1">
            {existingPick && onDelete ? (
              <button
                type="button"
                onClick={async () => {
                  await onDelete(game.game_id);
                  onClose();
                }}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-semibold text-rose-600 transition hover:bg-rose-50 dark:text-rose-400 dark:hover:bg-rose-950/40"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Remove
              </button>
            ) : (
              <span />
            )}
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onClose}
                className="cursor-pointer rounded-lg border border-slate-200 px-3.5 py-2 text-xs font-semibold text-slate-600 transition hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={saving || !validLine}
                className="cursor-pointer rounded-lg bg-orange-600 px-4 py-2 text-xs font-bold text-white shadow-xs transition hover:bg-orange-700 disabled:opacity-50"
              >
                {saving ? 'Saving...' : existingPick ? 'Update pick' : 'Save pick'}
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
