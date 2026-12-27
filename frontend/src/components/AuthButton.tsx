import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ChevronDown, LayoutDashboard, LogOut, X } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export function AuthButton() {
  const {
    user,
    authLoading,
    authError,
    clearAuthError,
    firebaseEnabled,
    signInWithGoogle,
    signOutUser,
    favorites,
    picks,
  } = useAuth();
  const [menuOpen, setMenuOpen] = useState(false);
  const [imgFailed, setImgFailed] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, []);

  if (authLoading) {
    return <div className="h-8 w-20 animate-pulse rounded-lg bg-slate-200 dark:bg-slate-800" />;
  }

  if (!firebaseEnabled) {
    const totalSaved = favorites.length + picks.length;
    return (
      <Link
        to="/my-board"
        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 shadow-xs transition hover:border-slate-300 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:border-slate-600 dark:hover:bg-slate-700"
        title="Favorites, picks, and matchups are saved locally on this device"
      >
        <LayoutDashboard className="h-3.5 w-3.5 text-orange-500" />
        <span className="hidden sm:inline">My Board</span>
        {totalSaved > 0 && (
          <span className="tabular-nums rounded-full bg-orange-100 px-1.5 py-0.5 text-[10px] font-bold text-orange-700 dark:bg-orange-500/20 dark:text-orange-300">
            {totalSaved}
          </span>
        )}
      </Link>
    );
  }

  if (!user) {
    return (
      <div className="relative" ref={ref}>
        <button
          type="button"
          onClick={() => void signInWithGoogle()}
          className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-800 shadow-xs transition hover:border-slate-400 hover:bg-slate-50 sm:px-3 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:border-slate-600 dark:hover:bg-slate-700"
          title={firebaseEnabled ? 'Sign in with Google' : 'Account sync not connected yet'}
        >
          <svg className="h-3.5 w-3.5 shrink-0" viewBox="0 0 24 24" aria-hidden="true">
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
          <span className="hidden sm:inline">Sign in</span>
        </button>

        {authError && (
          <div className="absolute right-0 top-10 z-50 w-72 rounded-xl border border-amber-200 bg-white p-3 text-xs text-slate-700 shadow-xl dark:border-amber-800/70 dark:bg-slate-900 dark:text-slate-200">
            <div className="flex items-start justify-between gap-2">
              <p className="leading-relaxed">{authError}</p>
              <button
                type="button"
                onClick={clearAuthError}
                className="cursor-pointer rounded p-0.5 text-slate-400 hover:text-slate-600 dark:hover:text-slate-200"
                aria-label="Dismiss notice"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
      </div>
    );
  }

  const initial = (user.displayName || user.email || 'U').slice(0, 1).toUpperCase();

  return (
    <div className="relative" ref={ref}>
      <button
        type="button"
        onClick={() => setMenuOpen((prev) => !prev)}
        className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-slate-200 bg-white py-1 pl-1 pr-2 text-xs font-medium text-slate-800 shadow-xs transition hover:border-slate-300 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
      >
        {user.photoURL && !imgFailed ? (
          <img
            src={user.photoURL}
            alt={user.displayName || 'User'}
            referrerPolicy="no-referrer"
            onError={() => setImgFailed(true)}
            className="h-6 w-6 rounded-full object-cover"
          />
        ) : (
          <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-orange-500 text-[11px] font-bold text-white">
            {initial}
          </span>
        )}
        <span className="hidden max-w-[100px] truncate md:inline">
          {user.displayName?.split(' ')[0] || 'Account'}
        </span>
        <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
      </button>

      {menuOpen && (
        <div className="absolute right-0 top-10 z-50 w-56 rounded-xl border border-slate-200 bg-white p-1.5 shadow-xl dark:border-slate-700 dark:bg-slate-900">
          <div className="border-b border-slate-100 px-3 py-2 dark:border-slate-800">
            <p className="truncate text-xs font-semibold text-slate-900 dark:text-white">
              {user.displayName || 'Hoops Elo User'}
            </p>
            <p className="truncate text-[11px] text-slate-500 dark:text-slate-400">{user.email}</p>
            <p className="tabular-nums mt-1 text-[11px] text-slate-500 dark:text-slate-400">
              {favorites.length} favorites · {picks.length} picks
            </p>
          </div>
          <Link
            to="/my-board"
            onClick={() => setMenuOpen(false)}
            className="mt-1 flex items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-100 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            <LayoutDashboard className="h-3.5 w-3.5 text-orange-500" />
            My Board
          </Link>
          <button
            type="button"
            onClick={() => {
              setMenuOpen(false);
              void signOutUser();
            }}
            className="flex w-full cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-left text-xs font-medium text-rose-600 transition hover:bg-rose-50 dark:text-rose-400 dark:hover:bg-rose-950/40"
          >
            <LogOut className="h-3.5 w-3.5" />
            Sign out
          </button>
        </div>
      )}
    </div>
  );
}
