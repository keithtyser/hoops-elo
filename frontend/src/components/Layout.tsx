import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  BarChart3,
  Bookmark,
  Calendar,
  Moon,
  Scale,
  Sun,
  Trophy,
  Wallet,
  Zap,
} from 'lucide-react';
import { useApp } from '../context/AppContext';
import { AuthButton } from './AuthButton';
import { fmtUpdatedRelative } from '../utils/format';

interface NavItem {
  to: string;
  label: string;
  shortLabel: string;
  icon: React.ComponentType<{ className?: string }>;
  end: boolean;
  liveDot?: boolean;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/', label: 'Rankings', shortLabel: 'Ranks', icon: Trophy, end: true },
  { to: '/games', label: 'Games', shortLabel: 'Games', icon: Calendar, end: false },
  { to: '/matchup', label: 'Matchup Lab', shortLabel: 'Lab', icon: Scale, end: false },
  { to: '/backtest', label: '2027 Backtest', shortLabel: 'Backtest', icon: BarChart3, end: false },
  { to: '/shadow', label: 'Shadow ($1k)', shortLabel: 'Shadow', icon: Wallet, end: false },
  { to: '/live', label: 'Live Kalshi', shortLabel: 'Live', icon: Zap, end: false, liveDot: true },
  { to: '/my-board', label: 'My Board', shortLabel: 'Board', icon: Bookmark, end: false },
];

export function Layout({ children }: { children: React.ReactNode }) {
  const { theme, toggleTheme, gender, setGender, meta } = useApp();

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 transition-colors dark:bg-[#0B1120] dark:text-slate-100">
      <header className="sticky top-0 z-40 border-b border-slate-200/80 bg-white/90 backdrop-blur-md dark:border-slate-800/80 dark:bg-[#0B1120]/90">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-3 px-3 sm:px-5 lg:px-6">
          {/* Brand */}
          <div className="flex items-center gap-4 lg:gap-6">
            <NavLink to="/" className="flex shrink-0 items-center gap-2.5">
              <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-orange-500 shadow-xs dark:bg-orange-500 dark:text-white">
                <svg className="h-5 w-5" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <circle cx="12" cy="12" r="8.5" stroke="currentColor" strokeWidth="2.1" />
                  <path
                    d="M3.5 12h17M12 3.5v17M6.3 6.3c2.4 2.1 2.4 9.3 0 11.4M17.7 6.3c-2.4 2.1-2.4 9.3 0 11.4"
                    stroke="currentColor"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                  />
                </svg>
              </span>
              <span className="flex flex-col leading-none">
                <span className="text-sm font-extrabold tracking-tight text-slate-900 sm:text-[15px] dark:text-white">
                  Hoops <span className="text-orange-600 dark:text-orange-400">Elo</span>
                </span>
                <span className="hidden text-[10px] font-medium text-slate-500 xl:inline dark:text-slate-400">
                  {meta?.season_label || '2026-27'} NCAA Analytics
                </span>
              </span>
            </NavLink>

            {/* Desktop Nav */}
            <nav className="hidden items-center gap-0.5 md:flex lg:gap-1" aria-label="Primary">
              {NAV_ITEMS.map(({ to, label, shortLabel, end, liveDot }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={end}
                  className={({ isActive }) =>
                    `inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg px-1.5 py-1.5 text-xs font-semibold transition lg:px-2 xl:px-2.5 ${
                      isActive
                        ? liveDot
                          ? 'bg-emerald-600 text-white shadow-xs dark:bg-emerald-500 dark:text-slate-950'
                          : 'bg-slate-900 text-white shadow-xs dark:bg-blue-600 dark:text-white'
                        : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-white'
                    }`
                  }
                >
                  {({ isActive }) => (
                    <>
                      {liveDot && (
                        <span className="relative flex h-2 w-2 shrink-0" aria-hidden="true">
                          <span
                            className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-75 ${
                              isActive ? 'bg-white dark:bg-slate-950' : 'bg-emerald-400'
                            }`}
                          />
                          <span
                            className={`relative inline-flex h-2 w-2 rounded-full ${
                              isActive ? 'bg-white dark:bg-slate-950' : 'bg-emerald-500'
                            }`}
                          />
                        </span>
                      )}
                      <span className="lg:hidden">{shortLabel}</span>
                      <span className="hidden lg:inline">{label}</span>
                    </>
                  )}
                </NavLink>
              ))}
            </nav>
          </div>

          {/* Right Controls */}
          <div className="flex items-center gap-2">
            {/* M / W Segmented Toggle */}
            <div
              role="group"
              aria-label="Division"
              className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 dark:border-slate-700 dark:bg-slate-800"
            >
              <button
                type="button"
                onClick={() => setGender('M')}
                className={`cursor-pointer rounded-md px-2.5 py-1 text-xs font-bold transition ${
                  gender === 'M'
                    ? 'bg-white text-blue-600 shadow-xs dark:bg-slate-900 dark:text-blue-400'
                    : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
                }`}
              >
                <span className="hidden lg:inline">Men&apos;s</span>
                <span className="lg:hidden">M</span>
              </button>
              <button
                type="button"
                onClick={() => setGender('W')}
                className={`cursor-pointer rounded-md px-2.5 py-1 text-xs font-bold transition ${
                  gender === 'W'
                    ? 'bg-white text-orange-600 shadow-xs dark:bg-slate-900 dark:text-orange-400'
                    : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
                }`}
              >
                <span className="hidden lg:inline">Women&apos;s</span>
                <span className="lg:hidden">W</span>
              </button>
            </div>

            {/* Theme toggle */}
            <button
              type="button"
              onClick={toggleTheme}
              className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-600 transition hover:bg-slate-50 hover:text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
              aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            >
              {theme === 'dark' ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4" />}
            </button>

            <AuthButton />
          </div>
        </div>
      </header>

      <main className="main-bottom-pad mx-auto max-w-7xl px-3 pt-4 sm:px-5 sm:pt-6 lg:px-6">
        {children}
      </main>

      {/* Subtle Desktop Footer */}
      <footer className="hidden border-t border-slate-200/80 py-5 text-xs text-slate-500 md:block dark:border-slate-800/80 dark:text-slate-400">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6">
          <p>
            Hoops Elo · Open-source NCAA Basketball Analytics · Season{' '}
            <span className="font-semibold text-slate-700 dark:text-slate-300">
              {meta?.season_label || '2026-27'}
            </span>
          </p>
          <p className="tabular-nums">
            {meta?.updated_at ? `Updated ${fmtUpdatedRelative(meta.updated_at)}` : 'Live Firestore'} · For informational &amp; analytical use only.
          </p>
        </div>
      </footer>

      {/* Mobile Bottom Navigation */}
      <nav
        aria-label="Mobile navigation"
        className="safe-pb fixed inset-x-0 bottom-0 z-40 border-t border-slate-200 bg-white/95 backdrop-blur-md md:hidden dark:border-slate-800 dark:bg-[#0B1120]/95"
      >
        <div className="grid grid-cols-7">
          {NAV_ITEMS.map(({ to, shortLabel, icon: Icon, end, liveDot }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                `flex min-w-0 flex-col items-center justify-center gap-0.5 px-0.5 py-2 text-[10px] font-semibold transition ${
                  isActive
                    ? liveDot
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : 'text-orange-600 dark:text-orange-400'
                    : 'text-slate-500 hover:text-slate-800 dark:text-slate-400'
                }`
              }
            >
              <span className="relative inline-flex">
                <Icon className="h-[17px] w-[17px] shrink-0" />
                {liveDot && (
                  <span className="absolute -right-0.5 -top-0.5 flex h-2 w-2" aria-hidden="true">
                    <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                    <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-500" />
                  </span>
                )}
              </span>
              <span className="max-w-full truncate leading-tight">{shortLabel}</span>
            </NavLink>
          ))}
        </div>
      </nav>
    </div>
  );
}
