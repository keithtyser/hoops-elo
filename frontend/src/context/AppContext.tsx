import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { api } from '../api';
import type { Gender, SeasonMeta } from '../types';

type Theme = 'light' | 'dark';

interface AppContextValue {
  theme: Theme;
  toggleTheme: () => void;
  gender: Gender;
  setGender: (g: Gender) => void;
  meta: SeasonMeta | null;
  metaLoading: boolean;
  metaError: string | null;
  refreshMeta: () => Promise<void>;
}

const AppContext = createContext<AppContextValue | null>(null);

const THEME_KEY = 'hoops-elo-theme';
const GENDER_KEY = 'hoops-elo-gender';

function readInitialTheme(): Theme {
  try {
    const stored = localStorage.getItem(THEME_KEY);
    if (stored === 'dark' || stored === 'light') return stored;
  } catch {
    // ignore storage failures
  }
  return 'light';
}

function readInitialGender(): Gender {
  try {
    const urlParams = new URLSearchParams(window.location.search);
    const urlGender = urlParams.get('g')?.toUpperCase();
    if (urlGender === 'M' || urlGender === 'W') return urlGender;

    const stored = localStorage.getItem(GENDER_KEY)?.toUpperCase();
    if (stored === 'M' || stored === 'W') return stored;
  } catch {
    // ignore storage failures
  }
  return 'M';
}

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [theme, setTheme] = useState<Theme>(readInitialTheme);
  const [gender, setGenderState] = useState<Gender>(readInitialGender);
  const [meta, setMeta] = useState<SeasonMeta | null>(null);
  const [metaLoading, setMetaLoading] = useState(true);
  const [metaError, setMetaError] = useState<string | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === 'light' ? 'dark' : 'light'));
  }, []);

  const setGender = useCallback((next: Gender) => {
    setGenderState(next);
    try {
      localStorage.setItem(GENDER_KEY, next);
      const url = new URL(window.location.href);
      url.searchParams.set('g', next);
      window.history.replaceState({}, '', url.toString());
    } catch {
      // ignore
    }
  }, []);

  const refreshMeta = useCallback(async () => {
    setMetaLoading(true);
    setMetaError(null);
    try {
      const data = await api.getMeta();
      setMeta(data);
    } catch (err) {
      setMetaError(err instanceof Error ? err.message : 'Unable to load season metadata.');
    } finally {
      setMetaLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshMeta();
  }, [refreshMeta]);

  return (
    <AppContext.Provider
      value={{
        theme,
        toggleTheme,
        gender,
        setGender,
        meta,
        metaLoading,
        metaError,
        refreshMeta,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useApp() {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used inside AppProvider');
  return ctx;
}
