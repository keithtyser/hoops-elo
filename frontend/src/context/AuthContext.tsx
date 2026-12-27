import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import {
  getRedirectResult,
  onAuthStateChanged,
  signInWithPopup,
  signInWithRedirect,
  signOut as fbSignOut,
  type User,
} from 'firebase/auth';
import {
  collection,
  deleteDoc,
  doc,
  onSnapshot,
  setDoc,
  type Unsubscribe,
} from 'firebase/firestore';
import { api } from '../api';
import { initFirebaseFromConfig, type FirebaseBundle } from '../firebase';
import type { Gender, SavedMatchup, UserFavorite, UserPick } from '../types';
import { useApp } from './AppContext';

const LOCAL_FAVS_KEY = 'hoops_elo_local_favorites_v1';
const LOCAL_PICKS_KEY = 'hoops_elo_local_picks_v1';
const LOCAL_MATCHUPS_KEY = 'hoops_elo_local_matchups_v1';

function readLocalList<T>(key: string): T[] {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as T[]) : [];
  } catch {
    return [];
  }
}

function writeLocalList<T>(key: string, items: T[]): void {
  try {
    window.localStorage.setItem(key, JSON.stringify(items));
  } catch {
    // ignore storage quota errors
  }
}

interface AuthContextValue {
  firebaseReady: boolean;
  firebaseEnabled: boolean;
  storageMode: 'firestore' | 'local';
  canSave: boolean;
  user: User | null;
  authLoading: boolean;
  authError: string | null;
  clearAuthError: () => void;
  signInWithGoogle: () => Promise<void>;
  signOutUser: () => Promise<void>;
  favorites: UserFavorite[];
  picks: UserPick[];
  savedMatchups: SavedMatchup[];
  isFavorite: (gender: Gender, teamId: string) => boolean;
  toggleFavorite: (gender: Gender, teamId: string) => Promise<boolean>;
  savePick: (pick: Omit<UserPick, 'created_at' | 'updated_at'>) => Promise<void>;
  deletePick: (gameId: string) => Promise<void>;
  saveMatchup: (matchup: Omit<SavedMatchup, 'id' | 'created_at'>) => Promise<void>;
  deleteMatchup: (id: string) => Promise<void>;
  toast: string | null;
  notify: (msg: string) => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const { gender, setGender } = useApp();
  const [firebaseEnabled, setFirebaseEnabled] = useState(false);
  const [firebaseReady, setFirebaseReady] = useState(false);
  const [bundle, setBundle] = useState<FirebaseBundle | null>(null);
  const [user, setUser] = useState<User | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [authError, setAuthError] = useState<string | null>(null);

  const [favoritesState, setFavoritesState] = useState<{ uid: string | null; items: UserFavorite[] }>({
    uid: null,
    items: [],
  });
  const [picksState, setPicksState] = useState<{ uid: string | null; items: UserPick[] }>({
    uid: null,
    items: [],
  });
  const [savedMatchupsState, setSavedMatchupsState] = useState<{ uid: string | null; items: SavedMatchup[] }>({
    uid: null,
    items: [],
  });
  const [localFavorites, setLocalFavorites] = useState<UserFavorite[]>(() => readLocalList<UserFavorite>(LOCAL_FAVS_KEY));
  const [localPicks, setLocalPicks] = useState<UserPick[]>(() => readLocalList<UserPick>(LOCAL_PICKS_KEY));
  const [localSavedMatchups, setLocalSavedMatchups] = useState<SavedMatchup[]>(() =>
    readLocalList<SavedMatchup>(LOCAL_MATCHUPS_KEY)
  );
  const storageMode: 'firestore' | 'local' = firebaseEnabled ? 'firestore' : 'local';
  const canSave = firebaseEnabled ? Boolean(user) : firebaseReady;

  const currentUid = user?.uid ?? null;
  const favorites = useMemo(
    () =>
      storageMode === 'local'
        ? localFavorites
        : currentUid && favoritesState.uid === currentUid
        ? favoritesState.items
        : [],
    [storageMode, localFavorites, currentUid, favoritesState]
  );
  const picks = useMemo(
    () =>
      storageMode === 'local'
        ? localPicks
        : currentUid && picksState.uid === currentUid
        ? picksState.items
        : [],
    [storageMode, localPicks, currentUid, picksState]
  );
  const savedMatchups = useMemo(
    () =>
      storageMode === 'local'
        ? localSavedMatchups
        : currentUid && savedMatchupsState.uid === currentUid
        ? savedMatchupsState.items
        : [],
    [storageMode, localSavedMatchups, currentUid, savedMatchupsState]
  );
  const [toast, setToast] = useState<string | null>(null);
  const toastTimer = useRef<number | null>(null);
  const profileLoadedRef = useRef(false);
  const lastSyncedGenderRef = useRef<Gender | null>(null);

  const notify = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimer.current) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 3200);
  }, []);

  const clearAuthError = useCallback(() => setAuthError(null), []);

  // Load Firebase Web config dynamically from /api/config so no keys live in git.
  useEffect(() => {
    let active = true;
    let unsubAuth: Unsubscribe | undefined;

    (async () => {
      try {
        const cfg = await api.getConfig();
        if (!active) return;
        setFirebaseEnabled(cfg.firebaseEnabled);
        if (cfg.firebaseEnabled && cfg.firebase) {
          const initialized = initFirebaseFromConfig(cfg);
          setBundle(initialized);
          if (initialized) {
            getRedirectResult(initialized.auth).catch(() => {
              // ignore redirect errors when no redirect flow is pending
            });
            unsubAuth = onAuthStateChanged(initialized.auth, (fbUser) => {
              if (!active) return;
              setUser(fbUser);
              setAuthLoading(false);
            });
          } else {
            setAuthLoading(false);
          }
        } else {
          setAuthLoading(false);
        }
      } catch {
        if (!active) return;
        setFirebaseEnabled(false);
        setAuthLoading(false);
      } finally {
        if (active) setFirebaseReady(true);
      }
    })();

    return () => {
      active = false;
      if (unsubAuth) unsubAuth();
    };
  }, []);

  // Subscribe to per-user Firestore subcollections when signed in.
  useEffect(() => {
    profileLoadedRef.current = false;
    lastSyncedGenderRef.current = null;
    // Always clear previous account collections immediately on every UID transition.
    setFavoritesState({ uid: null, items: [] });
    setPicksState({ uid: null, items: [] });
    setSavedMatchupsState({ uid: null, items: [] });
    if (!bundle || !user) {
      return;
    }

    const uid = user.uid;
    const db = bundle.db;

    const unsubProfile = onSnapshot(
      doc(db, 'users', uid),
      (snap) => {
        const data = snap.data();
        const pref = data?.preferred_gender;
        const isFirstLoad = !profileLoadedRef.current;
        profileLoadedRef.current = true;
        if (isFirstLoad && (pref === 'M' || pref === 'W')) {
          lastSyncedGenderRef.current = pref;
          const hasUrlParam = new URLSearchParams(window.location.search).has('g');
          if (!hasUrlParam) {
            setGender(pref);
          }
        }
      },
      () => {
        profileLoadedRef.current = true;
      }
    );

    const unsubFavs = onSnapshot(
      collection(db, 'users', uid, 'favorites'),
      (snap) => {
        const rows: UserFavorite[] = snap.docs.map((d) => {
          const data = d.data() as Omit<UserFavorite, 'id'>;
          return { id: d.id, ...data };
        });
        setFavoritesState({ uid, items: rows });
      },
      (err) => {
        setFavoritesState({ uid, items: [] });
        notify(`Favorites sync issue: ${err.message}`);
      }
    );

    const unsubPicks = onSnapshot(
      collection(db, 'users', uid, 'picks'),
      (snap) => {
        const rows: UserPick[] = snap.docs.map((d) => d.data() as UserPick);
        rows.sort((a, b) => (b.updated_at || '').localeCompare(a.updated_at || ''));
        setPicksState({ uid, items: rows });
      },
      (err) => {
        setPicksState({ uid, items: [] });
        notify(`Picks sync issue: ${err.message}`);
      }
    );

    const unsubMatchups = onSnapshot(
      collection(db, 'users', uid, 'saved_matchups'),
      (snap) => {
        const rows: SavedMatchup[] = snap.docs.map((d) => ({
          ...(d.data() as Omit<SavedMatchup, 'id'>),
          id: d.id,
        }));
        rows.sort((a, b) => (b.created_at || '').localeCompare(a.created_at || ''));
        setSavedMatchupsState({ uid, items: rows });
      },
      (err) => {
        setSavedMatchupsState({ uid, items: [] });
        notify(`Saved matchups sync issue: ${err.message}`);
      }
    );

    return () => {
      unsubProfile();
      unsubFavs();
      unsubPicks();
      unsubMatchups();
    };
  }, [bundle, user, notify, setGender]);

  // Persist user's active gender choice to Firestore profile after initial load.
  useEffect(() => {
    if (!bundle || !user || !profileLoadedRef.current) return;
    if (lastSyncedGenderRef.current === gender) return;
    lastSyncedGenderRef.current = gender;
    setDoc(
      doc(bundle.db, 'users', user.uid),
      {
        preferred_gender: gender,
        display_name: user.displayName || null,
        email: user.email || null,
        updated_at: new Date().toISOString(),
      },
      { merge: true }
    ).catch(() => {
      // silent non-blocking preference sync
    });
  }, [bundle, user, gender]);

  const signInWithGoogle = useCallback(async () => {
    setAuthError(null);
    if (!bundle) {
      setAuthError(
        'Google Sign-In is not connected in this environment yet. Set FIREBASE_* environment variables on the server to enable account sync.'
      );
      return;
    }
    try {
      await signInWithPopup(bundle.auth, bundle.provider);
      notify('Signed in with Google.');
    } catch (err) {
      const code = typeof err === 'object' && err !== null && 'code' in err ? String((err as { code?: unknown }).code) : '';
      if (code === 'auth/popup-blocked' || code === 'auth/operation-not-supported-in-this-environment') {
        await signInWithRedirect(bundle.auth, bundle.provider);
        return;
      }
      const msg = err instanceof Error ? err.message : 'Sign-in failed.';
      if (!msg.includes('popup-closed-by-user') && code !== 'auth/cancelled-popup-request') {
        setAuthError(msg);
      }
    }
  }, [bundle, notify]);

  const signOutUser = useCallback(async () => {
    if (!bundle) return;
    await fbSignOut(bundle.auth);
    notify('Signed out.');
  }, [bundle, notify]);

  const favoriteSet = useMemo(() => new Set(favorites.map((f) => `${f.gender}_${f.team_id}`)), [favorites]);

  const isFavorite = useCallback(
    (g: Gender, teamId: string) => favoriteSet.has(`${g}_${teamId}`),
    [favoriteSet]
  );

  const toggleFavorite = useCallback(
    async (g: Gender, teamId: string): Promise<boolean> => {
      const favId = `${g}_${teamId}`;
      if (!firebaseEnabled) {
        if (favoriteSet.has(favId)) {
          const next = localFavorites.filter((f) => `${f.gender}_${f.team_id}` !== favId);
          setLocalFavorites(next);
          writeLocalList(LOCAL_FAVS_KEY, next);
          notify('Removed from favorites.');
          return false;
        }
        const next: UserFavorite[] = [
          ...localFavorites,
          { id: favId, gender: g, team_id: teamId, added_at: new Date().toISOString() },
        ];
        setLocalFavorites(next);
        writeLocalList(LOCAL_FAVS_KEY, next);
        notify('Added to favorites.');
        return true;
      }
      if (!bundle || !user) {
        notify('Sign in with Google to save favorite teams.');
        return false;
      }
      const ref = doc(bundle.db, 'users', user.uid, 'favorites', favId);
      if (favoriteSet.has(favId)) {
        await deleteDoc(ref);
        notify('Removed from favorites.');
        return false;
      }
      await setDoc(ref, {
        gender: g,
        team_id: teamId,
        added_at: new Date().toISOString(),
      });
      notify('Added to favorites.');
      return true;
    },
    [firebaseEnabled, localFavorites, bundle, user, favoriteSet, notify]
  );

  const savePick = useCallback(
    async (pick: Omit<UserPick, 'created_at' | 'updated_at'>) => {
      const now = new Date().toISOString();
      const existing = picks.find((p) => p.game_id === pick.game_id);
      if (!firebaseEnabled) {
        const entry: UserPick = {
          ...pick,
          created_at: existing?.created_at || now,
          updated_at: now,
        };
        const next = [entry, ...localPicks.filter((p) => p.game_id !== pick.game_id)];
        setLocalPicks(next);
        writeLocalList(LOCAL_PICKS_KEY, next);
        notify('Pick saved to My Board.');
        return;
      }
      if (!bundle || !user) {
        notify('Sign in with Google to track picks.');
        return;
      }
      await setDoc(doc(bundle.db, 'users', user.uid, 'picks', pick.game_id), {
        ...pick,
        created_at: existing?.created_at || now,
        updated_at: now,
      });
      notify('Pick saved to My Board.');
    },
    [firebaseEnabled, localPicks, bundle, user, picks, notify]
  );

  const deletePick = useCallback(
    async (gameId: string) => {
      if (!firebaseEnabled) {
        const next = localPicks.filter((p) => p.game_id !== gameId);
        setLocalPicks(next);
        writeLocalList(LOCAL_PICKS_KEY, next);
        notify('Pick removed.');
        return;
      }
      if (!bundle || !user) return;
      await deleteDoc(doc(bundle.db, 'users', user.uid, 'picks', gameId));
      notify('Pick removed.');
    },
    [firebaseEnabled, localPicks, bundle, user, notify]
  );

  const saveMatchup = useCallback(
    async (matchup: Omit<SavedMatchup, 'id' | 'created_at'>) => {
      const id = `${matchup.gender}_${matchup.team_a_id}_${matchup.team_b_id}_${matchup.site}`;
      if (!firebaseEnabled) {
        const entry: SavedMatchup = {
          ...matchup,
          id,
          created_at: new Date().toISOString(),
        };
        const next = [entry, ...localSavedMatchups.filter((m) => m.id !== id)];
        setLocalSavedMatchups(next);
        writeLocalList(LOCAL_MATCHUPS_KEY, next);
        notify('Matchup saved to My Board.');
        return;
      }
      if (!bundle || !user) {
        notify('Sign in with Google to save matchups.');
        return;
      }
      await setDoc(doc(bundle.db, 'users', user.uid, 'saved_matchups', id), {
        ...matchup,
        id,
        created_at: new Date().toISOString(),
      });
      notify('Matchup saved to My Board.');
    },
    [firebaseEnabled, localSavedMatchups, bundle, user, notify]
  );

  const deleteMatchup = useCallback(
    async (id: string) => {
      if (!firebaseEnabled) {
        const next = localSavedMatchups.filter((m) => m.id !== id);
        setLocalSavedMatchups(next);
        writeLocalList(LOCAL_MATCHUPS_KEY, next);
        notify('Saved matchup deleted.');
        return;
      }
      if (!bundle || !user) return;
      await deleteDoc(doc(bundle.db, 'users', user.uid, 'saved_matchups', id));
      notify('Saved matchup deleted.');
    },
    [firebaseEnabled, localSavedMatchups, bundle, user, notify]
  );

  return (
    <AuthContext.Provider
      value={{
        firebaseReady,
        firebaseEnabled,
        storageMode,
        canSave,
        user,
        authLoading,
        authError,
        clearAuthError,
        signInWithGoogle,
        signOutUser,
        favorites,
        picks,
        savedMatchups,
        isFavorite,
        toggleFavorite,
        savePick,
        deletePick,
        saveMatchup,
        deleteMatchup,
        toast,
        notify,
      }}
    >
      {children}
      {toast && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-20 left-1/2 z-50 -translate-x-1/2 rounded-full border border-slate-700 bg-slate-900 px-4 py-2 text-xs font-medium text-white shadow-lg md:bottom-6 dark:border-slate-600 dark:bg-slate-800"
        >
          {toast}
        </div>
      )}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}
