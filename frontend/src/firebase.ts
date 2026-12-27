import { getApp, getApps, initializeApp, type FirebaseApp } from 'firebase/app';
import { getAuth, GoogleAuthProvider, type Auth } from 'firebase/auth';
import { getFirestore, type Firestore } from 'firebase/firestore';
import type { RuntimeConfig } from './types';

export interface FirebaseBundle {
  app: FirebaseApp;
  auth: Auth;
  db: Firestore;
  provider: GoogleAuthProvider;
}

let cachedBundle: FirebaseBundle | null = null;

export function initFirebaseFromConfig(config: RuntimeConfig): FirebaseBundle | null {
  if (!config.firebaseEnabled || !config.firebase) return null;
  if (cachedBundle) return cachedBundle;

  const app = getApps().length > 0 ? getApp() : initializeApp(config.firebase);
  const auth = getAuth(app);
  const db = getFirestore(app);
  const provider = new GoogleAuthProvider();
  provider.setCustomParameters({ prompt: 'select_account' });

  cachedBundle = { app, auth, db, provider };
  return cachedBundle;
}
