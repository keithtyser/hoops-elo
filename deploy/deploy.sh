#!/usr/bin/env bash
set -euo pipefail

# Deploy Hoops Elo to Google Cloud Run and publish Firestore security rules.
# Required env var: GCP_PROJECT_ID
# Optional env vars: REGION, SERVICE_NAME, FIREBASE_API_KEY, FIREBASE_AUTH_DOMAIN,
#                    FIREBASE_PROJECT_ID, FIREBASE_APP_ID, FIREBASE_MESSAGING_SENDER_ID,
#                    FIRESTORE_DATABASE, DEPLOY_RULES

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID before running deploy.sh}"
REGION="${REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-hoops-elo}"
FIRESTORE_DATABASE="${FIRESTORE_DATABASE:-(default)}"
FIREBASE_PROJECT_ID="${FIREBASE_PROJECT_ID:-$PROJECT_ID}"

ENV_VARS="FIRESTORE_ENABLED=true,GCP_PROJECT_ID=${PROJECT_ID},FIRESTORE_DATABASE=${FIRESTORE_DATABASE},FIREBASE_PROJECT_ID=${FIREBASE_PROJECT_ID}"

if [[ -n "${FIREBASE_API_KEY:-}" ]]; then
  ENV_VARS="${ENV_VARS},FIREBASE_API_KEY=${FIREBASE_API_KEY}"
fi
if [[ -n "${FIREBASE_AUTH_DOMAIN:-}" ]]; then
  ENV_VARS="${ENV_VARS},FIREBASE_AUTH_DOMAIN=${FIREBASE_AUTH_DOMAIN}"
fi
if [[ -n "${FIREBASE_APP_ID:-}" ]]; then
  ENV_VARS="${ENV_VARS},FIREBASE_APP_ID=${FIREBASE_APP_ID}"
fi
if [[ -n "${FIREBASE_MESSAGING_SENDER_ID:-}" ]]; then
  ENV_VARS="${ENV_VARS},FIREBASE_MESSAGING_SENDER_ID=${FIREBASE_MESSAGING_SENDER_ID}"
fi

if [[ "${DEPLOY_RULES:-false}" == "true" ]]; then
  echo "Deploying Firestore security rules and indexes to ${PROJECT_ID}..."
  firebase deploy --only firestore --project "${PROJECT_ID}"
fi

echo "Building and deploying ${SERVICE_NAME} to Cloud Run (${REGION}) in project ${PROJECT_ID}..."
gcloud run deploy "${SERVICE_NAME}" \
  --source . \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --memory 512Mi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 5 \
  --concurrency 80 \
  --set-env-vars "${ENV_VARS}"

echo "Deployment complete."
