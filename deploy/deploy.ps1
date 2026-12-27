<#
.SYNOPSIS
    Deploy Hoops Elo to Google Cloud Run and optionally publish Firestore rules.
.EXAMPLE
    $env:GCP_PROJECT_ID = "your-gcp-project"
    .\deploy\deploy.ps1 -DeployRules
#>
param(
    [string]$ProjectId = $env:GCP_PROJECT_ID,
    [string]$Region = $(if ($env:REGION) { $env:REGION } else { "us-central1" }),
    [string]$ServiceName = $(if ($env:SERVICE_NAME) { $env:SERVICE_NAME } else { "hoops-elo" }),
    [string]$FirestoreDatabase = $(if ($env:FIRESTORE_DATABASE) { $env:FIRESTORE_DATABASE } else { "(default)" }),
    [switch]$DeployRules
)

$ErrorActionPreference = "Stop"

if (-not $ProjectId) {
    throw "Pass -ProjectId or set `$env:GCP_PROJECT_ID before running deploy.ps1."
}

$FirebaseProjectId = if ($env:FIREBASE_PROJECT_ID) { $env:FIREBASE_PROJECT_ID } else { $ProjectId }

$EnvPairs = @(
    "FIRESTORE_ENABLED=true",
    "GCP_PROJECT_ID=$ProjectId",
    "FIRESTORE_DATABASE=$FirestoreDatabase",
    "FIREBASE_PROJECT_ID=$FirebaseProjectId"
)

if ($env:FIREBASE_API_KEY) { $EnvPairs += "FIREBASE_API_KEY=$env:FIREBASE_API_KEY" }
if ($env:FIREBASE_AUTH_DOMAIN) { $EnvPairs += "FIREBASE_AUTH_DOMAIN=$env:FIREBASE_AUTH_DOMAIN" }
if ($env:FIREBASE_APP_ID) { $EnvPairs += "FIREBASE_APP_ID=$env:FIREBASE_APP_ID" }
if ($env:FIREBASE_MESSAGING_SENDER_ID) { $EnvPairs += "FIREBASE_MESSAGING_SENDER_ID=$env:FIREBASE_MESSAGING_SENDER_ID" }

$EnvString = $EnvPairs -join ","

if ($DeployRules) {
    Write-Host "Deploying Firestore security rules and indexes to $ProjectId..."
    firebase deploy --only firestore --project $ProjectId
    if ($LASTEXITCODE -ne 0) { throw "firebase deploy failed." }
}

Write-Host "Building and deploying $ServiceName to Cloud Run ($Region) in project $ProjectId..."
gcloud run deploy $ServiceName `
    --source . `
    --project $ProjectId `
    --region $Region `
    --platform managed `
    --allow-unauthenticated `
    --memory 512Mi `
    --cpu 1 `
    --min-instances 0 `
    --max-instances 5 `
    --concurrency 80 `
    --set-env-vars $EnvString

if ($LASTEXITCODE -ne 0) { throw "gcloud run deploy failed." }
Write-Host "Deployment complete."
