# Deploy Gmail AI Dashboard on Heroku

The `ai-powered-gmail` app runs in a single web container containing both the React frontend and FastAPI backend. Heroku Postgres stores email data, chat history, and 1536-dimensional `halfvec` embeddings via pgvector.

This deployment is based on the **`devLG`** branch, which contains the latest LangGraph mailbox orchestration, Gmail MCP integration, updated vector database migrations, explicit database routing (`APP_DEFAULT`, `PERSONAL_ACTIVE`, `APP_FALLBACK`), SSRF protection, encryption key isolation, and chat rate limiting.

> **Note:** Do not use the `main` branch for deployment. Always use `devLG` as the base branch, deployed via the `heroku_deploy_dev_lg` branch.

## Heroku Settings

The existing Postgres add-on owns `DATABASE_URL`. Leave this setting attached to the add-on so credential rotations work automatically. The backend accepts Heroku's `postgres://` URL and connects via `psycopg`.

Set these config vars on `ai-powered-gmail`:

| Name | Description / Value |
| --- | --- |
| `ENVIRONMENT` | `production` (enforces strict key entropy, cookie security, and SSRF restrictions) |
| `SESSION_SECRET` | Required. High-entropy random secret (min 32 chars). Protects signed session cookies. |
| `DEVELOPER_SETTINGS_ENCRYPTION_KEY` | Required. High-entropy secret (min 32 chars). Distinct from `SESSION_SECRET`. Encrypts BYODB database URLs and personal API keys. |
| `DEVELOPER_SETTINGS_LEGACY_ENCRYPTION_KEY` | Optional. If rotating keys on an existing deployment, set this to the previous secret to decrypt legacy settings without data loss. |
| `DEVELOPER_DATABASE_ALLOW_PRIVATE_NETWORKING` | `false` (blocks SSRF to AWS/GCP metadata `169.254.169.254`, loopback, and RFC 1918 private subnets) |
| `DEMO_IP_DAILY_LIMIT` | `10` (enforces demo quota per IP to match cookie limit and prevent evasion via cookie clearing) |
| `DEMO_GLOBAL_DAILY_LIMIT` | `500` (global daily demo query budget) |
| `RAG_VECTOR_BACKEND` | `postgres` |
| `DATABASE_POOL_SIZE` | `2` |
| `DATABASE_MAX_OVERFLOW` | `3` |
| `LANGSMITH_TRACING` | `false` |
| `FRONTEND_URL` | `https://mail-assistant.rohit-jadhav.dev` |
| `BACKEND_URL` | `https://mail-assistant.rohit-jadhav.dev` |
| `OAUTH_GOOGLE_REDIRECT_URI` | `https://mail-assistant.rohit-jadhav.dev/api/auth/callback` |
| `SECURE_COOKIES` | `true` |
| `AZURE_OPENAI_ENDPOINT` | `https://rg-openai-sea.cognitiveservices.azure.com/` |
| `AZURE_OPENAI_EMBEDDING_API_KEY` | Key for the Azure resource hosting the small embedding deployment. Change only this credential when rotating the embedding key. |
| `EMBEDDING_MODEL_DEPLOYMENT` | `text-embedding-3-small` |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | `text-embedding-3-small` |
| `AZURE_OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` |
| `RAG_EMBEDDING_MODEL` | `text-embedding-3-small` |
| `RAG_EMBEDDING_DIMENSIONS` | `1536` |
| `RAG_VECTOR_COLLECTION` | `postgres_halfvec_1536` |
| `AZURE_OPENAI_CHAT_DEPLOYMENT` | `gpt-4.1-mini` |
| `RATE_LIMIT_ENABLED` | `true` (Master toggle for multi-layer rate limiting and quota enforcement) |
| `RATE_LIMIT_GLOBAL_PER_MINUTE` | `600` (Aggregate request limit across all visitors) |
| `RATE_LIMIT_IP_BURST_PER_MINUTE` | `120` (IP burst protection window) |
| `RATE_LIMIT_IP_SUSTAINED_PER_HOUR` | `1000` (IP sustained request threshold) |
| `RATE_LIMIT_VISITOR_PER_MINUTE` | `60` (Per-visitor session request limit) |
| `AI_DAILY_BUDGET_USD` | `10.0` (Global daily AI cost ceiling in USD) |
| `AI_MONTHLY_BUDGET_USD` | `150.0` (Global monthly AI cost ceiling in USD) |
| `CLOUDFLARE_TRUSTED_IPS` | Optional comma-separated CIDRs; defaults to official Cloudflare IPv4/IPv6 ranges |
| `VISITOR_COOKIE_NAME` | `gmail_ai_demo_visitor` (HMAC-signed visitor cookie) |
| `DEMO_VISITOR_TTL_DAYS` | `90` (Visitor cookie lifetime in days: 90 days = 7,776,000s) |
| `GMAIL_SYNC_HOURLY_LIMIT` | `60` (Manual Gmail sync operations per hour per user) |
| `LLM_CLASSIFICATION_PER_MINUTE` | `100` (LLM classification quota per minute per user) |
| `RAG_INDEX_HOURLY_LIMIT` | `60` (RAG indexing endpoint operations per hour per user) |
| `GMAIL_MCP_TIMEOUT_SECONDS` | `60` (Gmail MCP subprocess execution deadline in seconds) |
| `GMAIL_MCP_MAX_MESSAGES` | `500` (Maximum messages processed by Gmail MCP tools) |

Keep `SESSION_SECRET`, `DEVELOPER_SETTINGS_ENCRYPTION_KEY`, `AZURE_OPENAI_API_KEY`, `OAUTH_GOOGLE_CLIENT_ID`, and `OAUTH_GOOGLE_CLIENT_SECRET` as Heroku config vars. Do not commit them.

### Switching an existing 3072-dimensional database

`alembic upgrade head` adds the 1536-dimensional staging column but does not regenerate existing vectors. For an existing mailbox, capture a Heroku Postgres backup, enter maintenance mode, and scale the web dyno to zero before the cutover. Set the embedding deployment/model variables above and set only `AZURE_OPENAI_EMBEDDING_API_KEY` to the key for the small embedding resource; keep chat and classification credentials separate. Run `python scripts/reindex_embeddings_1536.py --action all` against the backed-up database using the small deployment. The command checks a live 1536-dimensional Azure response, preserves 3072-dimensional vectors, regenerates every chunk, verifies coverage, and switches the active column in a transaction. Deploy the matching code before restarting the web dyno and leaving maintenance mode. Check `vector_dims(embedding)`, embedding metadata, and a real mailbox search afterward.


### Configuring Operational Limits & Quotas via Heroku CLI

Run the following command to apply or customize the operational quotas and limits on `ai-powered-gmail`:

```bash
heroku config:set \
  GMAIL_SYNC_HOURLY_LIMIT=60 \
  LLM_CLASSIFICATION_PER_MINUTE=100 \
  RAG_INDEX_HOURLY_LIMIT=60 \
  GMAIL_MCP_TIMEOUT_SECONDS=60 \
  GMAIL_MCP_MAX_MESSAGES=500 \
  DEMO_VISITOR_TTL_DAYS=90 \
  -a ai-powered-gmail
```

### Large-Mailbox RAG Indexing Architecture

VC11 decouples RAG indexing job initiation from internal batch processing to support complete mailbox indexing across 1,000 to 1,000,000+ emails without timeouts:

- **Asynchronous Execution:** `POST /api/rag/index` initiates a resumable background worker loop (`rag_indexer.py`). The HTTP response returns immediately (`202 Accepted`) with an initial job status tracking dictionary.
- **Automatic Batch Continuation:** The worker queries unindexed emails via `Email.id NOT IN (SELECT email_id FROM email_embeddings)` in successive batches of 100 emails (50 chunks per bulk embedding API call) until all emails are embedded.
- **Cross-Dyno Concurrency Leases:** Backed by PostgreSQL `acquire_operation_lease` (`rag_index:{user_id}`, TTL 180s, heartbeated every 30s) to prevent concurrent runs on the same mailbox while allowing 1 active job per user and 2 globally.
- **Dyno Restart & Crash Recovery:** If a Heroku dyno restarts, the lease expires automatically; subsequent indexing calls resume cleanly from the exact last unindexed email without re-embedding or duplicating vectors.
- **Job Lifecycle & Monitoring Endpoints:**
  - `GET /api/rag/index/status` & `GET /api/rag/status`: Track live metrics (`total_emails_discovered`, `emails_processed`, `emails_pending`, `emails_failed`, `chunks_generated`, `embeddings_generated`, `current_batch`, `status`, `last_checkpoint`, `estimated_cost_usd`).
  - `POST /api/rag/index/pause`: Gracefully halts worker loop after the current batch finishes and preserves checkpoint.
  - `POST /api/rag/index/resume`: Resumes processing remaining unindexed emails.
  - `POST /api/rag/index/retry`: Retries failed or unembedded email batches.

### Generating High-Entropy Secrets

Generate separate cryptographic keys for `SESSION_SECRET` and `DEVELOPER_SETTINGS_ENCRYPTION_KEY`:

```bash
# Generate SESSION_SECRET (44 chars URL-safe)
python -c "import secrets; print(secrets.token_urlsafe(32))"

# Generate DEVELOPER_SETTINGS_ENCRYPTION_KEY (distinct key)
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Apply them via the Heroku CLI:
```bash
heroku config:set SESSION_SECRET="<generated-session-secret>" -a ai-powered-gmail
heroku config:set DEVELOPER_SETTINGS_ENCRYPTION_KEY="<generated-developer-key>" -a ai-powered-gmail
```

Ensure `AZURE_OPENAI_ENDPOINT` is set in Heroku config vars and that `AZURE_OPENAI_API_KEY` has no trailing quotes or whitespace.

In Google Cloud Console, remove the old Heroku callback URI and add `https://mail-assistant.rohit-jadhav.dev/api/auth/callback` to the OAuth web client's **Authorized redirect URIs**. The value in `OAUTH_GOOGLE_REDIRECT_URI` must match this URI exactly.

---

## Deployment-Owner Verification Checklist

Run these safe verification commands before and after deploying to production:

### 1. Verify Configuration Entropy and Distinctness (Without Logging Secret Values)
```powershell
# Verify SESSION_SECRET character count is at least 32
$secLen = (heroku config:get SESSION_SECRET -a ai-powered-gmail).Trim().Length
if ($secLen -ge 32) { Write-Host "SESSION_SECRET length OK: $secLen chars" } else { Write-Error "SESSION_SECRET too short!" }

# Verify DEVELOPER_SETTINGS_ENCRYPTION_KEY character count is at least 32
$devLen = (heroku config:get DEVELOPER_SETTINGS_ENCRYPTION_KEY -a ai-powered-gmail).Trim().Length
if ($devLen -ge 32) { Write-Host "DEVELOPER_SETTINGS_ENCRYPTION_KEY length OK: $devLen chars" } else { Write-Error "DEVELOPER_SETTINGS_ENCRYPTION_KEY too short!" }

# Verify keys are independent
$sec = (heroku config:get SESSION_SECRET -a ai-powered-gmail).Trim()
$dev = (heroku config:get DEVELOPER_SETTINGS_ENCRYPTION_KEY -a ai-powered-gmail).Trim()
if ($sec -ne $dev) { Write-Host "Keys are properly isolated and distinct." } else { Write-Error "CRITICAL: Keys must not be identical!" }
```

### 2. Verify Startup & Health Check
```powershell
# Test health endpoint returns status ok
curl -i https://mail-assistant.rohit-jadhav.dev/health
```

### 3. Verify Database Routing Headers
```powershell
# Authenticated API calls return X-Database-Mode header (APP_DEFAULT, PERSONAL_ACTIVE, or APP_FALLBACK)
curl -i https://mail-assistant.rohit-jadhav.dev/api/developer
```

### 4. Verify Rate Limiting & RFC Headers
```powershell
# Public or demo requests return X-RateLimit-* headers
curl -i https://mail-assistant.rohit-jadhav.dev/api/auth/demo
# Expected headers:
# X-RateLimit-Limit: <int>
# X-RateLimit-Remaining: <int>
# X-RateLimit-Reset: <epoch-seconds>
# Set-Cookie: gmail_ai_demo_visitor=<hash>.<ts>.<sig>; Path=/; HttpOnly; Secure; SameSite=Lax
```

### 5. Emergency Rollback Plan
If rate limiting or database migrations cause unexpected operational issues in production:
1. **Emergency Application Kill Switch:** Disable application middleware immediately without redeploying code:
   ```bash
   heroku config:set RATE_LIMIT_ENABLED=false -a ai-powered-gmail
   ```
2. **Database Migration Downgrade:** If schema changes need to be reverted:
   ```bash
   heroku run "alembic downgrade 20261030_0016" -a ai-powered-gmail
   ```
   *(This cleanly drops `rate_limit_buckets`, `demo_visitors`, `security_events`, and `ai_usage_logs` while preserving core tables).*

---

## Build and Release

The Heroku app uses the `container` stack. The repository root contains `heroku.yml` and `Dockerfile`:
1. **Frontend build:** Builds Vite React assets and outputs to `/app/frontend/dist`.
2. **Backend build:** Installs dependencies from `requirements-heroku.txt`.
3. **Release phase:** Runs `sh scripts/heroku_release.sh`, which runs `alembic upgrade head` and seeds the demo mailbox with `python scripts/seed_demo_mailbox.py`.
4. **Web dyno:** Starts Uvicorn serving both FastAPI API endpoints and frontend static assets.

### Deploying Changes

If using GitHub connected deployments on Heroku Dashboard:
- Connect the **`heroku_deploy_dev_lg`** branch (based on `devLG`) and trigger manual or automatic deploys. Do not connect `main`.

If deploying via Heroku Git CLI:
```powershell
heroku git:remote -a ai-powered-gmail
git push heroku heroku_deploy_dev_lg:main --force
```

After release, open `https://mail-assistant.rohit-jadhav.dev/health` to confirm the service is healthy.

## Google OAuth production verification

Verify ownership of `rohit-jadhav.dev` in Google Search Console before submitting the OAuth app for verification. Use a Google account that is an Owner or Editor of the OAuth Cloud project. Keep the verification file or DNS record deployed.

Deploy and confirm the public homepage (`/`), privacy policy (`/privacy`), Terms of Service (`/terms`), and contact page (`/contact`) are readable in a private browser window. Select the production OAuth project in Google Cloud Console. Under **Google Auth Platform > Branding**, set **App name** to **GAI** and check that the displayed logo matches the GAI brand. Replace an outdated logo with the approved GAI artwork. Confirm that **Authorized domains** includes `rohit-jadhav.dev`. Use `https://mail-assistant.rohit-jadhav.dev/` as the homepage URL, `https://mail-assistant.rohit-jadhav.dev/privacy` as the privacy policy URL, and `https://mail-assistant.rohit-jadhav.dev/terms` as the Terms of Service URL. The redirect URI must be `https://mail-assistant.rohit-jadhav.dev/api/auth/callback`.

After Search Console confirms ownership, observe the 24-hour wait requested in the rejection notice. Save the branding settings, select **Verify Branding**, and then **Publish branding** once approved. Open **Verification Center** to resume any required data-access review.

Declare the two Gmail scopes requested by the app: `https://www.googleapis.com/auth/gmail.readonly` and `https://www.googleapis.com/auth/gmail.send`. Review the published privacy policy against the actual production deployment and provider contracts before submitting it to Google. Google must separately approve the scopes; resolving these website issues alone does not remove the unverified-app warning.
