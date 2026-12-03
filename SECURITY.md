# Security Policy

## Supported Scope
Security controls apply across the live crawler, archive database, Python code verifier sandbox, FastAPI server, and autonomous email reporting pipeline on `main`.

## Built-In Security & Isolation Controls

1. **SSRF, DNS Re-Validation & Crawl Hygiene (`robots_crawler.py`, `curated.py`)**
   - `is_safe_public_url()` resolves DNS hostnames and blocks loopback (`127.0.0.1`, `::1`), private (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), link-local, and cloud metadata (`169.254.169.254`) targets before connecting.
   - HTTP redirects are followed manually with per-hop URL and DNS SSRF re-validation plus cross-origin `robots.txt` checks.
   - Strict streaming & size caps: `robots.txt` capped at `256 KB`, sitemaps at `2.5 MB` (with `.xml.gz` bomb protection and XML entity stripping against XXE), and HTML/source downloads at `1.5 MB`.

2. **Isolated Subprocess Code Verification (`code_eval.py`)**
   - Untrusted or model-generated Python snippets are first parsed statically with `ast.parse()`.
   - Test execution runs inside a temporary directory via `python -I` (isolated mode: ignores user site-packages and environment `PYTHONPATH`), stripped environment variables, and a hard `2.5s` execution timeout (`5.0s` max).

3. **Safe Local Directory Ingestion (`utility_suite.py`)**
   - `ingest_local_directory()` skips sensitive files and directories (`.env`, `.git`, SSH keys `id_rsa`/`id_ed25519`, `*.pem`, `*.key`, `*.pfx`, `credentials.json`, `secrets.json`, checkpoints, SQLite files, `node_modules`).

4. **Secret Management & Proxy Hygiene**
   - API keys and SMTP credentials (`GMAIL_APP_PASSWORD`, `HEARTBEAT_GIST_ID`, `HEARTBEAT_GH_TOKEN`, `GEMINI_API_KEY`, `XAI_API_KEY`) are loaded exclusively from ignored `.env` files or GitHub Actions Encrypted Secrets and are never written to git, checkpoints, telemetry, or public Gists.
   - Loopback telemetry calls bypass outbound proxy variables strictly for `127.0.0.1`, `localhost`, and `::1`.

5. **Data Provenance & Source Removal (`archive_db.py`)**
   - Every stored document tracks attribution metadata (`url`, `domain`, `published_at`, `fetched_at`, `license`, `content_hash`).
   - `POST /api/archive/remove` removes matching documents from SQLite FTS5, active `WebCorpus`, and crawl frontier while persisting `blocked_sources` tombstones.

## Reporting a Vulnerability
Please **do not** open a public GitHub Issue containing exploit payloads, credentials, or sensitive local file paths.
- Report security concerns privately via **GitHub Security Advisories** ("Report a vulnerability" under the repository's **Security** tab), or email the maintainer directly.
- Include steps to reproduce, affected module (`robots_crawler.py`, `code_eval.py`, `server_v2.py`, etc.), and impact assessment.
