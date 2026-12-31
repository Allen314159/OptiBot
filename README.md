# kb-sync-bot

Daily Zendesk Help Center scraper, HTML-to-Markdown normalizer, and delta-sync uploader for OpenAI Vector Stores or Google Gemini File Search Stores.

> **Repo naming note:** Publish under a neutral/cryptic GitHub repository name (do **not** include "optisigns" in the repo name).

## Architecture & Chunking Strategy

1. **Scrape (`src/scraper.py`)**: Pulls published articles from `support.optisigns.com` via Zendesk Help Center API v2 (`per_page=100`, pagination, retry/backoff on 429/5xx). Defaults to `MAX_ARTICLES=50` (`0` = all) and seeds `YouTube` search hits so video setup docs are always included.
2. **Clean (`src/cleaner.py`)**: Strips scripts, styles, nav/footer/header/ad/widget elements (word-boundary token match so classes like `download`/`upload` are kept), converts YouTube/Vimeo iframes to links, preserves relative links, ATX headings, and fenced code block languages. Prepends `Article URL:` metadata so every retrieved chunk can cite canonical URLs.
3. **Chunking (`src/chunker.py`)**:
   - **OpenAI Vector Stores**: Static chunking, `800` tokens max, `150` token overlap — balances multi-step troubleshooting context with focused retrieval while cutting overlap duplication vs. the 800/400 default.
   - **Gemini File Search Stores**: `white_space_config`, `400` words max (validated `<= 512`), `80` words overlap — matches Gemini's whitespace word semantics while keeping procedure steps intact.
   - Local chunk counts are estimated and logged alongside `files_embedded`.
4. **Delta Sync (`src/state.py`)**: SHA-256 hashes normalized Markdown. Tracks `added`, `updated` (deletes stale remote doc then uploads new), and `skipped`. If `data/manifest.json` is absent or belongs to another store/provider (e.g., fresh container run), state is bootstrapped from remote store metadata.
5. **Assistant (`src/config.py`, `src/assistant.py`)**: Uses the verbatim OptiBot system prompt (`<= 5` bullets, up to `3` `Article URL:` lines). Auto-detects provider from `API_KEY` prefix (`sk-` -> OpenAI, `AIza` -> Gemini).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.sample .env         # Set API_KEY (never commit .env)
```

## Run Locally & With Docker

```bash
# Offline scrape + Markdown + delta check (no API key needed)
python main.py --dry-run

# Live sync (uploads delta to OpenAI or Gemini based on API_KEY)
python main.py

# Create/update OpenAI Assistant linked to the vector store
python main.py --ensure-assistant

# Sanity-check "How do I add a YouTube video?" and save transcript PNG
python scripts/sanity_check.py

# Docker (runs once and exits 0)
docker build -t kb-sync-bot .
docker run --rm -e API_KEY="$API_KEY" kb-sync-bot main.py
```

## Tests & Lint

```bash
pytest -v
ruff check .
```

## Daily Job Logs & Deployment

- **GitHub Actions**: [`.github/workflows/daily-sync.yml`](.github/workflows/daily-sync.yml) runs daily at `02:00 UTC`, caches `data/manifest.json`, and uploads `data/last_run.json` + `data/sync.log` as run artifacts.
  - Logs link: `https://github.com/<owner>/<cryptic-repo>/actions/workflows/daily-sync.yml` *(update after pushing)*
- **Cloud Cron Specs**: Ready configs in [`deploy/digitalocean-app.yaml`](deploy/digitalocean-app.yaml), [`deploy/render.yaml`](deploy/render.yaml), and [`deploy/railway.json`](deploy/railway.json).
- **Latest local run summary**: [`data/last_run.json`](data/last_run.json).

## Assistant Screenshot

![OptiBot sanity check](docs/assistant-screenshot.png)

*Set `API_KEY` and run `python scripts/sanity_check.py` (or screenshot Playground/AI Studio) to replace with a live assistant reply showing cited `Article URL:` lines.*
