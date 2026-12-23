# Self-Hosted SearXNG Setup Guide (Phase 2.7)

## 1. What SearXNG Is & Why We Use It
SearXNG is a free, open-source metasearch engine with an official JSON API (`/search?format=json`). We use it instead of:
- paid search APIs (SerpAPI, Bing API, etc.), and
- brittle HTML scraping of Google/Bing pages against terms of service.

SearXNG is **strictly optional**. Because this development laptop has `7.62 GB` total RAM and limited free disk space, we recommend running SearXNG either:
1. on a separate lightweight machine / VPS, or
2. temporarily in Docker only when actively testing general web search.

When `DISCOVERY_SEARXNG_BASE_URL` is empty, `GET /api/jobs/discovery/capabilities` explicitly reports:
`general_web_search_configured: false`, `search_provider_status: "not_configured"`.

## 2. Minimal Docker Deployment (Separate Host or Temporary Local Run)

Create a `searxng/settings.yml` enabling JSON output:

```yaml
use_default_settings: true
server:
  secret_key: "REPLACE_WITH_RANDOM_LONG_SECRET"
  limiter: true
  image_proxy: false
search:
  formats:
    - html
    - json
```

Run SearXNG behind HTTPS (e.g., Caddy/Nginx TLS reverse proxy on a remote host):

```bash
docker run -d --name searxng \
  -p 127.0.0.1:8080:8080 \
  -v "$(pwd)/searxng:/etc/searxng:rw" \
  --memory=512m \
  searxng/searxng:latest
```

> **Resource footprint:** ~150–400 MB RAM idle, ~500 MB–1 GB image disk space. Keep `--memory=512m` capped on low-RAM hosts.

## 3. Application Configuration (`.env`)

AutonomousJobHunter requires **HTTPS** for `DISCOVERY_SEARXNG_BASE_URL`:

```env
DISCOVERY_SEARXNG_BASE_URL=https://search.your-domain.example
DISCOVERY_SEARXNG_LANGUAGE=en
DISCOVERY_SEARXNG_CATEGORIES=general
DISCOVERY_SEARXNG_TIMEOUT_SECONDS=12.0
```

## 4. Connectivity Test & Troubleshooting

1. Verify JSON format directly:
   `curl "https://search.your-domain.example/search?q=python+developer+jobs&format=json&pageno=1"`
2. Verify through the authenticated backend diagnostic endpoint:
   `GET /api/jobs/discovery/capabilities?check_provider=true`

Common issues:
- **`403 Forbidden` on `/search?format=json`**: JSON format is disabled in `settings.yml` (`search.formats` must include `json`).
- **`UnsafeRequestURLError` (HTTP scheme)**: `DISCOVERY_SEARXNG_BASE_URL` must use `https://` and must not point to `localhost` or private RFC1918 IPs (SSRF protection).
- **`429 Too Many Requests` / empty results**: Upstream engines rate-limited the SearXNG instance; enable `limiter: true` and reduce `DISCOVERY_MAX_QUERIES_PER_RUN`.
- **Timeouts**: Increase `DISCOVERY_SEARXNG_TIMEOUT_SECONDS` (up to `60.0`) or check outbound DNS/firewall rules.
