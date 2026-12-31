# Security

## Design stance: no access key by default, optional auth for deployment

This is an assessment project. **Authentication is off by default** — a
reviewer clones the repo, runs `START.bat` / `./start.sh`, and the
dashboard works with zero credentials and zero setup hassle. For a real
deployment the operator can turn on the built-in API-key check
(`AUTH_ENABLED=1` + `AUTH_API_KEY`, sent as `X-API-Key` or Bearer;
`/health` and `/ready` stay open; failures are audit-logged). That is a
single shared key, not user accounts/RBAC. Do not expose this stack to
the internet as-is.

Before any real deployment the operator **must** add, at minimum:

- Authentication + authorisation (the optional API key above, or
  user accounts / SSO / reverse-proxy auth for anything multi-user).
- TLS (HTTPS) via a reverse proxy; HSTS is emitted when the app sees an
  HTTPS request/`X-Forwarded-Proto: https` with `TRUST_PROXY=1`.
- Network restriction (bind localhost / private network, firewall),
  `ALLOWED_HOSTS` set to the real hostname, `CORS_ORIGINS` narrowed.
- Backups, log shipping, and dependency-update automation.

The one credential-shaped setting that exists is `ARTICUL8_API_KEY`: an
optional key for the external Articul8 Bivia advisory service. It is
**not** project access control, is off unless the operator sets it, is
read from the environment only, is never committed/logged, and only a
compact feature summary (never raw document text) is sent to that
service. It does not gate viewing or running this project.

## Threat model (assessment scope)

Assets: uploaded documents, extracted text/fields, the database (SQLite/PostgreSQL).
Adversaries considered: malicious/corrupt uploads (zip bombs, macros,
active PDFs, image bombs), spreadsheet formula injection via exported
CSV, XSS through extracted text/filenames, path traversal, DNS
rebinding (host header), request flooding, secret leakage through logs
or the repo. Out of scope: authenticated-user attacks (no users),
internet-facing hardening beyond the checklist above, and any claim of
being "unhackable" — no such claim is made.

## Guards that are always on

- **Upload quarantine** (`status=quarantined`, never processed):
  extension allow-list + magic-byte sniffing; xlsx zip entry-count /
  uncompressed-size / decompression-ratio caps, traversal entry names,
  VBA macro / external-link / embedded OLE-ActiveX detection; legacy
  xls macro markers; PDF page/object caps, JavaScript/launch actions,
  embedded files; image pixel/frame caps checked from the header
  before decoding; binary/script CSV rejection; spreadsheet
  sheet/row/column caps. SHA-256 content hash stored; duplicate
  content flagged in processing metadata.
- **Request guard middleware**: host-header validation
  (`ALLOWED_HOSTS`), method allow-list, request-body size caps,
  per-IP rate limit (`RATE_LIMIT_PER_MINUTE`, upload exempt so a
  2000-file batch works), request timeout (upload/export exempt),
  `X-Forwarded-For` honoured only with `TRUST_PROXY=1`.
- **Response headers**: deny-all CSP for API JSON (`default-src 'none';
  sandbox; frame-ancestors 'none'`), CSP sandbox on original-file
  preview, `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy:
  no-referrer`, `Permissions-Policy` denying camera/mic/geo/payment/
  usb, COOP/CORP, `Cache-Control: no-store` on document data, HSTS on
  HTTPS. CORS is an explicit allow-list, no credentials, no wildcard.
- **Injection/XSS**: parameterised SQL everywhere (column allow-list
  for dynamic updates), React text rendering only (no
  `dangerouslySetInnerHTML`), extracted text shown as text, original
  spreadsheets/CSV served as attachments (PDF/images inline under CSP
  sandbox), CSV export formula-injection escaping (`= + - @` prefixed
  cells are neutralised), validation errors never echo submitted input,
  unhandled errors return a generic code with no stack trace.
- **Audit log**: clear-all, delete-selected, exports, quarantines and
  rate-limit hits are recorded (event/IP/counts only — never document
  content or secrets) in the `audit_log` table.
- **Secrets hygiene**: log redaction filter scrubs configured secret
  values and key-shaped strings; `.env` is gitignored; `.env.example`
  holds placeholders only; `scripts/security_scan.py` runs in CI.
- **Dependency guard**: CI runs `pip-audit` (backend), `npm audit`
  (frontend) and the secret scan. An audit tool finding nothing today
  is not a guarantee about tomorrow.

## Deployment checklist

1. Reverse proxy with TLS/HTTPS in front, `AUTH_ENABLED=1` + a strong
   `AUTH_API_KEY` (auth ON by default in production; this assessment
   build ships it off for zero-hassle review); add user/role-based
   access (RBAC) for multi-user use; app bound to
   localhost/private interface only. Compose already binds
   127.0.0.1, publishes no Postgres/Redis ports, requires
   `POSTGRES_PASSWORD` from the environment, and runs containers
   as non-root users (backend `appuser`, unprivileged nginx).
2. `ALLOWED_HOSTS=<your-host>`, `CORS_ORIGINS=<your-frontend-origin>`,
   `TRUST_PROXY=1` only if the proxy strips/sets `X-Forwarded-For`.
3. Lower `MAX_UPLOAD_MB` / `MAX_FILES_PER_UPLOAD` / rate limits to the
   real workload; keep quarantine caps.
4. Move SQLite/uploads to managed storage with backups; rotate any
   external-service key (`ARTICUL8_API_KEY`) on exposure.
5. Keep dependencies patched; watch pip-audit/npm audit output in CI.
6. If serving through the bundled nginx (Docker), verify its
   `client_max_body_size` is at least `MAX_UPLOAD_MB` (plus multipart
   overhead) and that proxy timeouts fit large uploads/exports, and
   that the static frontend responses carry the same security headers
   (CSP, `nosniff`, `X-Frame-Options`) as the API — do not assume the
   assessment defaults are production-tuned.
7. Cap total batch size as well as per-file size
   (`MAX_FILES_PER_UPLOAD` × `MAX_UPLOAD_MB` is the worst case a single
   request can stream to disk); size disk/quota and request timeouts
   for that worst case, and alert on quarantine/rate-limit audit events.
8. Treat document text as untrusted input to the local LLM: keep the
   grounding check and manual-review flagging on (LLM-filled financial
   fields are never auto-approved over rule failures), keep Ollama
   bound to localhost/private network only, and remember only compact
   feature summaries — never raw text — go to the optional Articul8
   service.
9. Secrets: real keys only via environment/secret manager, never in
   `.env.example` (placeholders only) or git history; rotate
   `AUTH_API_KEY` / `ARTICUL8_API_KEY` on any suspected exposure and
   re-run `scripts/security_scan.py` before publishing a fork.
10. Back up the database **and** the uploads directory together, and
    test a restore; a database-only backup loses the originals that
    reprocess/preview depend on.

## Responsible disclosure

Assessment context: report issues to the repository owner via GitHub
(private vulnerability reporting if enabled, otherwise an issue without
exploit details). No bounty is offered.

## Known dependency advisory

- **Pillow 13.0.0 / CVE-2026-137940** (ImageMath crash): the code never
  imports or calls `ImageMath`, so the vulnerable path is unreachable;
  risk assessed low. No fixed Pillow was installable from the package
  index at last check (13.1.0 absent), so CI `pip-audit` ignores this
  single CVE with a justification comment in `.github/workflows/ci.yml`.
  Upgrade the pin when a fixed release appears.

## Bandit SQL-string warnings (verified)

Bandit reports medium B608 warnings for f-string SQL in
`backend/app/db.py`. Each was checked: table/column names come only
from internal literals or an explicit allow-list, `IN (...)` clauses
contain only `?` placeholders, and every value is parameterised.
Verified-safe lines carry `# nosec B608` with the reason inline.
The two medium B310 `urlopen` warnings (Ollama client) are likewise
verified: `_host()` only allows http/https operator-configured URLs.
