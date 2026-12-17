# Security Audit Report: Wedora AI

| | |
|---|---|
| Date | 2026-12-17 |
| Scope | Working tree (tracked, untracked and ignored files) and full Git history (1 commit, all branches) |
| Tools | Gitleaks 8.30.1 (`git` and `dir` modes, redacted output), `git grep` / `git log -p` pattern searches, `git check-ignore`, SQLite inspection |
| Result | **No real credentials or personal data are committed, now or in history.** Hygiene fixes applied, and a stray tracked file was removed from tracking. |

No secret values appear in this report. Where a value had to be inspected, it was masked or compared by hash.

## 1. Findings

| # | Severity | Finding | Status |
|---|---|---|---|
| W1 | Low | A stray, empty Chroma database is tracked at `Settings(google_model=…, …)/…/chroma.sqlite3`. An earlier version of the code passed the whole `Settings` object as the path. Current code uses `PROJECT_ROOT / settings.chroma_persist_dir`, so the bug is fixed. The DB has 0 embeddings and the folder name holds no secret, because `google_api_key` is `repr=False`. | **Fixed**: removed from Git tracking (`git rm --cached`, staged); local copy kept and ignored |
| W2 | Low | `.gitignore` did not cover `.env.*`, keys or certificates, logs, `node_modules/`, `.next/` or `.DS_Store` at the root. | **Fixed** |
| W3 | Low | `.env.example` did not list `FRONTEND_ORIGIN`, which `app/api/server.py` reads. | **Fixed** (placeholder added) |
| W4 | Info | Gitleaks flags `tests/test_streamlit_app.py:30` in commit `874d093`. It is a fake key inside an error-message fixture. | False positive; recorded in `.gitleaksignore` |
| W5 | Info | `tests/test_config.py` and other tests use `AIza…`/`test-key` strings. These are deliberate fakes that check the key never appears in `repr(settings)`. They do not match the real key. | False positive; no action |
| W6 | Info | `.env` holds a real `GOOGLE_API_KEY`. It is ignored, has never been committed, and is loaded only through `load_settings()`. | No action needed |
| W7 | Low | `.env` and `frontend/.env.local` are mode `644` (readable by other local users). | Manual: `chmod 600 .env frontend/.env.local` |
| W8 | Info | `frontend/.next/` build output contains a Next.js-generated ID that Gitleaks flags. It is ignored and never committed. | No action |
| W9 | Info | Commit metadata (author name and personal email) is public on GitHub. This is inherent to Git, not a file leak. | Manual, optional (see section 5) |

### Checks with no findings

- Hardcoded API keys, passwords or tokens in source, YAML, TOML, JSON or docs: none (only the test fakes above).
- Database connection strings, AWS keys, private keys, service-account JSON: none.
- Absolute local paths (`/Users/…`, `Downloads/`, `OneDrive`, `Google Drive`): none in tracked files or history.
- Email addresses, phone numbers, personal names in tracked files: none.
- `.env` files ever committed: none. Only `.env.example` and `frontend/.env.local.example` are tracked, and they hold placeholders.
- `.streamlit/config.toml` (tracked) holds only theme settings and `showErrorDetails = "none"`. `.streamlit/secrets.toml` is ignored.
- Configuration: `app/config/settings.py` reads every value from environment variables, fails fast if `GOOGLE_API_KEY` is missing, and keeps the key out of `repr`. CORS origins come from `FRONTEND_ORIGIN`.

## 2. Files modified

| File | Change |
|---|---|
| `.gitignore` | Appended rules for `.env.*` (templates kept), `.envrc`, keys and certificates, credential JSON files, logs, `*.sqlite3`, `chroma_db/`, the stray `Settings(*/` folder, `node_modules/`, `.next/`, coverage output, `.DS_Store` and editor folders. No existing rule was removed. |
| `.env.example` | Added a "placeholders only" header comment and `FRONTEND_ORIGIN=http://localhost:3000`. |
| `.gitleaksignore` | New. Records the reviewed false positive (W4) so Gitleaks runs clean. |
| `Settings(…)/chroma.sqlite3` | Removed from the Git index (staged deletion). The local file is kept and is now ignored. |
| `SECURITY_AUDIT_REPORT.md` | This report (new). |

No application code was changed. No local files were deleted. Git history was not modified. Nothing was committed or pushed.

## 3. Validation

| Check | Result |
|---|---|
| Gitleaks on full Git history (with `.gitleaksignore`) | No leaks found |
| Gitleaks on tracked files only | No leaks found |
| `.env` files tracked | None. `.env` and `frontend/.env.local` are ignored. |
| `.env.example` templates | Placeholders only (`GOOGLE_API_KEY=` empty); still tracked and not ignored |
| Tracked files matching the new ignore rules | None (the stray `chroma.sqlite3` is staged for removal) |
| App start from environment | `load_settings()` loads `GOOGLE_API_KEY` from the environment; the key does not appear in `repr(settings)` |
| `tests/test_config.py` | 4 passed |
| `git status` | `.gitignore` and `.env.example` modified; `.gitleaksignore` and this report added; only the stray file's removal is staged |

## 4. Remediation summary

Secret handling in the code is already sound: environment-only configuration, a fail-fast check for a missing key, and a regression test that keeps the key out of logs and `repr`. This audit widened `.gitignore`, completed `.env.example`, recorded a reviewed false positive for Gitleaks, and found one leftover tracked artifact from an old path bug.

## 5. Remaining items for manual attention

1. **Stray Chroma DB:** it is now staged for removal from Git. Commit to apply it. It stays in the existing commit, but it is empty. Delete the local `Settings(…)` folder if you no longer need it.
2. **Tighten local file modes (optional):** `chmod 600 .env frontend/.env.local`.
3. **Commit email (optional):** use a GitHub no-reply address for future commits and enable "Block command line pushes that expose my email". Changing existing commits needs a history rewrite, which needs your explicit approval and a force-push.
4. **Add secret scanning to CI (recommended):** this repo has no CI workflow. Add a Gitleaks step (it will pick up `.gitleaksignore`) and enable GitHub secret scanning with push protection.
5. **Key rotation:** not required, because the real key was never committed. Rotate it if `.env` was ever shared, zipped or synced to cloud storage.
