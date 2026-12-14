# Executed Phase 0 verification

Local audit on 27 November 2026 Windows, Python 3.13.9 and Node 25.4.0. No product changes, installs, lockfile edits, new migrations or destructive database commands.

| Working dir | Exact command or check | Result |
|---|---|---|
| backend | `.venv/Scripts/python.exe -m pytest -ra` | 481 passed, 0 failed, 0 skipped in 42.28 s. One warning from writing the pytest cache on Windows. |
| backend | `.venv/Scripts/python.exe -m ruff check .` | Passed. |
| backend | `.venv/Scripts/python.exe -m ruff format --check .` | Passed, 147 files already formatted. |
| backend | `.venv/Scripts/python.exe -m alembic heads` | One head, `m7_notification_cursor`. |
| backend | `.venv/Scripts/python.exe -` with Alembic `command.check(cfg)` and explicit test URL in `sqlalchemy.url` | No new upgrade operations detected. Autogenerate comparison does not prove every CHECK matches. |
| frontend | `npm.cmd run test` | 119 passed, 16 suites, 0 failed, 0 skipped. |
| frontend | `npm.cmd run lint` | Passed. |
| frontend | `npm.cmd run typecheck` | Passed. |
| frontend | `npm.cmd run build` | Passed. Warned about workspace-root inference from an existing root lockfile. |
| frontend | `npm.cmd run test:e2e -- --list` | 22 tests collected in six files across desktop and mobile. No browser tests executed. |
| frontend | `npm.cmd audit --omit=dev --json --fetch-retries=0 --fetch-timeout=8000` | Registry advisories request failed. No trustworthy vulnerability counts. |
| backend | `.venv/Scripts/python.exe -m pip show pip-audit` | Advisory scanner unavailable. No installation performed. |
| backend | `.venv/Scripts/python.exe -` with `app.openapi()` | API registration inspected locally without HTTP or database effects. |

## Isolation and limitations

`backend/tests/conftest.py` selects TEST_DATABASE_URL, rejects overlap with development settings, runs existing migrations only on that database, and rolls back each test using savepoint-joined sessions. Fixture providers are mocked and uploads use temporary storage. Initial database preflight timed out because the workspace PostgreSQL server was offline. After starting the existing server, a read-only preflight verified loopback address, a distinct URL, and `SELECT current_database()` returning `civicpulse_test`. PostgreSQL client DLLs came from the existing workspace binary installation. The runner used `APP_ENV=test`, `PSYCOPG_IMPL=python`, and an adjusted process PATH.

The existing Playwright config reuses ports 3000/8000 and defaults to development data. It creates test users. Run journeys only after a disposable DB, isolated ports and mock environment are available, with a fresh Next build cache. This baseline lists tests and leaves existing services/data alone. The generated Next build cache was retained. A representative production proxy, accessibility review with assistive technology, real model provider calls, load and backup/restore checks were outside the executed baseline. Prior local model observations are in the [evaluation report](../../output/model-evaluation/README.md).
