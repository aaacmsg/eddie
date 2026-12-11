# EDDIE: agent context

Read first: `docs/PLAN.md` (milestones + status), `docs/AGREEMENTS.md` (workflow + design rules), `docs/ARCHITECTURE.md`, `docs/HANDOFF.md` (latest state, open questions).

## Commands
- Local venv (Windows, system Python 3.14): `.venv/Scripts/python.exe`
- Tests: `.venv/Scripts/python.exe -m pytest`
- App: `.venv/Scripts/python.exe -m streamlit run app.py`
- MCP server (stdio): `.venv/Scripts/python.exe -m eddie.mcp_server`
- Docker (PyCaret engine): `docker compose -f docker/compose.yml up --build`

## Rules
- Branch per milestone, PR into `main`, Conventional Commits.
- Keep `src/eddie/runtime/*` free of `eddie` imports: they are copied into Kedro exports.
- Pandas code must stay compatible with pandas 2.1 / numpy 1.26 / scikit-learn 1.4 (PyCaret pins).
- Any state-changing action must call `tracking.log_decision`.
- Do not pin scikit-learn above 1.7.2 on the dev machine (Smart App Control blocks newer DLLs).
