# Working agreements

Conventions for anyone (human or agent) working on EDDIE.

## Git workflow
- `main` is always runnable. Work happens on short-lived branches: `feat/*`, `fix/*`, `docs/*`, `chore/*`.
- One pull request per milestone (see `docs/PLAN.md`). The PR body says what changed, how it was verified, and known gaps.
- Commit messages: Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `refactor:`).
- Tests (`pytest`) must pass before merging. PRs are merged with a merge commit so the branch history stays visible.
- Never commit user data, trained models or the `workspace/` folder.
- **Issue first.** Every branch starts from a GitHub issue with acceptance criteria; the PR closes it (`Closes #N`).
- **The project director (human) decides every merge.** Agents open PRs and post their review as a comment; an agent only performs a merge when the director explicitly orders it, from the director's account, and the AI log records it.
- CI (`.github/workflows/ci.yml`) must be green before merging.

## Identifying human and agent work
- **Agent commits** carry the trailer `Co-Authored-By: Claude <noreply@anthropic.com>` and, when available, `Claude-Session: <url>`. In cloud sessions the commit author is `Claude <noreply@anthropic.com>`.
- **Human commits** have no agent trailer.
- **Issues** an agent implements are labelled `agente:claude`; issues registered after the fact are labelled `retroactivo`.
- **PRs** fill the *Autoría* section of `.github/pull_request_template.md`: which role implemented it, who reviewed it, and any decision the agent took without the director.
- Roles and phases: `docs/AGENT_ROLES.md`. Subagents: `.claude/agents/`. Workflow: `.claude/skills/milestone/SKILL.md`.

## Design agreements
1. **Deterministic agents compute; the LLM explains and routes.** Statistics, tests, recommendations and training are plain Python (reproducible, testable). The LLM (Qwen via Ollama) interprets intent, picks tools, and explains results. The app is fully usable with the LLM off.
2. **One tool registry, two front doors.** The same tool functions (`eddie.tools`) feed both the in-app assistant (Ollama tool calling) and the MCP server (for Claude Desktop, n8n, other agents).
3. **Everything is a logged decision.** Any action that changes project state (target, feature steps, strategy, training, export) writes to the decision log with actor (`user` / `eddie` / `llm`), rationale and payload.
4. **Feature engineering is declarative.** Steps are JSON-serializable dicts applied with Polars by a standalone runtime module (`eddie/runtime/features.py`) that is copied verbatim into exported Kedro projects, so train-time and production code are identical.
5. **Learned preprocessing lives inside the model pipeline** (imputation, scaling, encoding, cluster features), fitted per CV fold, to avoid leakage. Row-wise transforms live in feature steps.
6. **Two training engines, one interface.** `native` (scikit-learn / LightGBM / XGBoost, runs anywhere) and `pycaret` (when installed; Python <= 3.11). Both return the same leaderboard and run records.
7. **Local-first.** No data leaves the machine. The LLM is Ollama on localhost.

## Language
- Code, comments and technical docs: English.
- UI text: Spanish (the course audience); the assistant answers in the user's language.
- Course deliverables in Spanish: `specs/`, the AI development log, `CHANGELOG.md`, issues and PR descriptions.

## Environment notes (this dev machine)
- Windows Smart App Control blocks uv-managed Pythons and some freshly built native wheels. The local venv uses the system Python 3.14 (`C:\Python314`) with `scikit-learn==1.7.2` (newer builds have a blocked DLL).
- PyCaret requires Python <= 3.11, so the PyCaret engine is exercised in Docker (`docker/`).
