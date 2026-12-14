---
name: milestone
description: Run one EDDIE change end to end with the agent roles, from the director's request to a pull request ready for human review. Use when the director asks for a new feature, fix or improvement ("implementa", "agrega", "corrige", "mejora").
---

# Milestone workflow

The human is the project director. Agents propose and execute; the director approves the issue and merges the PR. See `docs/AGENT_ROLES.md`.

1. **Plan** — delegate to the `planner` subagent: draft the issue (objetivo, alcance, restricciones, criterios de aceptación). Show it to the director. Create it with `gh api repos/aaacmsg/eddie/issues` only after they approve.
2. **Design** — if the change adds a component, dependency, external call, storage or tool, delegate to `architect` for a design note or ADR.
3. **Branch** — from an up-to-date `main`: `feat/*`, `fix/*`, `docs/*`, `chore/*` or `ci/*`.
4. **Implement** — the main session acts as developer. Small Conventional Commits. Every state change calls `tracking.log_decision`. Keep `src/eddie/runtime/*` free of `eddie` imports.
5. **Test** — delegate to `qa-tester`: one test per acceptance criterion, `python -m pytest`, browser walkthrough for UI changes. For UI changes also delegate to `ux-reviewer`.
6. **Review** — delegate to `code-reviewer` on `git diff origin/main...HEAD`. Fix every *bloqueante* and *importante* finding, or explain in the PR why not.
7. **Document** — delegate to `docs-writer`: changelog, AI log row, specs (`python scripts/gen_api_spec.py`), PR body from `.github/pull_request_template.md`.
8. **Pull request** — push and open the PR with `Closes #N`. Post the reviewer's report as a PR comment. Wait for CI (`devops` fixes it if red).
9. **Hand back** — tell the director what changed, how it was verified, what was not verified, and any decision taken without them. **Do not merge** unless the director explicitly orders it; then merge from their account after CI is green and note it in `specs/ai-log.md`.

## Commit identity
Agent commits carry the trailer `Co-Authored-By: Claude ...` (and `Claude-Session:` when available). Human commits have no agent trailer. See `docs/AGREEMENTS.md`.
