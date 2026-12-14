"""The development roles in docs/AGENT_ROLES.md are backed by usable subagent definitions."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
AGENTS = ROOT / ".claude" / "agents"
ROLES = ("planner", "architect", "qa-tester", "ux-reviewer", "code-reviewer", "docs-writer", "devops")
KNOWN_TOOLS = {"Read", "Grep", "Glob", "Bash", "Edit", "Write", "WebFetch"}


def _front(path: Path) -> dict:
    m = re.match(r"^---\n(.*?)\n---\n(.+)", path.read_text(encoding="utf-8"), flags=re.S)
    assert m, f"{path.name}: missing YAML front matter"
    meta = yaml.safe_load(m.group(1))
    meta["_body"] = m.group(2)
    return meta


def test_every_role_has_a_subagent():
    for role in ROLES:
        meta = _front(AGENTS / f"{role}.md")
        assert meta["name"] == role
        assert len(meta["description"]) > 60 and "Use" in meta["description"]
        tools = {t.strip() for t in meta["tools"].split(",")}
        assert tools <= KNOWN_TOOLS, tools - KNOWN_TOOLS
        assert len(meta["_body"]) > 300


def test_reviewer_is_read_only():
    tools = {t.strip() for t in _front(AGENTS / "code-reviewer.md")["tools"].split(",")}
    assert not tools & {"Edit", "Write"}


def test_roles_doc_links_every_subagent_and_the_workflow():
    doc = (ROOT / "docs" / "AGENT_ROLES.md").read_text(encoding="utf-8")
    for role in ROLES:
        assert f".claude/agents/{role}.md" in doc
    skill = _front(ROOT / ".claude" / "skills" / "milestone" / "SKILL.md")
    assert skill["name"] == "milestone"
    for role in ROLES:
        if role not in ("architect", "devops", "ux-reviewer"):
            assert f"`{role}`" in skill["_body"]
