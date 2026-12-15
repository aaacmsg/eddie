"""MCP server: exposes EDDIE's agents as standard tools.

Clients (Claude Desktop / Claude Code, n8n's MCP Client node, other agents) can create
projects from local files or databases and drive the whole EDA → model flow.

    python -m eddie.mcp_server            # stdio
    python -m eddie.mcp_server --http     # streamable HTTP on 127.0.0.1:8765/mcp
"""

from __future__ import annotations

import argparse
import inspect
import typing

from eddie import tools
from eddie.ingest import load_file, load_sql, redact_url
from eddie.project import Project

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

INSTRUCTIONS = (
    "EDDIE (Exploratory Data Analysis & Intelligence Engine). Typical flow: create_project_from_file or "
    "create_project_from_sql -> dataset_overview -> list_insights -> suggest_target/set_target -> "
    "suggest_features/add_feature -> recommend_strategy/update_strategy -> train_models -> finalize_model -> "
    "explain_model -> export_kedro. Every tool except project creation needs project_id."
)


def _wrap(t: tools.Tool):
    hints = typing.get_type_hints(t.fn)
    params = [inspect.Parameter("project_id", inspect.Parameter.KEYWORD_ONLY, annotation=str)]
    for name, p in list(inspect.signature(t.fn).parameters.items())[1:]:
        if name == "actor":
            continue
        params.append(p.replace(kind=inspect.Parameter.KEYWORD_ONLY, annotation=hints.get(name, str)))

    def handler(**kwargs):
        pid = kwargs.pop("project_id")
        try:
            project = Project.load(pid)
        except FileNotFoundError as exc:
            return {"error": str(exc), "projects": [p["id"] for p in Project.list_all()]}
        return tools.call(t.name, project, kwargs, actor="mcp")

    handler.__name__ = t.name
    handler.__signature__ = inspect.Signature(params)
    handler.__annotations__ = {p.name: p.annotation for p in params}
    return handler


def ask_agent_impl(project_id: str, question: str, agent: str = "") -> dict:
    from eddie.llm import agents as A
    from eddie.llm.orchestrator import available
    from eddie.llm.supervisor import Supervisor

    try:
        project = Project.load(project_id)
    except FileNotFoundError as exc:
        return {"error": str(exc), "projects": [p["id"] for p in Project.list_all()]}
    if agent and agent not in A.SPECIALISTS:
        return {"error": f"Unknown agent '{agent}'", "agents": sorted(A.SPECIALISTS)}
    ok, msg = available()
    if not ok:
        return {"error": msg}
    sup = Supervisor(project, decisions="off")
    if agent:
        sup.plan = lambda text: {"agents": [agent], "backend": "mcp", "confidence": 1.0}
    res = sup.chat([{"role": "user", "content": question}])
    return {"reply": res.reply, "error": res.error, "agents": res.agents, "review": res.review,
            "tools": [{"agent": ev.get("agent"), "tool": ev["tool"], "args": ev["args"]} for ev in res.events]}


def build_server() -> _Server:
    server = _Server("eddie", instructions=INSTRUCTIONS)

    @server.tool()
    def list_projects() -> list[dict]:
        """List EDDIE projects (id, name, target, task, current step)."""
        return Project.list_all()

    @server.tool()
    def create_project_from_file(path: str, name: str = "") -> dict:
        """Create a project from a local CSV / Parquet / Excel / JSON file path."""
        df = load_file(path)
        p = Project.create(name or path.replace("\\", "/").rsplit("/", 1)[-1], df, {"type": "file", "path": path})
        return {"project_id": p.id, "rows": df.height, "columns": df.columns}

    @server.tool()
    def create_project_from_sql(url: str, table: str = "", query: str = "", name: str = "") -> dict:
        """Create a project from a database table or a SELECT query (SQLAlchemy URL)."""
        df = load_sql(url, table or None, query or None)
        p = Project.create(name or table or "sql-query", df,
                           {"type": "sql", "url": redact_url(url), "table": table, "query": query})
        return {"project_id": p.id, "rows": df.height, "columns": df.columns}

    @server.tool()
    def export_kedro(project_id: str, run_id: str = "") -> dict:
        """Export the project (feature steps + chosen model) as a production-ready Kedro project (zip path)."""
        from eddie import exporter

        p = Project.load(project_id)
        path = exporter.export_kedro(p, run_id or p.best_run_id)
        return {"zip": str(path)}

    @server.tool()
    def ask_agent(project_id: str, question: str, agent: str = "") -> dict:
        """Ask EDDIE's multi-agent assistant (local Ollama model) a question about a project. agent: datos,
        features, modelado or explicador; empty lets the supervisor choose. Returns the reply, the agents
        that worked, the tools they called and the reviewer's verdict on the figures."""
        return ask_agent_impl(project_id, question, agent)

    for t in tools.REGISTRY.values():
        server.add_tool(_wrap(t), name=t.name, description=t.description)
    return server


def main() -> None:
    ap = argparse.ArgumentParser(description="EDDIE MCP server")
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    server = build_server()
    if a.http:
        try:
            server.run("streamable-http", host=a.host, port=a.port)
        except TypeError:  # mcp 1.x configures host/port on settings
            server.settings.host, server.settings.port = a.host, a.port
            server.run("streamable-http")
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
