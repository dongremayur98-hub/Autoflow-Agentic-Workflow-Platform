# Autoflow: Agentic Workflow Platform

An AI platform that takes a business request, plans it, gets human approval, and runs multi-step workflows with tools. Stack: Python 3.12, LangChain (LLM layer), LangGraph (orchestration, state, human approval), MCP (external tools), FastAPI (API), PostgreSQL (persistence).

## Working with the user
- The user is learning while building. Explain each concept, and which course pattern it mirrors, **before** writing code. Write one file at a time.
- Keep comments to a minimum. Comment only a non-obvious *why* in one line; never restate what the code does. Explanations go in the chat, not in the code.
- **Keep this file current.** After every change that adds or alters a convention, command, dependency, file in the layout, tool or plugin, or finishes a phase, update CLAUDE.md in the same step.
- Code style follows https://github.com/techsimpluslearning/langgraph_course_2026: flat, readable files; a Pydantic state class; nodes as plain functions that return partial dicts; graph wiring written out with `add_node`, `add_edge` and `add_conditional_edges`. No clever abstractions.

## Conventions
- **LLM:** always use `init_chat_model(os.environ["LLM_MODEL"])` from `langchain.chat_models`. Never hard-code a provider class like `ChatGroq`. `LLM_MODEL` is `provider:model`; the default is `groq:openai/gpt-oss-20b`.
- **Structured output:** `llm.with_structured_output(Model, method="json_schema")`. Groq's default tool-calling mode can return `None` with gpt-oss. Check for `None` with an `if`, not `assert`.
- **Config:** read secrets and settings from `.env` with python-dotenv. Keep `.env.example` in sync when adding a variable.
- **DB:** SQLAlchemy 2.x with the psycopg 3 driver. `DATABASE_URL` in `.env` is `postgresql://...`; change it to `postgresql+psycopg://` for SQLAlchemy.
- **No side effects at import:** importing a module must not create tables, seed data, or start an `input()` loop.
- **The graph is built once** in `autoflow/graph.py` and imported by the entry points: `main.py` (CLI) and `autoflow/api.py` (FastAPI).
- Every workflow uses its own `thread_id` (the workflow id). Never hard-code one.

## Layout (target)
```
autoflow/  __init__.py config.py state.py prompts.py nodes.py graph.py tools.py mcp_client.py db.py api.py
mcp_servers/notes_server.py
main.py    # CLI entry point
tests/     conftest.py (placeholder env vars) test_graph.py
docs/superpowers/plans/   # one plan per phase
```
Built so far: config, state, prompts, nodes, graph, main.py, tests.

## Graph (phase 1)
`plan → approve → execute (loops once per step) → END`. `approve` pauses with `interrupt({"request", "plan"})`; resume with `Command(resume=answer)`: `yes`/`y` runs, `no`/`n` ends, any other text is feedback and goes back to `plan`.

## Testing
- Tests swap the model with `monkeypatch.setattr(autoflow.nodes, "llm", FakeLLM(...))` (see `tests/test_graph.py`); they never call a real LLM.
- `[tool.pytest.ini_options] pythonpath = ["."]` lets tests import `autoflow` without installing it.

## Commands
- Install a dependency: `uv add <pkg>`
- Run the CLI: `uv run python main.py`
- Run the API (from phase 3): `uv run uvicorn autoflow.api:app --reload`
- Tests: `uv run pytest`
- Type check: `uv run pyright`
- Postgres (Homebrew): `brew services start|stop postgresql@16`; database `autoflow`

## Dependencies
- Runtime: langchain, langgraph, langchain-groq, pydantic, python-dotenv, sqlalchemy, psycopg[binary]
- Dev: pytest, pyright (configured under `[tool.pyright]` in pyproject.toml to use `.venv`)

## Claude Code plugins (project scope, in `.claude/settings.json`)
- **context7:** look up current LangChain/LangGraph/FastAPI docs before writing code against them; these APIs change often.
- **superpowers:** use `writing-plans` before each phase, `test-driven-development` for features, `systematic-debugging` for failures.
- **pyright-lsp:** live type checking; needs `pyright-langserver` on PATH (installed with `uv tool install pyright`).
- Decided against: ECC (everything-claude-code). It is too large and overlaps with superpowers.

## Phases
0 setup ✅ · 1 core graph in the CLI (plan → approve → execute) ✅ code + tests; live Groq run pending · 2 Postgres checkpointer + history · 3 FastAPI · 4 MCP tools · 5 retries and recovery · 6 tests and logging
