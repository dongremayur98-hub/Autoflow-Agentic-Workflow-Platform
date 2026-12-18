import re

from tests.conftest import ROOT


def test_dockerignore_keeps_secrets_and_host_state_out():
    lines = {line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines()}
    assert {".env", ".git", ".venv", "tests", "docs/superpowers"} <= lines


def test_dockerfile_is_multistage_and_non_root():
    text = (ROOT / "Dockerfile").read_text()
    assert len(re.findall(r"^FROM ", text, re.MULTILINE)) >= 2
    users = re.findall(r"^USER (\S+)", text, re.MULTILINE)
    assert users and users[-1] not in ("root", "0")
    assert "COPY .env" not in text and "GROQ_API_KEY" not in text


def test_compose_runs_migrations_before_api_and_worker():
    text = (ROOT / "docker-compose.yml").read_text()
    assert text.count("service_completed_successfully") >= 2
    assert re.search(r"RUN_EMBEDDED_WORKER:\s*[\"']0[\"']", text)
    assert not re.search(r"GROQ_API_KEY:\s*\S", text)
    assert "${POSTGRES_PASSWORD:?" in text


def test_notes_server_never_syncs_the_venv_at_start():
    # The MCP SDK passes servers only their listed env, so UV_NO_SYNC from the image never reaches this child.
    import json

    args = json.loads((ROOT / "mcp_servers.json").read_text())["notes"]["args"]
    assert "--no-sync" in args


def test_compose_does_not_require_a_dotenv_file_to_validate():
    text = (ROOT / "docker-compose.yml").read_text()
    assert "env_file: .env" not in text
    assert text.count("required: false") >= 2
