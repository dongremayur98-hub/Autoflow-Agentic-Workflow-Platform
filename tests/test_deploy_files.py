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
