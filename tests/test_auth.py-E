import pytest
from sqlalchemy import text

from autoflow import auth
from autoflow.db import engine

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
async def empty_actors(database):
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE actors, workflows CASCADE"))


async def test_key_is_not_stored_in_clear():
    _, key = await auth.create_actor("ann", "admin")
    async with engine.connect() as conn:
        stored = (await conn.execute(text("SELECT key_hash FROM actors WHERE name = 'ann'"))).scalar()
    assert stored != key
    assert stored == auth.hash_key(key)


async def test_find_actor_by_key():
    actor, key = await auth.create_actor("ann", "approver")
    assert await auth.find_actor(key) == actor
    assert (actor.name, actor.role) == ("ann", "approver")


async def test_unknown_key_finds_nothing():
    assert await auth.find_actor(auth.generate_key()) is None


async def test_unknown_role_is_rejected():
    with pytest.raises(ValueError):
        await auth.create_actor("ann", "root")


async def test_duplicate_name_is_rejected():
    await auth.create_actor("ann", "admin")
    with pytest.raises(ValueError):
        await auth.create_actor("ann", "requester")


async def test_cli_create_prints_key_once(capsys):
    assert await auth.main(["create", "ann", "approver"]) == 0
    out = capsys.readouterr().out
    key = out.split()[-1]
    assert out.count(key) == 1
    actor = await auth.find_actor(key)
    assert actor is not None and actor.name == "ann"


async def test_cli_usage_error(capsys):
    assert await auth.main(["create", "ann"]) == 2


@pytest.mark.parametrize("name", ["", "   ", "\t\n"])
async def test_blank_name_is_rejected(name):
    with pytest.raises(ValueError, match="blank"):
        await auth.create_actor(name, "admin")


@pytest.mark.parametrize("name", ["cli", " cli ", "CLI"])
async def test_cli_name_is_reserved(name):
    with pytest.raises(ValueError, match="reserved"):
        await auth.create_actor(name, "admin")


async def test_name_is_stored_stripped():
    actor, _ = await auth.create_actor("  ann ", "admin")
    assert actor.name == "ann"
