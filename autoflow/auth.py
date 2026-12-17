import asyncio
import hashlib
import secrets
import sys
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from autoflow.db import Actor as ActorRow
from autoflow.db import engine

ROLES = ("requester", "approver", "admin")


@dataclass(frozen=True)
class Actor:
    id: int
    name: str
    role: str


def generate_key() -> str:
    return "af_" + secrets.token_urlsafe(32)


# A plain SHA-256 is enough: the key is 256 random bits, so there is nothing to brute-force.
def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


async def create_actor(name: str, role: str) -> tuple[Actor, str]:
    name = name.strip()
    if not name:
        raise ValueError("An actor name can't be blank")
    # The CLI records its decisions as "cli"; an API actor with that name could pose as the local operator.
    if name.lower() == "cli":
        raise ValueError("The name 'cli' is reserved for the local operator")
    if role not in ROLES:
        raise ValueError(f"Unknown role {role!r}. Roles: {', '.join(ROLES)}")
    key = generate_key()
    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            row = ActorRow(name=name, role=role, key_hash=hash_key(key))
            session.add(row)
            await session.commit()
            return Actor(row.id, row.name, row.role), key
    except IntegrityError:
        raise ValueError(f"An actor named {name!r} already exists") from None


async def find_actor(key: str) -> Actor | None:
    async with AsyncSession(engine) as session:
        row = await session.scalar(select(ActorRow).where(ActorRow.key_hash == hash_key(key)))
        return Actor(row.id, row.name, row.role) if row else None


async def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[0] != "create":
        print(f"Usage: python -m autoflow.auth create <name> <{'|'.join(ROLES)}>")
        return 2
    try:
        actor, key = await create_actor(argv[1], argv[2])
    except ValueError as e:
        print(e)
        return 1
    finally:
        await engine.dispose()
    print(f"API key for {actor.name} ({actor.role}): {key}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
