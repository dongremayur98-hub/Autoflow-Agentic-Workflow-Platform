from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request
from langgraph.graph.state import CompiledStateGraph

from autoflow import audit, observability, workflows
from autoflow.auth import Actor, find_actor
from autoflow.models import Workflow

SEES_ALL = ("approver", "admin")


def get_graph(request: Request) -> CompiledStateGraph:
    return request.app.state.graph


Graph = Annotated[CompiledStateGraph, Depends(get_graph)]


async def current_actor(request: Request, authorization: str | None = Header(None)) -> Actor:
    scheme, _, key = (authorization or "").partition(" ")
    if not authorization:
        reason = "missing header"
    elif scheme.lower() != "bearer" or not key.strip():
        reason = "not a bearer token"
    else:
        actor = await find_actor(key.strip())
        if actor is not None:
            request.state.actor_name = actor.name
            observability.set_fields(actor=actor.name)
            return actor
        reason = "unknown key"
    await audit.record("auth_failed", reason=reason)
    raise HTTPException(401, "Invalid or missing API key", headers={"WWW-Authenticate": "Bearer"})


CurrentActor = Annotated[Actor, Depends(current_actor)]


async def require_role(actor: Actor, *roles: str, workflow_id: str | None = None) -> None:
    if actor.role not in roles:
        await audit.record("forbidden", workflow_id=workflow_id, actor=actor.name, needed=list(roles))
        raise HTTPException(403, "Your role can't do this")


async def ensure_visible(actor: Actor, workflow_id: str) -> Workflow:
    row = await workflows.get(workflow_id)
    # 404, not 403: a requester can't tell someone else's workflow from one that doesn't exist.
    if row is None or (actor.role not in SEES_ALL and row.owner_actor_id != actor.id):
        raise HTTPException(404, "Workflow not found")
    return row
