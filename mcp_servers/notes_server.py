import os
from datetime import datetime

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from sqlalchemy import Text, create_engine, func, or_, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

load_dotenv()

engine = create_engine(os.environ["DATABASE_URL"].replace("postgresql://", "postgresql+psycopg://", 1))
mcp = FastMCP("notes", log_level="WARNING")


class Base(DeclarativeBase):
    pass


class Note(Base):
    __tablename__ = "notes"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    body: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


def create_tables() -> None:
    Base.metadata.create_all(engine)


def get_note(session: Session, note_id: int) -> Note:
    note = session.get(Note, note_id)
    if note is None:
        raise ToolError(f"No note with id {note_id}")
    return note


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def search_notes(query: str = "") -> list[dict]:
    """Search saved notes by words in the title or body. An empty query lists the newest notes."""
    stmt = select(Note).order_by(Note.created_at.desc(), Note.id.desc()).limit(20)
    if query:
        stmt = stmt.where(or_(Note.title.ilike(f"%{query}%"), Note.body.ilike(f"%{query}%")))
    with Session(engine) as session:
        return [{"id": n.id, "title": n.title, "snippet": n.body[:200]} for n in session.scalars(stmt)]


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def read_note(note_id: int) -> dict:
    """Read one note in full by its id."""
    with Session(engine) as session:
        note = get_note(session, note_id)
        return {"id": note.id, "title": note.title, "body": note.body, "created_at": note.created_at.isoformat()}


@mcp.tool()
def save_note(title: str, body: str) -> dict:
    """Save a new note and return its id."""
    with Session(engine) as session:
        note = Note(title=title, body=body)
        session.add(note)
        session.commit()
        return {"id": note.id}


@mcp.tool(annotations=ToolAnnotations(destructiveHint=True))
def delete_note(note_id: int) -> dict:
    """Delete a note by its id."""
    with Session(engine) as session:
        session.delete(get_note(session, note_id))
        session.commit()
        return {"deleted": note_id}


if __name__ == "__main__":
    create_tables()
    mcp.run()
