"""
Conversation memory. SQLite is enough for MVP; swap `DATABASE_URL`
for a Postgres DSN in production — no other code changes needed since
this goes through SQLAlchemy's async engine.
"""
import time
import uuid

from sqlalchemy import Column, Float, Integer, String, Text, select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config.settings import settings


class Base(DeclarativeBase):
    pass


class Message(Base):
    __tablename__ = "messages"
    id = Column(String, primary_key=True)
    session_id = Column(String, index=True)
    role = Column(String)  # "user" | "assistant"
    content = Column(Text)
    created_at = Column(Float)


class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(String, primary_key=True)
    session_id = Column(String, index=True)
    message_id = Column(String)
    rating = Column(Integer)
    comment = Column(Text, nullable=True)
    created_at = Column(Float)


engine = create_async_engine(settings.database_url, echo=False)
async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def add_message(session_id: str, role: str, content: str) -> str:
    msg_id = uuid.uuid4().hex
    async with async_session() as session:
        session.add(
            Message(id=msg_id, session_id=session_id, role=role, content=content, created_at=time.time())
        )
        await session.commit()
    return msg_id


async def get_history(session_id: str, limit: int = 10) -> list[dict]:
    async with async_session() as session:
        result = await session.execute(
            select(Message)
            .where(Message.session_id == session_id)
            .order_by(Message.created_at.desc())
            .limit(limit)
        )
        rows = result.scalars().all()
    rows.reverse()
    return [{"role": r.role, "content": r.content} for r in rows]


def format_history(history: list[dict]) -> str:
    if not history:
        return "(no prior turns)"
    return "\n".join(f"{h['role']}: {h['content']}" for h in history)


async def add_feedback(session_id: str, message_id: str, rating: int, comment: str | None):
    async with async_session() as session:
        session.add(
            Feedback(
                id=uuid.uuid4().hex,
                session_id=session_id,
                message_id=message_id,
                rating=rating,
                comment=comment,
                created_at=time.time(),
            )
        )
        await session.commit()
