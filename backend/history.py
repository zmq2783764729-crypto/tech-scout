"""每次研究完成后，将原问题和完整报告作为一轮原子保存。"""

import os
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from sqlalchemy import JSON, Column, ForeignKey, Integer, MetaData, String, Table, Text, create_engine, func, select

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
metadata = MetaData()
conversations = Table("conversations", metadata,
    Column("id", String(36), primary_key=True),
    Column("owner", String(64), nullable=False, index=True),
    Column("title", String(100), nullable=False),
)
turns = Table("turns", metadata,
    Column("id", Integer, primary_key=True),
    Column("conversation_id", ForeignKey("conversations.id"), nullable=False, index=True),
    Column("question", Text, nullable=False),
    Column("report", JSON, nullable=False),
)


def create_database(url=None):
    url = url or os.getenv("TECH_SCOUT_DATABASE_URL")
    if not url:
        folder = ROOT / "data/history"
        folder.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{folder / 'chat.sqlite3'}"
    return create_engine(url, hide_parameters=True, pool_pre_ping=True)


class History:
    def __init__(self, engine):
        self.engine = engine

    def list_chats(self, owner):
        # 只查目录，选中会话后再加载包含引用原文的报告。
        latest = func.max(turns.c.id)
        query = (select(conversations.c.id, conversations.c.title)
                 .join(turns).where(conversations.c.owner == owner)
                 .group_by(conversations.c.id, conversations.c.title).order_by(latest.desc()))
        with self.engine.connect() as db:
            return [dict(row) for row in db.execute(query).mappings()]

    def read(self, owner, chat_id):
        query = (select(turns.c.id, turns.c.question, turns.c.report)
                 .join(conversations).where(conversations.c.owner == owner,
                                            conversations.c.id == chat_id).order_by(turns.c.id))
        with self.engine.connect() as db:
            return [dict(row) for row in db.execute(query).mappings()]

    def exists(self, owner, chat_id):
        with self.engine.connect() as db:
            return db.scalar(select(conversations.c.id).where(
                conversations.c.owner == owner, conversations.c.id == chat_id)) is not None

    def save(self, owner, chat_id, question, report):
        with self.engine.begin() as db:
            if chat_id is None:
                chat_id = str(uuid4())
                db.execute(conversations.insert().values(id=chat_id, owner=owner, title=question[:80]))
            elif not db.scalar(select(conversations.c.id).where(
                    conversations.c.owner == owner, conversations.c.id == chat_id).with_for_update()):
                raise LookupError("会话不存在")
            db.execute(turns.insert().values(conversation_id=chat_id, question=question,
                                             report=report.model_dump(mode="json")))
        return chat_id
