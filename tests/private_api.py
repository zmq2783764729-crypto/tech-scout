"""接口测试使用临时数据库、独立签名密钥和真实 JWT 认证。"""
import os
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.core.token import create_access_token
from backend.database import connection
from backend.database.base import Base
from backend.main import create_app
from backend.models import User
from backend.router import knowledge


class PrivateApiCase(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="techscout-api-"))).resolve()
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.engine = create_engine(f"sqlite:///{self.root / 'private.db'}")
        self.addCleanup(self.engine.dispose)
        Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False, autoflush=False)
        with self.sessions.begin() as db:
            for uid in (1, 2):
                db.add(User(id=uid, username=f"tester{uid}", password_hash="unused"))
        self.enterContext(patch.object(connection, "SessionLocal", self.sessions))
        self.enterContext(patch.object(knowledge, "SessionLocal", self.sessions))
        self.enterContext(patch.object(knowledge, "RAW_ROOT", self.raw))
        self.enterContext(patch.dict(os.environ, {
            "EMBEDDING_MODEL": "test", "TECHSCOUT_LANGFUSE_ENABLED": "false",
        }))
        self.enterContext(patch("backend.core.token.SECRET_KEY", token_urlsafe(48)))
        self.app = create_app()
        self.client = await self.connect(1)

    async def connect(self, uid=None):
        headers = {"Authorization": f"Bearer {create_access_token(uid)}"} if uid else {}
        return await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test", headers=headers,
        ))

    async def create_chat(self, title="研究"):
        response = await self.client.post("/api/chats", json={"title": title})
        self.assertEqual(response.status_code, 201)
        return "/api/chats/" + response.json()["id"]
