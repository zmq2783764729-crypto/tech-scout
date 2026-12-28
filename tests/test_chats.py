import unittest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database.base import Base
from backend.database.connection import get_db
from backend.main import create_app
from backend.models import Message


class ChatTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", poolclass=StaticPool,
                               connect_args={"check_same_thread": False})
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        self.session = sessionmaker(engine, expire_on_commit=False, autoflush=False)

        def test_db():
            with self.session() as db:
                yield db

        app = create_app()
        app.dependency_overrides[get_db] = test_db
        self.client = self.enterContext(TestClient(app))

    def login(self, username):
        data = {"username": username, "password": "test-password"}
        self.assertEqual(self.client.post("/api/auth/register", json=data).status_code, 201)
        result = self.client.post("/api/auth/login", json=data)
        self.assertEqual(result.status_code, 200)
        return {"Authorization": "Bearer " + result.json()["access_token"]}

    def test_chat_lifecycle_and_isolation(self):
        alice, bob = self.login("alice"), self.login("bob")
        created = self.client.post("/api/chats", json={"title": "RAG"}, headers=alice)
        self.assertEqual(created.status_code, 201)
        chat_id = created.json()["id"]
        url = f"/api/chats/{chat_id}"
        self.assertEqual(self.client.get("/api/chats", headers=alice).json(), [created.json()])
        self.assertEqual(self.client.get("/api/chats", headers=bob).json(), [])
        self.assertEqual(self.client.get(url + "/messages", headers=alice).json(), [])

        with self.session.begin() as db:
            db.add(Message(conversation_id=chat_id, role="user", content="提问"))
            db.add(Message(conversation_id=chat_id, role="assistant", content="回答"))

        self.assertEqual(self.client.get(url + "/messages", headers=bob).status_code, 404)
        self.assertEqual(self.client.patch(url, json={"title": "x"}, headers=bob).status_code, 404)
        self.assertEqual(self.client.delete(url, headers=bob).status_code, 404)
        messages = self.client.get(url + "/messages", headers=alice).json()
        self.assertEqual([m["content"] for m in messages], ["提问", "回答"])
        renamed = self.client.patch(url, json={"title": " 新标题 "}, headers=alice)
        self.assertEqual(renamed.json()["title"], "新标题")
        self.assertEqual(self.client.delete(url, headers=alice).status_code, 204)
        self.assertEqual(self.client.get(url + "/messages", headers=alice).status_code, 404)
        with self.session() as db:
            self.assertIsNone(db.scalar(select(Message.id)))

    def test_auth_and_validation(self):
        self.assertEqual(self.client.get("/api/chats").status_code, 401)
        for route in ("register", "login"):
            result = self.client.post(f"/api/auth/{route}", json={"username": "alice", "password": "abc12"})
            self.assertEqual(result.status_code, 422)
            self.assertNotIn("abc12", result.text)
        headers = self.login("alice")
        for title in ("   ", "x" * 101):
            result = self.client.post("/api/chats", json={"title": title}, headers=headers)
            self.assertEqual(result.status_code, 422)
