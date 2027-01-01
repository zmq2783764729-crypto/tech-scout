import asyncio
import json
import os
from unittest.mock import patch

import httpx
from openai.types.completion_usage import CompletionUsage

from agent.direct import DirectAnswer
from agent.telemetry import Trace, record_usage, span
from agent.tools.registry import build_tools
from backend.observability import summarize
from backend.trace_export import export_trace, otlp_payload
from private_api import PrivateApiCase
from test_direct import reply


class TraceTests(PrivateApiCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.path = await self.create_chat() + "/research"
        self.enterContext(patch.dict(os.environ, {
            "TECHSCOUT_LANGFUSE_ENABLED": "false",
            "TECHSCOUT_PRICING_USD": '{"demo":{"input":1,"output":2}}',
            "DIRECT_API_KEY": "secret-key", "DIRECT_MODEL": "demo",
            "DIRECT_BASE_URL": "https://test.invalid",
        }))

    async def test_direct_tool_usage_and_private_access(self):
        messages = [reply(tool=True), reply(DirectAnswer(answer="secret-answer").model_dump_json())]
        for item in messages:
            item.usage = CompletionUsage(prompt_tokens=100, completion_tokens=25, total_tokens=125)
        with patch("agent.llm.AsyncOpenAI") as sdk:
            sdk.return_value.__aenter__.return_value.chat.completions.create.side_effect = messages
            result = await self.client.post(self.path, json={"question": "private-question", "mode": "direct"})
        self.assertEqual(result.status_code, 200)
        trace_id = result.headers["X-Trace-Id"]
        self.assertRegex(trace_id, r"^[a-f0-9]{32}$")
        url = "/api/traces/" + trace_id
        row = (await self.client.get(url)).json()
        self.assertEqual(row["route"], "direct")
        self.assertEqual(row["tokens"], 250)
        self.assertEqual(row["model_calls"], 2)
        self.assertEqual(row["tool_calls"], 1)
        self.assertAlmostEqual(row["cost_usd"], 0.0003)
        self.assertEqual(row["missing_usage"], 0)
        self.assertEqual(row["unpriced"], 0)
        steps = row["steps"]
        agent = next(s for s in steps if s["kind"] == "agent")
        tool = next(s for s in steps if s["kind"] == "tool")
        self.assertEqual(tool["parent"], agent["id"])
        for secret in ("private-question", "secret-key", "secret-answer"):
            self.assertNotIn(secret, json.dumps(row))
        other = await self.connect(2)
        anonymous = await self.connect()
        self.assertEqual((await anonymous.get(url)).status_code, 401)
        self.assertEqual((await other.get(url)).status_code, 404)
        self.assertEqual((await other.get("/api/traces?user_id=1")).json(), [])
        records = (await self.client.get("/api/traces")).json()
        self.assertEqual(records[0]["trace_id"], trace_id)
        self.assertNotIn("steps", records[0])

    async def test_model_error_has_trace_id_and_no_raw_exception(self):
        with patch("agent.llm.AsyncOpenAI") as sdk, self.assertLogs("techscout", "ERROR") as logs:
            sdk.return_value.__aenter__.return_value.chat.completions.create.side_effect = RuntimeError("private-error")
            result = await self.client.post(self.path, json={"question": "secret", "mode": "direct"})
        self.assertEqual(result.status_code, 500)
        row = (await self.client.get("/api/traces/" + result.headers["X-Trace-Id"])).json()
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["error"], "RuntimeError")
        self.assertIsNone(row["cost_usd"])
        self.assertEqual(row["missing_usage"], 1)
        self.assertNotIn("private-error", str(row) + str(logs.output) + result.text)

    async def test_failed_tool_and_missing_usage(self):
        with Trace("research").capture() as trace:
            await build_tools().execute("researcher", "untrusted-name", "secret-data")
            with span("embed", "embedding", model="demo") as item:
                record_usage(item, {"total_tokens": 50})
            with span("researcher", "generation", model="demo") as item:
                record_usage(item, None)
        summary, steps = summarize(trace)
        self.assertEqual(summary["tokens"], 50)
        self.assertEqual(summary["missing_usage"], 1)
        self.assertEqual(summary["unpriced"], 1)
        self.assertEqual(summary["tool_errors"], 1)
        self.assertEqual(summary["status"], "ok")
        self.assertAlmostEqual(summary["cost_usd"], .00005)
        self.assertNotIn("untrusted-name", str(steps))
        with patch.dict(os.environ, {"TECHSCOUT_PRICING_USD": '{"demo":{"input":"bad"}}'}):
            with Trace("research").capture() as bad:
                with span("embed", "embedding", model="demo") as step:
                    record_usage(step, {"total_tokens": 63})
            self.assertIsNone(summarize(bad)[0]["cost_usd"])

    async def test_unexpected_error_still_returns_trace_id(self):
        with patch("backend.router.knowledge.import_private", side_effect=RuntimeError("private-error")):
            result = await self.client.post("/api/knowledge/me/import?filename=test.txt", content=b"ok")
        self.assertEqual(result.status_code, 500)
        self.assertNotIn("private-error", result.text)
        detail = (await self.client.get("/api/traces/" + result.headers["X-Trace-Id"])).json()
        self.assertEqual(detail["http_status"], 500)
        self.assertEqual(detail["error"], "RuntimeError")

    async def test_parallel_parents_and_request_isolation(self):
        async def branch(i):
            with span("researcher", "agent", task=i) as outer:
                await asyncio.sleep(0)
                with span("retrieve_knowledge", "tool") as inner:
                    self.assertEqual(inner["parent"], outer["id"])
        async def run():
            with Trace("research").capture() as trace:
                await asyncio.gather(branch(1), branch(2))
            return trace
        one, two = await asyncio.gather(run(), run())
        self.assertEqual(len(one.steps), 5)
        self.assertEqual(len(two.steps), 5)
        self.assertTrue({s["id"] for s in one.steps}.isdisjoint({s["id"] for s in two.steps}))
        with span("outside") as inactive:
            self.assertEqual(inactive, {})

    async def test_import_retention_and_recording_failure(self):
        url = "/api/knowledge/me/import?filename=secret.md"
        with patch("backend.router.knowledge.ingest_document", return_value=1), \
                patch("backend.observability.KEEP_PER_USER", 1):
            bob = await self.connect(2)
            await bob.post(url, content=b"other")
            await self.client.post(url, content=b"first")
            conflict = await self.client.post(url, content=b"other")
            self.assertEqual(conflict.status_code, 409)
            rows = (await self.client.get("/api/traces")).json()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["trace_id"], conflict.headers["X-Trace-Id"])
            self.assertEqual(rows[0]["status"], "error")
            self.assertNotIn("secret.md", str(rows))
            self.assertEqual(len((await bob.get("/api/traces")).json()), 1)
            with patch("backend.observability.save_run", side_effect=RuntimeError("private")), \
                    self.assertLogs("uvicorn.error", "WARNING") as logs:
                saved = await self.client.post(url, content=b"first")
            self.assertTrue(saved.json()["duplicate"])
            self.assertNotIn("private", str(logs.output))

    async def test_export_format_allowlist_and_network_failure(self):
        with Trace("research").capture() as trace:
            with span("planner", "generation", model="demo") as step:
                record_usage(step, {"prompt_tokens": 10, "completion_tokens": 5})
        _, steps = summarize(trace)
        steps[1]["secret"] = "must-not-export"
        payload = otlp_payload(trace, steps)
        self.assertNotIn("must-not-export", str(payload))
        root, model = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        self.assertEqual(root["spanId"], model["parentSpanId"])
        self.assertEqual(model["traceId"], trace.id)
        fields = {a["key"]: a["value"]["stringValue"] for a in model["attributes"]}
        self.assertEqual(json.loads(fields["langfuse.observation.usage_details"])["total"], 15)
        with patch.dict(os.environ, {"LANGFUSE_BASE_URL": "https://test.invalid",
                                    "LANGFUSE_PROJECT_ID": "demo", "LANGFUSE_SECRET_KEY": "secret"}), \
                patch("backend.trace_export.httpx.AsyncClient") as client:
            post = client.return_value.__aenter__.return_value.post
            post.side_effect = httpx.ConnectError("private")
            with self.assertLogs("uvicorn.error", "WARNING") as logs:
                await export_trace(trace, steps)
            self.assertNotIn("private", str(logs.output))
            self.assertEqual(post.await_args.args[0], "https://test.invalid/api/public/otel/v1/traces")
