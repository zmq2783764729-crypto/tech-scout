"""可选的 Langfuse OTLP/HTTP JSON 导出。只发送白名单字段。"""
import asyncio
import json
import logging
import os
from urllib.parse import urlsplit

import httpx

log = logging.getLogger("uvicorn.error")
_pending = set()


def otlp_payload(trace, steps):
    def attr(key, value):
        return {"key": key, "value": {"stringValue": str(value)}}

    def convert(step):
        attrs = [
            attr("langfuse.trace.name", trace.operation),
            attr("langfuse.observation.type", step["kind"]),
        ]
        if trace.route:
            attrs.append(attr("langfuse.trace.metadata.route", trace.route))
        for key in ("task", "retry", "decision", "correction", "hits", "items", "outcome", "role",
                    "selected", "selection", "evidence_tokens"):
            if key in step:
                attrs.append(attr("langfuse.observation.metadata." + key, step[key]))
        if step.get("model"):
            attrs.append(attr("langfuse.observation.model.name", step["model"]))
        usage = {k: step[k + "_tokens"] for k in ("input", "output") if k + "_tokens" in step}
        if "tokens" in step:
            usage["total"] = step["tokens"]
            attrs.append(attr("langfuse.observation.usage_details", json.dumps(usage)))
        if "cost_usd" in step:
            attrs.append(attr("langfuse.observation.cost_details", json.dumps({"total": step["cost_usd"]})))
        start = trace.epoch_ns + round(step["start_ms"] * 1e6)
        result = {
            "traceId": trace.id, "spanId": step["id"], "name": step["name"], "kind": 1,
            "startTimeUnixNano": str(start),
            "endTimeUnixNano": str(start + round(step["duration_ms"] * 1e6)),
            "attributes": attrs,
        }
        if step["parent"]:
            result["parentSpanId"] = step["parent"]
        if "error" in step:
            result["status"] = {"code": 2, "message": step["error"]}
        return result

    return {"resourceSpans": [{
        "resource": {"attributes": [attr("service.name", "techscout")]},
        "scopeSpans": [{"scope": {"name": "techscout"}, "spans": [convert(s) for s in steps]}],
    }]}


async def export_trace(trace, steps):
    try:
        base = os.environ["LANGFUSE_BASE_URL"].strip().rstrip("/")
        url = urlsplit(base)
        if url.scheme != "https" and not (url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1")):
            raise ValueError("仅本机允许 HTTP")
        project, key = os.environ["LANGFUSE_PROJECT_ID"], os.environ["LANGFUSE_SECRET_KEY"]
        if not project or not key:
            raise ValueError("缺少配置")
        headers = {"Authorization": "Bearer " + key, "langfuse-project-id": project,
                   "x-langfuse-ingestion-version": "4"}
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.post(base + "/api/public/otel/v1/traces",
                                         json=otlp_payload(trace, steps), headers=headers)
            response.raise_for_status()
            if response.content and response.json().get("partialSuccess", {}).get("rejectedSpans"):
                log.warning("Langfuse 部分拒收 trace %s", trace.id)
    except Exception as exc:
        log.warning("Langfuse 导出失败 %s (%s)", trace.id, type(exc).__name__)


def enqueue_export(trace, steps):
    if os.getenv("TECHSCOUT_LANGFUSE_ENABLED", "").lower() != "true":
        return
    if len(_pending) >= 8:
        log.warning("Langfuse 导出繁忙，跳过 %s", trace.id)
        return
    task = asyncio.create_task(export_trace(trace, steps))
    _pending.add(task)
    task.add_done_callback(_pending.discard)
