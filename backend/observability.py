"""一次业务请求对应一条脱敏记录，追踪失败不改变业务结果。"""
import asyncio
import json
import logging
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import HTTPException, Response
from sqlalchemy import delete, select

from agent.telemetry import Trace
from backend.database import connection
from backend.models import RunTrace
from backend.trace_export import enqueue_export

log = logging.getLogger("uvicorn.error")
KEEP_PER_USER = 100


def estimate_cost(step, prices):
    """按每百万 Token 的美元单价估算，不对缺失数据做猜测。"""
    try:
        price = prices[step["model"]]
        total = 0
        for direction in ("input", "output"):
            tokens = step[direction + "_tokens"]
            if tokens:
                rate = price[direction]
                if type(rate) not in (float, int) or not 0 <= rate <= 1e9:
                    return
                total += rate * tokens
        if math.isfinite(total):
            step["cost_usd"] = round(total / 1e6, 12)
    except (KeyError, TypeError):
        return


def summarize(trace):
    try:
        prices = json.loads(os.getenv("TECHSCOUT_PRICING_USD") or "{}")
    except ValueError:
        log.warning("TECHSCOUT_PRICING_USD 无效，本次跳过计价")
        prices = {}
    steps = sorted(trace.steps, key=lambda s: s["start_ms"])
    root = steps[0]
    models = [s for s in steps if s["kind"] in ("generation", "embedding")]
    tools = [s for s in steps if s["kind"] == "tool"]
    for step in models:
        estimate_cost(step, prices)
    costs = [s["cost_usd"] for s in models if "cost_usd" in s]
    summary = {
        "operation": trace.operation, "route": trace.route,
        "status": "error" if "error" in root else "ok",
        "outcome": root.get("outcome"), "duration_ms": root["duration_ms"],
        "error": root.get("error"), "http_status": root.get("http_status", 200),
        "step_errors": sum("error" in s for s in steps[1:]), "warnings": root.get("warnings", 0),
        "model_calls": len(models), "tool_calls": len(tools),
        "tool_errors": sum("error" in s for s in tools),
        "tokens": sum(s.get("tokens", 0) for s in models),
        "missing_usage": sum("tokens" not in s for s in models),
        "cost_usd": round(sum(costs), 12) if costs else None,
        "unpriced": len(models) - len(costs),
    }
    return summary, steps


def save_run(user_id, trace, summary, steps):
    created = datetime.fromtimestamp(trace.epoch_ns / 1e9, timezone.utc)
    with connection.SessionLocal.begin() as db:
        db.add(RunTrace(id=trace.id, user_id=user_id, created_at=created, summary=summary, steps=steps))
        db.flush()
        oldest = (select(RunTrace.id).where(RunTrace.user_id == user_id)
                  .order_by(RunTrace.created_at.desc(), RunTrace.id.desc()).offset(KEEP_PER_USER))
        db.execute(delete(RunTrace).where(RunTrace.id.in_(oldest)).execution_options(synchronize_session=False))


@asynccontextmanager
async def observe(user_id: int, operation: str, response: Response):
    trace = Trace(operation)
    response.headers["X-Trace-Id"] = trace.id
    try:
        with trace.capture():
            yield trace
    except HTTPException as exc:
        trace.root["http_status"] = exc.status_code
        exc.headers = {**(exc.headers or {}), "X-Trace-Id": trace.id}
        raise
    except Exception as exc:
        trace.root["http_status"] = 500
        raise HTTPException(500, "服务执行失败，请查看运行记录。",
                            headers={"X-Trace-Id": trace.id}) from exc
    finally:
        try:
            summary, steps = summarize(trace)
            log.info(json.dumps({"trace_id": trace.id, **summary}, ensure_ascii=False))
            enqueue_export(trace, steps)
            async with asyncio.timeout(2):
                await asyncio.to_thread(save_run, user_id, trace, summary, steps)
        except Exception as exc:
            log.warning("Trace %s 未完成记录 (%s)", trace.id, type(exc).__name__)
