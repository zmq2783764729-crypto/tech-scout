"""仅允许查看自己账号的运行统计和时间线。"""
from datetime import timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.models import RunTrace, User
from backend.observability import KEEP_PER_USER
from backend.router.auth import get_current_user

router = APIRouter(prefix="/api/traces", tags=["运行记录"])


def summary_view(run):
    created = run.created_at
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return {"trace_id": run.id, "created_at": created, **run.summary}


@router.get("")
def list_traces(response: Response, limit: int = Query(30, ge=1, le=KEEP_PER_USER),
                user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    response.headers["Cache-Control"] = "no-store"
    query = (select(RunTrace.id, RunTrace.created_at, RunTrace.summary)
             .where(RunTrace.user_id == user.id)
             .order_by(RunTrace.created_at.desc(), RunTrace.id.desc()).limit(limit))
    return [summary_view(row) for row in db.execute(query)]


@router.get("/{trace_id}")
def get_trace(trace_id: str, response: Response, user: User = Depends(get_current_user),
              db: Session = Depends(get_db)):
    response.headers["Cache-Control"] = "no-store"
    run = db.scalar(select(RunTrace).where(RunTrace.id == trace_id, RunTrace.user_id == user.id))
    if run is None:
        raise HTTPException(404, "记录不存在或已过期")
    return {**summary_view(run), "steps": run.steps}
