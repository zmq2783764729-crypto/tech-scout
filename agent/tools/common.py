"""通用工具：所有角色都可以使用，不依赖知识库。"""

from datetime import datetime, timedelta, timezone


async def get_current_time():
    now = datetime.now(timezone.utc)
    return {"utc_time": now.isoformat(), "beijing_time": now.astimezone(timezone(timedelta(hours=8))).isoformat()}
