from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from starlette.types import Scope

from backend.router.api import router
from backend.router.traces import router as traces_router
from backend.router.auth import router as auth_router
from backend.router.conversation import router as conversation_router
from backend.router.knowledge import router as knowledge_router
from backend.router.papers import router as papers_router
from backend.router.user_preference import router as preference_router
from backend.core.exceptions import register_exception_handlers


STATIC_DIRECTORY = Path(__file__).resolve().parent / "static"


class FrontendFiles(StaticFiles):
    """每次使用前先校验版本，未修改的资源仍可通过 304 复用。"""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app() -> FastAPI:
    app = FastAPI(title="个人技术研究助手", version="0.1.0")

    # 注册全局异常处理器
    register_exception_handlers(app)

    # 注册各模块路由
    app.include_router(router)
    app.include_router(auth_router)
    app.include_router(conversation_router)
    app.include_router(knowledge_router)
    app.include_router(papers_router)
    app.include_router(preference_router)
    app.include_router(traces_router)

    # 挂载前端静态资源
    app.mount("/static", FrontendFiles(directory=STATIC_DIRECTORY), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIRECTORY / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
