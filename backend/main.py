from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api import router
from backend.knowledge import router as knowledge_router
from backend.papers import router as papers_router


STATIC_DIRECTORY = Path(__file__).resolve().parent / "static"


def create_app() -> FastAPI:
    app = FastAPI(title="个人技术研究助手", version="0.1.0")
    app.include_router(router)
    app.include_router(knowledge_router)
    app.include_router(papers_router)
    app.mount("/static", StaticFiles(directory=STATIC_DIRECTORY), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIRECTORY / "index.html")

    return app


app = create_app()
