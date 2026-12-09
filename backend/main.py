from fastapi import FastAPI

from backend.api import router


def create_app() -> FastAPI:
    app = FastAPI(title="个人技术研究助手", version="0.1.0")
    app.include_router(router)
    return app


app = create_app()
