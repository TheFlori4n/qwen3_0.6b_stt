from fastapi import FastAPI

from app.presentation.api.v1.routes import router as api_router


def create_app() -> FastAPI:
    app = FastAPI(title="Speech-to-Text Model Playground")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(api_router, prefix="/api", tags=["API"])
    return app


app = create_app()
