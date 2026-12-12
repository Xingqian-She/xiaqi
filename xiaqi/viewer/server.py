"""一个实验的只读 HTTP 接口。无数据库、模型及调度进程依赖。"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from ..engine_client import Message
from .archive import Archive


def create_app(root: Path) -> FastAPI:
    """构造只读应用。root 是实验目录，尚未采集时返回空列表，过期棋局返回 404。"""
    archive = Archive(root)
    app = FastAPI(title="小棋复盘", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/api/rounds")
    def rounds() -> Message:
        return {"experiment": root.name, "rounds": archive.rounds(),
                "history_size": archive.history.stat().st_size if archive.history.exists() else 0}

    @app.get("/api/rounds/{round_id}/games/{game_id}")
    def game(round_id: str, game_id: int) -> Message:
        try:
            return archive.game(round_id, game_id)
        except KeyError as exc:
            raise HTTPException(404, "对局不存在或已过期") from exc

    @app.get("/api/resignation")
    def summaries() -> list[Message]:
        return archive.summaries()

    app.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True))
    return app
