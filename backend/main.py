import asyncio
import json
from pathlib import Path
from urllib.parse import quote

from fastapi import HTTPException, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.session import GameSession
from backend.analysis import VIDEO_TYPES, analyze_socket, generated_path, list_songs, saved_song, song_dir
from backend.routine import read_routine

app = FastAPI(title="JustDance Browser Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CHARTS_DIR = Path("charts")
DEFAULT_SCORING = str(CHARTS_DIR / "ymca.json")
DEFAULT_CHOREO = str(CHARTS_DIR / "ymca_extra.json")
DEFAULT_MEDIA = "charts/video_path.mp4"


def _to_web_media_url(raw_path: str | None) -> str | None:
    if not raw_path:
        return None

    raw = raw_path.strip()
    if not raw:
        return None

    if raw.startswith(("http://", "https://")):
        return raw

    normalized = raw.replace("\\", "/")

    # The desktop editor exports absolute paths. Only expose chart assets.
    if "/charts/" in normalized:
        normalized = normalized.rsplit("/charts/", 1)[1]
    elif normalized.startswith("/") or ":/" in normalized:
        normalized = normalized.rsplit("/", 1)[-1]
    else:
        normalized = normalized.removeprefix("charts/")
    if ".." in Path(normalized).parts:
        return None
    return "/charts/" + quote(normalized)


def _chart_meta(chart_path: Path) -> dict:
    with chart_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    media_path = data.get("media_path") or data.get("video_path")
    media_url = _to_web_media_url(media_path)
    if not media_url and chart_path.name == Path(DEFAULT_CHOREO).name:
        media_url = _to_web_media_url(DEFAULT_MEDIA)

    return {
        "title": data.get("title") or chart_path.stem,
        "schema_version": data.get("schema_version"),
        "bpm": data.get("bpm"),
        "media_path": media_path,
        "media_url": media_url,
    }


if CHARTS_DIR.exists():
    app.mount("/charts", StaticFiles(directory=CHARTS_DIR), name="charts")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/charts")
def list_charts():
    chart_paths = sorted(CHARTS_DIR.glob("*.json"))
    chart_meta = {}
    for path in chart_paths:
        try:
            chart_meta[path.name] = _chart_meta(path)
        except (OSError, ValueError, AttributeError):
            continue
    charts = list(chart_meta)
    return {
        "charts": charts,
        "chart_meta": chart_meta,
        "songs": list_songs(),
        "default_scoring": Path(DEFAULT_SCORING).name,
        "default_choreo": Path(DEFAULT_CHOREO).name,
    }


app.websocket("/ws/analyze")(analyze_socket)


@app.get("/api/songs/{key}/{asset}")
def song_asset(key: str, asset: str):
    song = saved_song(key)
    if not song or asset not in ("video", "cover") or (asset == "cover" and not song["cover"]):
        raise HTTPException(404, "Unknown song asset")
    kind = song["type"] if asset == "video" else "image/jpeg"
    name = "video" + VIDEO_TYPES[kind] if asset == "video" else "cover.jpg"
    return FileResponse(song_dir(key) / name, media_type=kind, headers={
        "X-Content-Type-Options": "nosniff", "Cross-Origin-Resource-Policy": "same-origin",
    })


def chart_file(name):
    path = generated_path(name)
    if not path and isinstance(name, str) and Path(name).name == name and name.endswith(".json"):
        path = CHARTS_DIR / name
    return path if path and path.is_file() else None


@app.get("/api/routine/{name}")
def routine(name: str):
    path = chart_file(name)
    if not path:
        raise HTTPException(404, "Unknown chart")
    try:
        data, _ = read_routine(path)
        return data
    except (ValueError, KeyError, TypeError) as error:
        raise HTTPException(422, "No continuous movement found in this chart.") from error


@app.websocket("/ws/game")
async def game_socket(websocket: WebSocket):
    await websocket.accept()
    session = None
    try:
        init_raw = await websocket.receive_text()
        init_msg = json.loads(init_raw)
        scoring = init_msg.get("scoring_chart", Path(DEFAULT_SCORING).name)
        choreo = init_msg.get("choreo_chart", Path(DEFAULT_CHOREO).name)

        scoring_path, choreo_path = chart_file(scoring), chart_file(choreo)
        if not scoring_path or not choreo_path:
            await websocket.close(code=1008, reason="Unknown chart")
            return
        try:
            media_clock = init_msg.get("clock") == "media"
            session = GameSession(
                scoring_chart=str(scoring_path), choreo_chart=str(choreo_path),
                media_clock=media_clock, grouped=media_clock and init_msg.get("grouped") is True,
            )
        except (RuntimeError, OSError, ValueError):
            await websocket.close(code=1011, reason="Pose tracking unavailable")
            return

        await websocket.send_json({"type": "ready", "state": session.state})

        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            msg_type = msg.get("type")

            if msg_type == "command":
                session.command(msg.get("action", ""), msg.get("media_ms"))
                await websocket.send_json({"type": "ack", "action": msg.get("action"), "state": session.state,
                                           "total_points": session.total_points,
                                           **(session.routine.summary() if session.routine else {})})
                continue

            if msg_type == "frame":
                payload = await asyncio.to_thread(session.process_frame, msg.get("image_b64", ""), msg.get("media_ms"))
                await websocket.send_json({"type": "frame_result", **payload})
                continue

            await websocket.send_json({"type": "error", "error": "unknown_message_type"})

    except WebSocketDisconnect:
        pass
    finally:
        if session:
            session.close()


@app.exception_handler(Exception)
async def catch_all(_, exc: Exception):
    return JSONResponse(status_code=500, content={"error": str(exc)})
