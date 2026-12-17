"""Extract dance references and keep playable songs on the local server."""
import asyncio
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import cv2
from fastapi import WebSocket, WebSocketDisconnect
import mediapipe as mp

from backend.routine import read_routine
from backend.game_logic import landmarks_to_pixels, pose_embedding
from backend.session import MODEL_PATH, PoseLandmarker, PoseLandmarkerOptions, BaseOptions, VisionRunningMode

CACHE = Path(".groove/charts")
SAMPLE_MS = 80
MAX_BYTES = 2 * 1024**3
MAX_MS = 30 * 60 * 1000


VIDEO_TYPES = {
    "video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov",
    "video/ogg": ".ogv", "video/x-m4v": ".m4v", "video/x-msvideo": ".avi",
    "video/x-matroska": ".mkv",
}


def song_dir(key):
    if isinstance(key, str) and re.fullmatch(r"auto-[0-9a-f]{64}", key):
        return CACHE / key
    return None


def generated_path(key):
    folder = song_dir(key)
    if folder is None:
        return None
    # Older versions kept only the chart. Reuse it on the next matching upload.
    return folder / "chart.json" if folder.is_dir() else CACHE / (key + ".json")


def saved_song(key):
    folder = song_dir(key)
    if not folder or not (folder / "chart.json").is_file():
        return None
    try:
        metadata = json.loads((folder / "song.json").read_text(encoding="utf-8"))
        title, kind = metadata["title"], metadata["type"]
        if not isinstance(title, str) or not (folder / ("video" + VIDEO_TYPES[kind])).is_file():
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return {
        "key": key, "title": title, "type": kind,
        "url": f"/api/songs/{key}/video",
        "cover": f"/api/songs/{key}/cover" if (folder / "cover.jpg").is_file() else None,
    }


def list_songs():
    # Read only small manifests, never the full pose sequences or video files.
    folders = sorted((p for p in CACHE.glob("auto-*") if p.is_dir()),
                     key=lambda p: p.stat().st_mtime_ns, reverse=True)
    return [song for folder in folders if (song := saved_song(folder.name))]


def reference_pose(landmarks, width, height):
    # Reject cutaways and partial detections. The thighs and shins are optional.
    if min(landmarks[i].visibility for i in (11, 12, 23, 24)) < .45:
        return None
    if sum(landmarks[i].visibility >= .45 for i in range(13, 17)) < 3:
        return None
    points = {str(i): [round(landmarks[i].x, 5), round(landmarks[i].y, 5)]
              for i in (*range(11, 17), *range(23, 29)) if landmarks[i].visibility >= .4}
    angles = pose_embedding(landmarks_to_pixels(landmarks, width, height))
    return {"angles": angles, "norm_xy": points}


def analyze_video(path, title):
    """Yield progress updates, then the complete, timestamped reference chart."""
    video = cv2.VideoCapture(str(path))
    try:
        fps, count = video.get(cv2.CAP_PROP_FPS), video.get(cv2.CAP_PROP_FRAME_COUNT)
        if not video.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Can't read this video. Try an H.264 MP4.")
        if count > 0 and count / fps * 1000 > MAX_MS:
            raise ValueError("Choose a clip up to 30 minutes long.")
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.VIDEO, num_poses=1,
        )
        moves = []
        last_ms, next_ms, frame_index, progress = -1, 0, 0, -1
        with PoseLandmarker.create_from_options(options) as model:
            while video.grab():
                # Use presentation timestamps where available, including variable frame rate.
                ms = round(video.get(cv2.CAP_PROP_POS_MSEC))
                if ms <= last_ms:
                    ms = max(last_ms + 1, round(frame_index * 1000 / fps))
                frame_index += 1
                last_ms = ms
                if ms > MAX_MS:
                    raise ValueError("Choose a clip up to 30 minutes long.")
                if ms < next_ms:
                    continue
                next_ms = ms + SAMPLE_MS - min(30, 500 / fps)
                ok, frame = video.retrieve()
                if not ok:
                    continue
                h, w = frame.shape[:2]
                if max(w, h) > 720:
                    scale = 720 / max(w, h)
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = model.detect_for_video(image, ms)
                if result.pose_landmarks:
                    pose = reference_pose(result.pose_landmarks[0], w, h)
                    if pose:
                        moves.append({"start_ms": ms, "name": f"Sample {len(moves) + 1}", "pose": pose})
                percent = min(99, int(frame_index * 100 / max(1, count)))
                if percent != progress or frame_index % 60 == 0:
                    progress = percent
                    yield {"progress": percent, "poses": len(moves)}
        if len(moves) < 4:
            raise ValueError("Couldn't track a dancer. Try a longer clip with one dancer in full view.")
        if count > 0 and frame_index < count * .9:
            raise ValueError("Decoding stopped early. Try exporting your video as H.264 MP4.")
        yield {"chart": {"schema_version": 2, "title": title, "moves": moves,
                         "aspect_ratio": w / h, "duration_ms": last_ms + round(1000 / fps),
                         "generated": True}}
    finally:
        video.release()


def save_song(video_path, key, chart, kind):
    folder = video_path.parent
    chart_path = folder / "chart.json"
    with chart_path.open("w", encoding="utf-8") as out:
        json.dump(chart, out, separators=(",", ":"), allow_nan=False)
    # A handful of isolated pose detections can still fail movement grouping.
    routine, _ = read_routine(chart_path)
    metadata = {"title": chart["title"], "type": kind}
    (folder / "song.json").write_text(json.dumps(metadata), encoding="utf-8")

    # A poster is optional. Seek to a detected move to avoid opening slates.
    previews = routine["groups"]
    move = routine["moves"][previews[len(previews) // 3]["preview"]]
    video = cv2.VideoCapture(str(video_path))
    try:
        video.set(cv2.CAP_PROP_POS_MSEC, move["start_ms"])
        ok, frame = video.read()
        if ok:
            scale = min(1, 1440 / max(frame.shape[:2]))
            cover = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(folder / "cover.jpg"), cover)
    except cv2.error:
        pass
    finally:
        video.release()

    # Staging on the same filesystem makes the complete song visible in one rename.
    try:
        folder.rename(song_dir(key))
    except OSError:
        if not saved_song(key):  # Another upload of the same video may have won.
            raise


async def analyze_socket(ws: WebSocket):
    await ws.accept()
    try:
        info = await ws.receive_json()
        title = str(info.get("title", "")).strip()[:150] or "Dance"
        kind = info.get("type")
        if not isinstance(kind, str) or kind not in VIDEO_TYPES:
            kind = "video/mp4"
        digest = hashlib.sha256(b"groove-reference-v1")
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            video_path = Path(folder) / ("video" + VIDEO_TYPES[kind])
            with video_path.open("wb") as source:
                while True:
                    block = await ws.receive_bytes()
                    if not block:
                        break
                    if source.tell() + len(block) > MAX_BYTES:
                        raise ValueError("Choose a video smaller than 2 GB.")
                    source.write(block)
                    digest.update(block)
            key = "auto-" + digest.hexdigest()
            song = saved_song(key)
            if not song:
                path = generated_path(key)
                if path.is_file():
                    chart = json.loads(path.read_text(encoding="utf-8"))
                    chart["title"] = title
                else:
                    analysis = analyze_video(video_path, title)
                    try:
                        while update := await asyncio.to_thread(next, analysis, None):
                            if "chart" in update:
                                chart = update["chart"]
                                break
                            await ws.send_json(update)
                        else:
                            raise ValueError("No choreography found. Try a different video.")
                    finally:
                        analysis.close()
                await asyncio.to_thread(save_song, video_path, key, chart, kind)
                song = saved_song(key)
            await ws.send_json({"key": key, "song": song})
    except WebSocketDisconnect:
        return
    except ValueError as error:
        await ws.send_json({"error": str(error)})
    except OSError:
        await ws.send_json({"error": "Couldn’t save this song. Check the server’s disk space and permissions."})
    except (RuntimeError, cv2.error):
        await ws.send_json({"error": "Analysis failed. Check the pose model and try a different clip."})
    await ws.close()
