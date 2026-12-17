import base64
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from scoring_engine import DEFAULT_THRESHOLDS, ScoringEngine, load_choreography
from backend.routine import RoutineScorer, live_directions, read_routine
from backend.game_logic import (
    find_current_and_upcoming,
    landmarks_to_pixels,
    move_to_payload,
    pose_embedding,
    pose_similarity,
)

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions

MODEL_PATH = "models/pose_landmarker_full.task"
WINDOW_HALF_MS = 150
START_COUNTDOWN_MS = 3000


@dataclass
class Feedback:
    tier: str
    move_name: str
    move_score: float
    show_until_ms: int


class GameSession:
    def __init__(self, scoring_chart: str, choreo_chart: str, media_clock: bool = False, grouped: bool = False):
        self.media_clock = media_clock
        self.scoring_chart_path = scoring_chart
        self.choreo_chart_path = choreo_chart

        self.routine = None
        if grouped:
            guide = read_routine(choreo_chart) if choreo_chart != scoring_chart else None
            self.routine = RoutineScorer(*read_routine(scoring_chart), guide=guide)
        self.scoring_moves = [] if grouped else load_choreography(scoring_chart)
        self.display_moves = [] if media_clock else load_choreography(choreo_chart)
        self.display_start_times = [m.start_ms for m in self.display_moves]

        self._reset_scorer()

        self.state = "idle"
        self.game_ts_ms = 0
        self.countdown_deadline: Optional[float] = None
        self.running_zero_monotonic: Optional[float] = None
        self.total_points = 0
        self.feedback: Optional[Feedback] = None

        self._mp_ts_ms = 0
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)

    def close(self):
        if self._landmarker:
            self._landmarker.close()
            self._landmarker = None

    def _reset_scorer(self):
        if self.routine:
            self.routine.reset()
            return
        self.scorer = ScoringEngine(
            moves=self.scoring_moves,
            window_half_ms=WINDOW_HALF_MS,
            thresholds=DEFAULT_THRESHOLDS,
            tie_breaker="closest",
        )

    def command(self, action: str, media_ms=None):
        if action == "finish" and self.state in ("running", "paused"):
            if self.routine:
                end = media_ms if type(media_ms) is int else self.game_ts_ms
                self.routine.update(end, finish=True)
                self.total_points = self.routine.points
            else:
                self._award(self.scorer.finalize_all())
            self.state = "finished"
        elif action == "start":
            self._reset_scorer()
            self.feedback = None
            self.total_points = 0
            self.state = "running" if self.media_clock else "countdown"
            if not self.media_clock:
                self.countdown_deadline = time.monotonic() + START_COUNTDOWN_MS / 1000.0
            self.game_ts_ms = 0
        elif action == "pause" and self.state == "running":
            self.state = "paused"
        elif action == "resume" and self.state == "paused":
            self.running_zero_monotonic = time.monotonic() - (self.game_ts_ms / 1000.0)
            self.state = "running"
        elif action == "reset":
            self._reset_scorer()
            self.feedback = None
            self.total_points = 0
            self.state = "idle"
            self.game_ts_ms = 0
            self.countdown_deadline = None
            self.running_zero_monotonic = None

    @staticmethod
    def _decode_image(image_b64: str):
        raw = base64.b64decode(image_b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def _tick_state(self):
        if self.state == "countdown":
            ms_left = int((self.countdown_deadline - time.monotonic()) * 1000)
            if ms_left <= 0:
                self.state = "running"
                self.running_zero_monotonic = time.monotonic()
                self.game_ts_ms = 0
        elif self.state == "running":
            self.game_ts_ms = int((time.monotonic() - self.running_zero_monotonic) * 1000)

    def _award(self, results):
        for res in results:
            if res.tier == "miss":
                continue
            self.total_points += max(0, round(res.best_score))
            self.feedback = Feedback(res.tier, res.name, res.best_score, self.game_ts_ms + 1000)

    def process_frame(self, image_b64: str, media_ms: int | None = None):
        frame_bgr = self._decode_image(image_b64)
        if frame_bgr is None:
            return {"error": "invalid_frame"}

        # Capture time, not WebSocket arrival time, determines the scoring window.
        # A repeated timestamp during buffering must not count as a stable pose.
        score_frame = self.state == "running"
        if self.media_clock:
            if score_frame and type(media_ms) is int and media_ms > self.game_ts_ms:
                self.game_ts_ms = media_ms
            else:
                score_frame = False
        else:
            self._tick_state()
            score_frame = self.state == "running"

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        self._mp_ts_ms = max(self._mp_ts_ms + 1, int(time.monotonic() * 1000))
        result = self._landmarker.detect_for_video(mp_image, self._mp_ts_ms)

        landmarks_payload = None
        live_emb = None
        if result and result.pose_landmarks:
            lm = result.pose_landmarks[0]
            landmarks_payload = [{"x": p.x, "y": p.y, "z": p.z, "v": p.visibility} for p in lm]
            h, w = frame_bgr.shape[:2]
            if self.routine:
                live_emb = live_directions(lm, w / h)
            else:
                live_emb = pose_embedding(landmarks_to_pixels(lm, w, h))

        if self.routine:
            if score_frame:
                self.routine.update(self.game_ts_ms, live_emb)
                self.total_points = self.routine.points
            return {**self.routine.summary(), "pose_landmarks": landmarks_payload}

        if score_frame and live_emb is not None and self.scoring_moves:
            finalized = self.scorer.update(
                ts_ms=self.game_ts_ms,
                live_emb=live_emb,
                similarity_fn=pose_similarity,
            )
            self._award(finalized)

        if self.feedback and self.game_ts_ms > self.feedback.show_until_ms:
            self.feedback = None

        if self.media_clock:
            # The player already holds the chart. Avoid streaming it again per frame.
            return {
                "total_points": self.total_points,
                "feedback": vars(self.feedback) if self.feedback else None,
                "pose_landmarks": landmarks_payload,
            }

        if self.display_moves:
            if self.state in ("running", "paused"):
                current_move, upcoming = find_current_and_upcoming(
                    self.display_moves,
                    self.game_ts_ms,
                    max_upcoming=4,
                    start_times=self.display_start_times,
                )
            else:
                current_move = self.display_moves[0]
                upcoming = self.display_moves[1:5]
        else:
            current_move = None
            upcoming = []

        countdown_ms_left = None
        if self.state == "countdown" and self.countdown_deadline is not None:
            countdown_ms_left = max(0, int((self.countdown_deadline - time.monotonic()) * 1000))

        return {
            "state": self.state,
            "game_ts_ms": self.game_ts_ms,
            "countdown_ms_left": countdown_ms_left,
            "total_points": self.total_points,
            "feedback": None
            if not self.feedback
            else {
                "tier": self.feedback.tier,
                "move_name": self.feedback.move_name,
                "move_score": self.feedback.move_score,
            },
            "pose_landmarks": landmarks_payload,
            "current_move": move_to_payload(current_move),
            "upcoming_moves": [move_to_payload(m) for m in upcoming],
        }
