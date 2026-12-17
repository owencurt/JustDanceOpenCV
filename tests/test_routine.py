import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from backend.analysis import analyze_socket, generated_path, list_songs, reference_pose
from backend.main import routine, song_asset
from backend.routine import MAX_SCORE, RoutineScorer, directions, live_directions, pose_at, score_movement, sections


class RoutineTests(unittest.TestCase):
    def setUp(self):
        self.samples = [(i * 160, [float(i % 4 * 30)] * 10) for i in range(72)]
        self.groups = sections(self.samples, None, True)
        self.game = RoutineScorer({"groups": self.groups}, self.samples)

    def test_one_verdict_per_group_and_clean_replay(self):
        self.assertTrue(3 <= len(self.groups) <= 8)
        for _ in range(2):
            feedback = set()
            for ms, pose in self.samples:
                self.game.update(ms, pose)
                if self.game.feedback:
                    feedback.add(self.game.feedback["show_until_ms"])
            self.game.update(ms, finish=True)
            feedback.add(self.game.feedback["show_until_ms"])
            self.game.update(ms, finish=True)
            self.assertEqual(len(feedback), len(self.groups))
            self.assertEqual(self.game.points, MAX_SCORE)
            self.assertEqual(self.game.best_streak, len(self.groups))
            self.game.reset()
            self.assertEqual(self.game.points, 0)

    def test_static_player_and_missing_frames_cannot_win_a_sweep(self):
        for stationary in (self.samples[0][1], None):
            self.game.reset()
            for ms, _ in self.samples:
                self.game.update(ms, stationary)
            self.game.update(ms, finish=True)
            self.assertEqual(self.game.points, 0)
            self.assertEqual(self.game.feedback["tier"], "miss")

    def test_small_delay_is_allowed_and_holds_are_scorable(self):
        for ms, pose in self.samples:
            self.game.update(ms + 155, pose)
        self.game.update(ms + 200, finish=True)
        self.assertGreater(self.game.points, .9 * MAX_SCORE)
        hold = [(ms, [90.] * 10) for ms, _ in self.samples]
        game = RoutineScorer({"groups": self.groups}, hold)
        for ms, pose in hold:
            game.update(ms, pose)
        game.update(ms, finish=True)
        self.assertEqual(game.points, MAX_SCORE)

    def test_late_smaller_moves_with_hidden_legs_still_score(self):
        for i, (ms, pose) in enumerate(self.samples):
            # Follow the arm movements at reduced range, with occasional tracking loss.
            live = [angle * .7 + 12 for angle in pose[:6]] + [None] * 4
            self.game.update(ms + 330, live if i % 7 else None)
        self.game.update(ms + 500, finish=True)
        self.assertEqual(self.game.hits, len(self.groups))
        self.assertGreater(self.game.points, .7 * MAX_SCORE)
        self.assertLess(self.game.points, MAX_SCORE)

    def test_one_frame_or_one_visible_limb_cannot_carry_a_move(self):
        for single_frame in (True, False):
            self.game.reset()
            for i, (ms, pose) in enumerate(self.samples):
                if single_frame:
                    live = pose if i == 4 else None
                else:
                    live = pose[:1] + [None] * 9
                self.game.update(ms, live)
            self.game.update(ms, finish=True)
            self.assertEqual(self.game.points, 0)

    def test_between_beat_motion_counts_even_when_the_endpoints_match(self):
        # Same pose on every beat, with a full arm lift in between.
        beats = [(t, [90.] * 10) for t in range(0, 2000, 400)]
        dense = [(t, ([0.] * 4 + [90.] * 6) if t % 400 else [90.] * 10)
                 for t in range(0, 2000, 200)]
        routine = {"groups": sections(beats, None, False), "media_path": "dance.mp4"}
        game = RoutineScorer(routine, beats, guide=({"media_path": "dance.mp4"}, dense))
        for t, pose in dense:
            game.update(t, pose)
        game.update(2000, finish=True)
        self.assertEqual(game.points, MAX_SCORE)
        game.reset()
        for t, _ in dense:
            game.update(t, [90.] * 10)
        game.update(2000, finish=True)
        self.assertEqual(game.points, 0)

    def test_camera_samples_between_reference_frames_affect_the_rating(self):
        hold = [(t, [90.] * 10) for t in range(0, 2000, 400)]
        drifting = [(t, [90. if t % 400 == 0 else -40.] * 10) for t in range(0, 2000, 40)]
        self.assertLess(score_movement(hold, drifting, 0, 2000), 30)
        for interval in (33, 50, 100):
            steady = [(t, [90.] * 10) for t in range(0, 2000, interval)]
            self.assertEqual(score_movement(hold, steady, 0, 2000), 100)

    def test_interpolation_takes_short_arc_and_respects_tracking_gaps(self):
        samples = [(0, [175.]), (160, [-175.]), (1000, [0.])]
        times = [0, 160, 1000]
        self.assertEqual(pose_at(samples, times, 80), [180.])
        self.assertIsNone(pose_at(samples, times, 580))

    def test_form_updates_before_points_and_clears_on_tracking_loss(self):
        self.game.update(160, self.samples[0][1])
        self.assertEqual(self.game.summary()["form"], 100)
        self.assertEqual(self.game.points, 0)
        self.game.update(240, [-120.] * 10)
        self.assertLess(self.game.summary()["form"], 100)
        self.game.update(600)
        self.assertIsNone(self.game.summary()["form"])

    def test_gaps_split_phrases_and_isolated_detections_are_ignored(self):
        samples = self.samples[:10] + self.samples[28:29] + self.samples[50:60]
        groups = sections(samples, None, True)
        self.assertEqual(len(groups), 2)
        self.assertLess(groups[0]["end_ms"], samples[10][0])
        self.assertEqual(groups[1]["start_ms"], samples[11][0])

    def test_mirrored_player_matches_portrait_reference(self):
        body = [SimpleNamespace(x=i / 36, y=(i % 5) / 5, visibility=1) for i in range(33)]
        pose = reference_pose(body, 360, 640)
        mirrored = body.copy()
        for i in range(11, 29):
            mirrored[i] = SimpleNamespace(x=1-body[i + (1 if i % 2 else -1)].x,
                                          y=body[i + (1 if i % 2 else -1)].y, visibility=1)
        actual = live_directions(mirrored, 9 / 16)
        expected = directions(pose["norm_xy"], 9 / 16)
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, delta=.02)
        body[11].visibility = .1
        self.assertIsNone(reference_pose(body, 360, 640))

    def test_bonus_weight_is_normalized(self):
        groups = sections(self.samples, None, True)
        groups[0]["bonus"] = True
        game = RoutineScorer({"groups": groups}, self.samples)
        for ms, pose in self.samples[:groups[0]["stop"]]:
            game.update(ms, pose)
        game.update(groups[0]["end_ms"] + 200)
        self.assertEqual(game.points, round(2 * MAX_SCORE / (len(groups) + 1)))


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("backend.analysis.CACHE", self.root))
        self.enterContext(patch("backend.analysis.cv2.VideoCapture")).return_value.read.return_value = (False, None)
        self.chart = {"title": "One", "generated": True, "moves": [
            {"start_ms": i * 160, "pose": {"norm_xy": {"11": [0, 0], "13": [1, 1]}}}
            for i in range(6)
        ]}

    def upload(self, title="One"):
        ws = AsyncMock()
        ws.receive_json.return_value = {"title": title, "type": "video/webm"}
        ws.receive_bytes.side_effect = [b"vi", b"deo", b""]
        asyncio.run(analyze_socket(ws))
        return ws.send_json.await_args.args[0]

    def test_replay_and_duplicate_upload_use_the_saved_pair(self):
        def analyze(path, title):
            self.assertEqual(path.read_bytes(), b"video")
            self.assertEqual(list_songs(), [])
            yield {"progress": 40}
            yield {"chart": self.chart}

        with patch("backend.analysis.analyze_video", side_effect=analyze) as extraction:
            first = self.upload()
            self.assertEqual(self.upload("Another name"), first)
            extraction.assert_called_once()
        key = first["key"]
        self.assertEqual(list_songs(), [first["song"]])
        self.assertEqual(routine(key)["title"], "One")
        self.assertEqual(len(routine(key)["groups"]), 1)
        response = song_asset(key, "video")
        self.assertEqual(response.media_type, "video/webm")
        self.assertEqual(response.path.read_bytes(), b"video")
        self.assertEqual(response.path.parent, generated_path(key).parent)
        self.assertEqual(list(self.root.iterdir()), [response.path.parent])
        response.path.unlink()
        self.assertEqual(list_songs(), [])

    def test_legacy_chart_needs_video_once_but_no_new_analysis(self):
        key = "auto-" + hashlib.sha256(b"groove-reference-v1video").hexdigest()
        generated_path(key).write_text(json.dumps(self.chart))
        self.assertEqual(list_songs(), [])
        with patch("backend.analysis.analyze_video") as extraction:
            self.assertEqual(self.upload("Restored")["key"], key)
            extraction.assert_not_called()
        self.assertEqual(list_songs()[0]["title"], "Restored")
        self.assertEqual(routine(key)["title"], "Restored")

    def test_unknown_assets_are_not_served(self):
        for key in ("../chart.json", "auto-" + "e" * 64, "ymca.json"):
            with self.assertRaises(HTTPException) as caught:
                song_asset(key, "video")
            self.assertEqual(caught.exception.status_code, 404)

    def test_failed_extraction_never_writes_partial_song(self):
        with patch("backend.analysis.analyze_video", side_effect=ValueError("No dancer")):
            self.assertEqual(self.upload(), {"error": "No dancer"})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_isolated_poses_cannot_publish_an_unplayable_song(self):
        self.chart["moves"] = self.chart["moves"][:2]
        def isolated(path, title):
            yield {"chart": self.chart}

        with patch("backend.analysis.analyze_video", isolated):
            self.assertIn("No continuous", self.upload()["error"])
        self.assertEqual(list(self.root.iterdir()), [])
