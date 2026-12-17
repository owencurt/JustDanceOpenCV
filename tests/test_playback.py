import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from backend.main import _to_web_media_url
from backend.session import GameSession
from scoring_engine import MoveSpec


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        # A known perfect pose isolates the scoring clock from model noise.
        self.pose = {"l_elbow": 90.0}
        move = MoveSpec("First", 1000, self.pose)
        self.enterContext(patch("backend.session.load_choreography", return_value=[move]))
        model = self.enterContext(patch("backend.session.PoseLandmarker.create_from_options"))
        point = SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=1.0)
        model.return_value.detect_for_video.return_value.pose_landmarks = [[point] * 33]
        self.enterContext(patch("backend.session.pose_embedding", return_value=self.pose))
        self.enterContext(patch.object(GameSession, "_decode_image",
                                       return_value=np.zeros((2, 2, 3), dtype=np.uint8)))
        self.game = GameSession("score", "display", media_clock=True)
        self.addCleanup(self.game.close)
        self.game.command("start")

    def send(self, *times):
        for ms in times:
            self.game.process_frame("", ms)

    def test_frame_time_controls_scoring_and_pause(self):
        self.send(900, 950)
        self.game.command("pause")
        self.send(1500)
        self.assertEqual(self.game.game_ts_ms, 950)
        self.game.command("resume")
        self.send(1000, 1050, 1200)
        self.assertEqual(self.game.total_points, 100)
        self.assertEqual(self.game.feedback.tier, "perfect")

    def test_buffering_does_not_satisfy_stability_requirement(self):
        self.send(1000, 1000, 1000, 990, None, 1000, 1200)
        self.assertEqual(self.game.total_points, 0)

    def test_finish_flushes_last_move_once_and_replay_starts_clean(self):
        self.send(900, 950, 1000, 1050)
        self.game.command("finish")
        self.game.command("finish")
        self.assertEqual(self.game.total_points, 100)
        self.game.command("reset")
        self.assertEqual(self.game.total_points, 0)
        self.assertIsNone(self.game.feedback)
        self.game.command("start")
        self.send(900, 950, 1000, 1050, 1200)
        self.assertEqual(self.game.total_points, 100)

    def test_legacy_clock_still_counts_down(self):
        with patch("backend.session.time.monotonic", return_value=10) as clock:
            game = GameSession("score", "display")
            self.addCleanup(game.close)
            game.command("start")
            self.assertEqual(game.process_frame("")["state"], "countdown")
            clock.return_value = 13.1
            self.assertEqual(game.process_frame("")["state"], "running")


class ChartMediaTests(unittest.TestCase):
    def test_editor_paths_and_filenames(self):
        for path in ["my dance.mp4", "/Users/dancer/charts/my dance.mp4",
                     r"C:\studio\charts\my dance.mp4", "charts/my dance.mp4"]:
            self.assertEqual(_to_web_media_url(path), "/charts/my%20dance.mp4")
        self.assertIsNone(_to_web_media_url("../private.mp4"))
        self.assertIsNone(_to_web_media_url(None))


if __name__ == "__main__":
    unittest.main()
