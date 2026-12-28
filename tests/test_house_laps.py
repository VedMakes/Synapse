import json
import unittest

import numpy as np

from racing_event.config import SimulationConfig
from racing_event.track import TrackGeometry
from tools.record_house_laps import CONFIG, LAPS, TRACKS, record_laps


class HouseLapTests(unittest.TestCase):
    def test_recorded_laps_match_the_current_cars_circuits_and_drivers(self) -> None:
        config = SimulationConfig.from_file(CONFIG)
        for path in sorted(TRACKS.glob("*.json")):
            with self.subTest(track=path.stem):
                track = TrackGeometry.from_file(path)
                stored = json.loads((LAPS / path.name).read_text(encoding="utf-8"))
                fresh = record_laps(track, config, max_steps=300)
                hint = "run tools/record_house_laps.py"
                self.assertEqual(stored["track_hash"], track.content_hash, hint)
                self.assertEqual([d["name"] for d in stored["drivers"]], [d["name"] for d in fresh["drivers"]], hint)
                for old, new in zip(stored["drivers"], fresh["drivers"]):
                    np.testing.assert_allclose(old["frames"][:301], new["frames"], atol=0.01, err_msg=hint)
                    self.assertAlmostEqual(old["lap_time_s"], (len(old["frames"]) - 1) / config.tick_hz, delta=0.1)


if __name__ == "__main__":
    unittest.main()
