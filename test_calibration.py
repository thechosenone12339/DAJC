import unittest
import numpy as np
from calibration import calibrate, replay, smooth


class Protocol(unittest.TestCase):
    def test_crossing_state_and_sources(self):
        t = np.array([-301, -300, -1, 0, 1, 2, 299, 300])
        h = np.array([2, 2, 1, 2, 0, 2, 0, 2])
        l = np.array([0, 0, 2, 2, 0, 2, 0, 0])
        result = replay(t, h, l, dict(residual=1, lstm=1))
        self.assertEqual(result, dict(history=[0, 2], lstm=[-1, 2], fusion=[-1, 0, 2]))

    def test_moving_average(self):
        x = np.array([-np.inf, 1., 3., 7.])
        np.testing.assert_allclose(smooth(x, 2), [-np.inf, 1., 2., 5.])

    def test_delay_tiebreak(self):
        t = np.array([-1, 0, 1, 2])
        rows = [(t, np.array([0., 0., 1., 1.]), np.array([0., 1., 1., 1.]))] * 12
        config = calibrate(rows)
        self.assertIsNone(config["residual"])
        self.assertEqual(replay(*rows[0], config)["fusion"], [0])

    def test_shared_budget(self):
        t = np.array([-2, -1, 0, 1])
        rows = [(t, np.array([0., i < 3, 0., i < 6]),
                 np.array([0., 3 <= i < 6, 0., i >= 6])) for i in range(12)]
        config = calibrate(rows)
        self.assertEqual((config["calTP"], config["calFP"]), (6, 3))


if __name__ == "__main__":
    unittest.main()
