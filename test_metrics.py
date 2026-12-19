import unittest

import pandas as pd

from src import abtest


class ExperimentTest(unittest.TestCase):
    def test_published_metrics(self):
        data = abtest.load_raw()
        users = abtest.test_users(data["users"], data["participants"])
        self.assertTrue(users.user_id.is_unique)
        sizes = users.groupby("group").size().sort_index()
        self.assertEqual(sizes.to_dict(), {"A": 1598, "B": 1468})
        self.assertAlmostEqual(abtest.srm_test(sizes), 0.019, places=3)
        orders = abtest.within_test(data["purchases"], "event_dt", users)
        buyers = orders.groupby("group").user_id.nunique().reindex(sizes.index)
        self.assertEqual((100 * buyers / sizes).round(1).tolist(), [29.5, 18.4])
        low, high = abtest.diff_ci(buyers, sizes)
        self.assertLess(low, high)
        self.assertLess(high, 0)

    def test_observation_window(self):
        users = pd.DataFrame({"user_id": [1], "group": ["A"],
                              "first_date": pd.to_datetime(["2025-06-02"])})
        events = pd.DataFrame({"user_id": [1, 1, 1, 1, 2], "event_dt": pd.to_datetime([
            "2025-06-01", "2025-06-02", "2025-06-21", "2025-06-22", "2025-06-12"
        ])})
        result = abtest.within_test(events, "event_dt", users)
        self.assertEqual(result.event_dt.dt.day.tolist(), [2, 21])
