"""Unit tests for archive checksum parsing, gap auditing, and causal funding join."""

from __future__ import annotations

import numpy as np

from near_rattle.extractor import archive_loader


def test_gap_detection_and_causal_asof_join():
    ts = np.array([0, 3_600_000, 7_200_000, 18_000_000], dtype=np.int64)  # 2 missing hours between idx 2 and 3
    gaps = archive_loader.find_gaps(ts, 3_600_000)
    assert len(gaps) == 1
    assert gaps[0]["missing_bars"] == 2

    # Causal as-of join must NEVER peek at future funding timestamps
    ev_ts = np.array([0, 7_200_000, 14_400_000], dtype=np.int64)
    ev_val = np.array([0.0001, 0.0005, -0.0002], dtype=np.float64)
    aligned = archive_loader._asof_causal_join(ts, ev_ts, ev_val)
    np.testing.assert_allclose(aligned, [0.0001, 0.0001, 0.0005, -0.0002])
