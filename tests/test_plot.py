"""The frames a GIF shows (plot.log_spaced)."""

import numpy as np

from optim_render.plot import log_spaced


def test_log_spaced_frames_start_at_0_end_at_the_last_iteration_and_thin_out():
    ks = log_spaced(3001, 150)
    assert ks[0] == 0 and ks[-1] == 3000
    assert np.all(np.diff(ks) > 0)
    assert len(ks) <= 150
    np.testing.assert_array_equal(ks[:10], np.arange(10))  # consecutive at first
    ratios = ks[-20:][1:] / ks[-20:][:-1]  # then a constant ratio
    np.testing.assert_allclose(ratios, 3000 ** (1 / 148), rtol=0.01)
