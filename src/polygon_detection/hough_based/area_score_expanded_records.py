from __future__ import annotations

import numpy as np

from .quadratic_interval_expansion_sweep import build_expanded_theta_records


def build_area_score_expanded_records(
    theta_offsets: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    theta_bin_size: float,
    max_angle_tol: float,
    band_half_width_px: float,
):
    """Return the periodic expanded segment records used by area scoring."""
    band_width_px = 2.0 * float(band_half_width_px)

    if max_angle_tol <= 0.0:
        max_angle_bins = 0
        length_switch_px = 1.0e30
    else:
        max_angle_bins = int(np.floor(float(max_angle_tol) / float(theta_bin_size)))
        if max_angle_bins < 0:
            max_angle_bins = 0

        smax = np.sin(float(max_angle_tol))
        if smax <= 0.0:
            length_switch_px = 1.0e30
        else:
            length_switch_px = band_width_px / smax

    return build_expanded_theta_records(
        theta_offsets,
        t0,
        t1,
        float(theta_bin_size),
        int(max_angle_bins),
        float(length_switch_px),
        float(band_width_px),
    )
