from __future__ import annotations

import math
import time

import numpy as np
from loguru import logger
from numba import boolean, float64, int64, njit, prange, types

# Version 11 changes:
#   v11 adds a larger prominence-reference radius for connected-component NMS.
#   v10 judged prominence only inside each connected component, so a nearby
#   shifted short segment could form its own component and keep a weak corner.
#   v11 can compare each component against compatible candidates in a larger
#   radius before allowing a survivor.
#
# Version 10 changes:
#   v10 keeps v9 connected-component NMS, but a both-ridge-local candidate is
#   only allowed to anchor/collapse a component if each of its two side scores
#   is separately prominent relative to the compatible component.  This prevents
#   a tiny short-segment intersection from beating the main long-ridge evidence.
#
# Version 9 changes:
#   v9 keeps the v8 directional dominance graph but changes the final stage
#   into connected-component NMS. Compatible candidates are connected through
#   local radius-neighborhood edges. If a component contains a both-ridge-local
#   candidate, one both-ridge representative is kept and one-sided candidates
#   are collapsed into it. If no both-ridge candidate exists, the component
#   falls back to the v8 directional graph balance.
#
# Version 8 changes:
#   v8 keeps v7 tangent/normal direction-wise tests, but replaces immediate
#   one-side pairwise killing with a local directional dominance graph balance
#   to break cycles. Strict two-side dominance remains a hard kill.
#
# Version 7 changes:
#   1. The offset test is now a tangent/normal gate instead of a mere
#      normal-fraction gate.  A neighbor offset may test side A, side B, both
#      sides, or neither side.
#
#      For a Hough-normal theta bin:
#          normal  = (cos(theta), sin(theta))
#          tangent = (-sin(theta), cos(theta))
#
#      A side is tested only if the displacement has enough motion along that
#      side's normal AND is not too tangent/along-ridge for that side:
#          abs(dot(d, normal)) >= min_normal_step_px
#          abs(dot(d, tangent)) <= tangent_slack_px
#                                   + max_tangent_over_normal * abs(dot(d, normal))
#
#      This keeps diagonal moves valid for orthogonal corners, while rejecting
#      mostly-along-ridge moves for oblique corners.
#
#   2. Final suppression can use a directional tested-side Pareto rule.  A
#      neighboring full corner suppresses the current one if, for the side(s)
#      actually tested by the offset, the neighbor is not worse and is strictly
#      better on at least one tested side.
#
#   3. There is still no score sum, product, mean, harmonic mean, or combined
#      corner score.  The only comparisons are per-side ridge comparisons.

from .corner_xy_pixel_scan_generation import (
    _channel_dir,
    _channel_theta,
    _direction_channel,
    _matching_channel,
)

DEFAULT_CORNER_NMS_THETA_RADIUS_BINS = 15
DEFAULT_CORNER_XY_STRIP_NMS_RADIUS_PX = 2.0
DEFAULT_CORNER_XY_STRIP_NMS_HALF_WIDTH_PX = 0.5

I8_1D = types.Array(types.int8, 1, "C")
I8_2D = types.Array(types.int8, 2, "C")
I32_2D = types.Array(types.int32, 2, "C")
I64_1D = types.Array(types.int64, 1, "C")
I64_2D = types.Array(types.int64, 2, "C")
F32_2D = types.Array(types.float32, 2, "C")
F64_2D = types.Array(types.float64, 2, "C")
F64_3D = types.Array(types.float64, 3, "C")


@njit(cache=True)
def _channels_match_within_radius(
    channel_a: int,
    channel_b: int,
    theta_radius: int,
    theta_count: int,
) -> bool:
    theta_a = _channel_theta(channel_a)
    dir_a = _channel_dir(channel_a)
    theta_b = _channel_theta(channel_b)
    dir_b = _channel_dir(channel_b)

    if theta_radius < 0:
        return False
    if theta_count <= 0:
        theta_count = 1

    # Typical callers use a small theta radius.  Avoid looping over every delta
    # for every candidate-pair comparison in the hot NMS kernels.
    if theta_radius < theta_count:
        theta_delta = theta_b - theta_a
        if dir_b == dir_a:
            return -theta_radius <= theta_delta <= theta_radius
        if dir_b == -dir_a:
            wrapped_low_delta = theta_delta - theta_count
            if -theta_radius <= wrapped_low_delta <= theta_radius:
                return True
            wrapped_high_delta = theta_delta + theta_count
            return -theta_radius <= wrapped_high_delta <= theta_radius
        return False

    # Preserve the original semantics for unusually large radii where repeated
    # wrap behavior is less obvious.
    for delta in range(-theta_radius, theta_radius + 1):
        if _matching_channel(theta_a, dir_a, delta, theta_count) == channel_b:
            return True
    return False


@njit(cache=True)
def _corner_channels_match_direct(
    channel_a: int,
    channel_b: int,
    other_channel_a: int,
    other_channel_b: int,
    theta_radius: int,
    theta_count: int,
) -> bool:
    return _channels_match_within_radius(
        channel_a,
        other_channel_a,
        theta_radius,
        theta_count,
    ) and _channels_match_within_radius(
        channel_b,
        other_channel_b,
        theta_radius,
        theta_count,
    )


@njit(cache=True)
def _corner_channel_relation(
    channel_a: int,
    channel_b: int,
    other_channel_a: int,
    other_channel_b: int,
    theta_radius: int,
    theta_count: int,
) -> int:
    """Return 1 for direct A/B match, 2 for swapped match, 0 for no match."""
    if _corner_channels_match_direct(
        channel_a,
        channel_b,
        other_channel_a,
        other_channel_b,
        theta_radius,
        theta_count,
    ):
        return 1
    if _corner_channels_match_direct(
        channel_a,
        channel_b,
        other_channel_b,
        other_channel_a,
        theta_radius,
        theta_count,
    ):
        return 2
    return 0


@njit(cache=True)
def _offset_in_disk(
    dx: int,
    dy: int,
    xy_bin_size: float,
    radius_px: float,
) -> bool:
    offset_x = float(dx) * xy_bin_size
    offset_y = float(dy) * xy_bin_size
    return offset_x * offset_x + offset_y * offset_y <= radius_px * radius_px


@njit(cache=True)
def _build_disk_offsets(
    radius_bins: int,
    xy_bin_size: float,
    radius_px: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    max_count = (2 * radius_bins + 1) * (2 * radius_bins + 1)
    offset_dx = np.empty(max_count, dtype=np.int64)
    offset_dy = np.empty(max_count, dtype=np.int64)
    count = 0
    for dy in range(-radius_bins, radius_bins + 1):
        for dx in range(-radius_bins, radius_bins + 1):
            if _offset_in_disk(dx, dy, xy_bin_size, radius_px):
                offset_dx[count] = dx
                offset_dy[count] = dy
                count += 1
    return offset_dx, offset_dy, count


@njit(cache=True)
def _offset_side_test_weight(
    dx: int,
    dy: int,
    theta_idx: int,
    theta_bin_size: float,
    xy_bin_size: float,
    radius_px: float,
    min_normal_step_px: float,
    tangent_slack_px: float,
    max_tangent_over_normal: float,
    theta_is_side_direction: bool,
) -> float:
    """
    Return a weight in [0, 1] if this integer xy offset is a valid sample for
    testing the ridge-local score of one side, otherwise 0.

    If theta_is_side_direction is False, theta is a Hough/rho normal angle:
        side_perpendicular = hough_normal = (cos(theta), sin(theta))
        side_tangent       = (-sin(theta), cos(theta))

    If theta_is_side_direction is True, theta is the side/ridge tangent angle:
        side_tangent       = (cos(theta), sin(theta))
        side_perpendicular = (-sin(theta), cos(theta))

    The current pipeline should pass theta_is_side_direction=False because
    corner_theta_a/b are Hough normal theta-bin indices.

    The key difference from v4/v6 is that a move with some normal component is
    not automatically accepted.  It is rejected when it is too much of an
    along-ridge/tangent move for this side.
    """
    if dx == 0 and dy == 0:
        return 0.0

    offset_x = float(dx) * xy_bin_size
    offset_y = float(dy) * xy_bin_size
    distance_sq = offset_x * offset_x + offset_y * offset_y
    if distance_sq > radius_px * radius_px:
        return 0.0
    if distance_sq <= 0.0:
        return 0.0

    theta = float(theta_idx) * theta_bin_size
    if theta_is_side_direction:
        tangent_x = math.cos(theta)
        tangent_y = math.sin(theta)
        normal_x = -math.sin(theta)
        normal_y = math.cos(theta)
    else:
        normal_x = math.cos(theta)
        normal_y = math.sin(theta)
        tangent_x = -math.sin(theta)
        tangent_y = math.cos(theta)

    along_normal = offset_x * normal_x + offset_y * normal_y
    if along_normal < 0.0:
        along_normal = -along_normal
    if along_normal < min_normal_step_px:
        return 0.0

    along_tangent = offset_x * tangent_x + offset_y * tangent_y
    if along_tangent < 0.0:
        along_tangent = -along_tangent

    if max_tangent_over_normal < 0.0:
        max_tangent_over_normal = 0.0
    tangent_limit = tangent_slack_px + max_tangent_over_normal * along_normal
    if along_tangent > tangent_limit:
        return 0.0

    return along_normal / math.sqrt(distance_sq)


@njit(cache=True, parallel=True)
def _build_offset_side_test_weights(
    theta_count: int,
    radius_bins: int,
    theta_bin_size: float,
    xy_bin_size: float,
    radius_px: float,
    min_normal_step_px: float,
    tangent_slack_px: float,
    max_tangent_over_normal: float,
    theta_is_side_direction: bool,
) -> np.ndarray:
    weights = np.zeros(
        (theta_count, 2 * radius_bins + 1, 2 * radius_bins + 1),
        dtype=np.float64,
    )
    for theta_idx in prange(theta_count):
        for dy in range(-radius_bins, radius_bins + 1):
            for dx in range(-radius_bins, radius_bins + 1):
                weights[theta_idx, dy + radius_bins, dx + radius_bins] = (
                    _offset_side_test_weight(
                        dx,
                        dy,
                        theta_idx,
                        theta_bin_size,
                        xy_bin_size,
                        radius_px,
                        min_normal_step_px,
                        tangent_slack_px,
                        max_tangent_over_normal,
                        theta_is_side_direction,
                    )
                )
    return weights


@njit(cache=True)
def _lookup_offset_side_test_weight(
    weights: np.ndarray,
    theta_idx: int,
    dx: int,
    dy: int,
    radius_bins: int,
) -> float:
    if dx < -radius_bins or dx > radius_bins:
        return 0.0
    if dy < -radius_bins or dy > radius_bins:
        return 0.0
    theta_count = weights.shape[0]
    if theta_count <= 0:
        return 0.0
    return float(
        weights[int(theta_idx) % theta_count, dy + radius_bins, dx + radius_bins]
    )


@njit(cache=True)
def _update_side_error_from_other_side(
    current_score: float,
    other_score: float,
    weight: float,
    current_error: float,
    weight_score_improvement: bool,
) -> float:
    improvement = other_score - current_score
    if improvement <= 0.0:
        return current_error

    if weight_score_improvement:
        improvement = improvement * weight

    if improvement > current_error:
        return improvement
    return current_error


@njit(cache=True)
def _two_side_score_dominates(
    score_a: float,
    score_b: float,
    other_score_a: float,
    other_score_b: float,
    score_dominance_epsilon: float,
) -> bool:
    """
    Strict two-side Pareto dominance.  This is not a combined score.
    """
    if other_score_a < score_a - score_dominance_epsilon:
        return False
    if other_score_b < score_b - score_dominance_epsilon:
        return False
    if other_score_a > score_a + score_dominance_epsilon:
        return True
    if other_score_b > score_b + score_dominance_epsilon:
        return True
    return False


@njit(cache=True)
def _directional_tested_side_other_wins(
    score_a: float,
    score_b: float,
    other_score_a: float,
    other_score_b: float,
    check_a: bool,
    check_b: bool,
    score_epsilon: float,
) -> bool:
    """
    Direction-wise NMS predicate.

    The offset may test A only, B only, both, or neither.  The other candidate
    wins only on the side(s) that this offset actually tests.  For tested sides,
    it must be no worse on all tested sides and strictly better on at least one
    tested side.

    This is intentionally not a combined score.  It is a per-side Pareto test
    over the subset of sides made meaningful by the displacement geometry.
    """
    if not check_a and not check_b:
        return False

    strictly_better = False

    if check_a:
        if other_score_a < score_a - score_epsilon:
            return False
        if other_score_a > score_a + score_epsilon:
            strictly_better = True

    if check_b:
        if other_score_b < score_b - score_epsilon:
            return False
        if other_score_b > score_b + score_epsilon:
            strictly_better = True

    return strictly_better


@njit(cache=True)
def _ridge_ok_count(ok_a: int, ok_b: int) -> int:
    count = 0
    if ok_a != 0:
        count += 1
    if ok_b != 0:
        count += 1
    return count


@njit(cache=True)
def _single_ok_side_score(
    ok_a: int,
    ok_b: int,
    score_a: float,
    score_b: float,
) -> float:
    if ok_a != 0 and ok_b == 0:
        return score_a
    if ok_b != 0 and ok_a == 0:
        return score_b
    return 0.0


@njit(cache=True)
def _ridge_rank_other_wins(
    error_a: float,
    error_b: float,
    ok_a: int,
    ok_b: int,
    score_a: float,
    score_b: float,
    other_error_a: float,
    other_error_b: float,
    other_ok_a: int,
    other_ok_b: int,
    other_score_a: float,
    other_score_b: float,
    ridge_rank_epsilon: float,
    single_side_score_epsilon: float,
    stable_tie_break: bool,
    touched_idx: int,
    slot: int,
    other_touched_idx: int,
    other_slot: int,
) -> bool:
    """
    Pure ridge-local rank.

    No score sum, mean, product, harmonic mean, or combined corner strength is
    used.  The only score comparison here is the score of a side that is itself
    ridge-local, and it is only used when both corners have exactly one
    ridge-local side.

    Rank order:
        1. More ridge-local sides wins.
        2. If both have exactly one ridge-local side, the larger score on that
           ridge-local side wins.  This catches cases where each candidate is
           locally good for one side only, but one of those side-ridge samples
           is clearly stronger.
        3. Smaller worst-side ridge residual wins.
        4. Smaller best-side ridge residual wins.
        5. Optional stable integer tie-break.

    Because every pairwise comparison has a deterministic maximum, local NMS
    with this rank cannot erase a whole finite component merely because no
    sampled point is optimal on both ridges.
    """
    count = _ridge_ok_count(ok_a, ok_b)
    other_count = _ridge_ok_count(other_ok_a, other_ok_b)

    if other_count > count:
        return True
    if other_count < count:
        return False

    if count == 1:
        this_single_score = _single_ok_side_score(ok_a, ok_b, score_a, score_b)
        other_single_score = _single_ok_side_score(
            other_ok_a,
            other_ok_b,
            other_score_a,
            other_score_b,
        )
        if other_single_score > this_single_score + single_side_score_epsilon:
            return True
        if other_single_score < this_single_score - single_side_score_epsilon:
            return False

    error_max = error_a
    if error_b > error_max:
        error_max = error_b
    other_error_max = other_error_a
    if other_error_b > other_error_max:
        other_error_max = other_error_b

    if other_error_max < error_max - ridge_rank_epsilon:
        return True
    if other_error_max > error_max + ridge_rank_epsilon:
        return False

    error_min = error_a
    if error_b < error_min:
        error_min = error_b
    other_error_min = other_error_a
    if other_error_b < other_error_min:
        other_error_min = other_error_b

    if other_error_min < error_min - ridge_rank_epsilon:
        return True
    if other_error_min > error_min + ridge_rank_epsilon:
        return False

    if stable_tie_break:
        if other_touched_idx < touched_idx:
            return True
        if other_touched_idx == touched_idx and other_slot < slot:
            return True

    return False


@njit(cache=True, parallel=True)
def _compute_corner_xy_sidewise_ridge_errors(
    touched_pixels: np.ndarray,
    pixel_offsets: np.ndarray,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
    theta_bin_size: float,
    side_theta_radius: int,
    radius_px: float,
    min_normal_step_px: float,
    tangent_slack_px: float,
    max_tangent_over_normal: float,
    theta_is_side_direction: bool,
    ridge_tolerance: float,
    weight_score_improvement: bool,
    side_test_weights: np.ndarray,
    corner_counts: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    ridge_error_a: np.ndarray,
    ridge_error_b: np.ndarray,
    first_ridge_optimal: np.ndarray,
    second_ridge_optimal: np.ndarray,
    first_pixel_mask: np.ndarray,
    second_pixel_mask: np.ndarray,
    count_grid: np.ndarray,
) -> None:
    theta_count = 0
    if theta_bin_size > 0.0:
        theta_count = int(round(math.pi / theta_bin_size))
    if theta_count <= 0:
        theta_count = 1

    radius_bins = side_test_weights.shape[1] // 2
    max_slots = corner_theta_a.shape[1]

    for touched_idx in prange(touched_pixels.shape[0]):
        pixel_idx = int(touched_pixels[touched_idx])
        x_bin = pixel_idx % grid_width
        y_bin = pixel_idx // grid_width

        local_first_count = 0
        local_second_count = 0
        local_both_count = 0

        count = int(corner_counts[touched_idx])
        if count > max_slots:
            count = max_slots

        for slot in range(count):
            theta_a = int(corner_theta_a[touched_idx, slot])
            theta_b = int(corner_theta_b[touched_idx, slot])
            channel_a = _direction_channel(
                theta_a,
                int(corner_dir_a[touched_idx, slot]),
            )
            channel_b = _direction_channel(
                theta_b,
                int(corner_dir_b[touched_idx, slot]),
            )

            score_a = float(corner_score_a[touched_idx, slot])
            score_b = float(corner_score_b[touched_idx, slot])
            error_a = 0.0
            error_b = 0.0

            for dy in range(-radius_bins, radius_bins + 1):
                other_y = y_bin + dy
                if other_y < 0 or other_y >= grid_height:
                    continue

                for dx in range(-radius_bins, radius_bins + 1):
                    other_x = x_bin + dx
                    if other_x < 0 or other_x >= grid_width:
                        continue

                    weight_a = _lookup_offset_side_test_weight(
                        side_test_weights,
                        theta_a,
                        dx,
                        dy,
                        radius_bins,
                    )
                    weight_b = _lookup_offset_side_test_weight(
                        side_test_weights,
                        theta_b,
                        dx,
                        dy,
                        radius_bins,
                    )
                    if weight_a <= 0.0 and weight_b <= 0.0:
                        continue

                    other_pixel = other_y * grid_width + other_x
                    other_start = int(pixel_offsets[other_pixel])
                    other_end = int(pixel_offsets[other_pixel + 1])
                    if other_start >= other_end:
                        continue

                    other_touched_idx = other_start
                    other_count = int(corner_counts[other_touched_idx])
                    if other_count > max_slots:
                        other_count = max_slots

                    for other_slot in range(other_count):
                        if other_touched_idx == touched_idx and other_slot == slot:
                            continue

                        other_theta_a = int(
                            corner_theta_a[other_touched_idx, other_slot])
                        other_theta_b = int(
                            corner_theta_b[other_touched_idx, other_slot])
                        other_channel_a = _direction_channel(
                            other_theta_a,
                            int(corner_dir_a[other_touched_idx, other_slot]),
                        )
                        other_channel_b = _direction_channel(
                            other_theta_b,
                            int(corner_dir_b[other_touched_idx, other_slot]),
                        )
                        other_score_a = float(
                            corner_score_a[other_touched_idx, other_slot]
                        )
                        other_score_b = float(
                            corner_score_b[other_touched_idx, other_slot]
                        )

                        # Current side A can be invalidated by either side of
                        # the neighboring corner, as long as the side channel
                        # itself matches.  We do not require the whole corner
                        # pair to match for a one-side ridge derivative test.
                        if weight_a > 0.0:
                            if _channels_match_within_radius(
                                channel_a,
                                other_channel_a,
                                side_theta_radius,
                                theta_count,
                            ):
                                error_a = _update_side_error_from_other_side(
                                    score_a,
                                    other_score_a,
                                    weight_a,
                                    error_a,
                                    weight_score_improvement,
                                )
                            if _channels_match_within_radius(
                                channel_a,
                                other_channel_b,
                                side_theta_radius,
                                theta_count,
                            ):
                                error_a = _update_side_error_from_other_side(
                                    score_a,
                                    other_score_b,
                                    weight_a,
                                    error_a,
                                    weight_score_improvement,
                                )

                        if weight_b > 0.0:
                            if _channels_match_within_radius(
                                channel_b,
                                other_channel_a,
                                side_theta_radius,
                                theta_count,
                            ):
                                error_b = _update_side_error_from_other_side(
                                    score_b,
                                    other_score_a,
                                    weight_b,
                                    error_b,
                                    weight_score_improvement,
                                )
                            if _channels_match_within_radius(
                                channel_b,
                                other_channel_b,
                                side_theta_radius,
                                theta_count,
                            ):
                                error_b = _update_side_error_from_other_side(
                                    score_b,
                                    other_score_b,
                                    weight_b,
                                    error_b,
                                    weight_score_improvement,
                                )

            ridge_error_a[touched_idx, slot] = error_a
            ridge_error_b[touched_idx, slot] = error_b

            first_ok = 0
            second_ok = 0
            if error_a <= ridge_tolerance:
                first_ok = 1
            if error_b <= ridge_tolerance:
                second_ok = 1

            first_ridge_optimal[touched_idx, slot] = first_ok
            second_ridge_optimal[touched_idx, slot] = second_ok

            if first_ok != 0:
                first_pixel_mask[touched_idx] = 1
                local_first_count += 1
            if second_ok != 0:
                second_pixel_mask[touched_idx] = 1
                local_second_count += 1
            if first_ok != 0 and second_ok != 0:
                local_both_count += 1

        count_grid[touched_idx, 0] = local_first_count
        count_grid[touched_idx, 1] = local_second_count
        count_grid[touched_idx, 2] = local_both_count


@njit(cache=True, parallel=True)
def _mark_corner_xy_ridge_nms(
    touched_pixels: np.ndarray,
    pixel_offsets: np.ndarray,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
    theta_bin_size: float,
    theta_radius: int,
    radius_px: float,
    ridge_tolerance: float,
    ridge_rank_epsilon: float,
    score_dominance_epsilon: float,
    single_side_score_epsilon: float,
    min_normal_step_px: float,
    tangent_slack_px: float,
    max_tangent_over_normal: float,
    theta_is_side_direction: bool,
    use_directional_pair_suppression: bool,
    use_ridge_rank_fallback: bool,
    require_both_ridge_optimal: bool,
    stable_tie_break: bool,
    corner_counts: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    ridge_error_a: np.ndarray,
    ridge_error_b: np.ndarray,
    first_ridge_optimal: np.ndarray,
    second_ridge_optimal: np.ndarray,
    corner_keep: np.ndarray,
    corner_pixel_mask: np.ndarray,
    count_grid: np.ndarray,
) -> None:
    theta_count = 0
    if theta_bin_size > 0.0:
        theta_count = int(round(math.pi / theta_bin_size))
    if theta_count <= 0:
        theta_count = 1

    radius_bins = int(math.ceil(radius_px / xy_bin_size))
    max_slots = corner_theta_a.shape[1]

    for touched_idx in prange(touched_pixels.shape[0]):
        pixel_idx = int(touched_pixels[touched_idx])
        x_bin = pixel_idx % grid_width
        y_bin = pixel_idx // grid_width

        local_keep_count = 0
        local_suppressed_count = 0
        local_hard_suppressed_count = 0

        count = int(corner_counts[touched_idx])
        if count > max_slots:
            count = max_slots

        for slot in range(count):
            theta_a = int(corner_theta_a[touched_idx, slot])
            theta_b = int(corner_theta_b[touched_idx, slot])
            channel_a = _direction_channel(
                theta_a,
                int(corner_dir_a[touched_idx, slot]),
            )
            channel_b = _direction_channel(
                theta_b,
                int(corner_dir_b[touched_idx, slot]),
            )
            score_a = float(corner_score_a[touched_idx, slot])
            score_b = float(corner_score_b[touched_idx, slot])
            error_a = float(ridge_error_a[touched_idx, slot])
            error_b = float(ridge_error_b[touched_idx, slot])
            ok_a = int(first_ridge_optimal[touched_idx, slot])
            ok_b = int(second_ridge_optimal[touched_idx, slot])

            keep = 1

            # Optional v5-style hard local-maximum semantics.  This is off by
            # default in v6 because it can create cycles and erase an entire
            # local corner region when no sampled point is optimal on both
            # ridges.
            if require_both_ridge_optimal:
                if error_a > ridge_tolerance or error_b > ridge_tolerance:
                    keep = 0
                    local_hard_suppressed_count += 1

            if keep != 0:
                for dy in range(-radius_bins, radius_bins + 1):
                    other_y = y_bin + dy
                    if other_y < 0 or other_y >= grid_height:
                        continue

                    for dx in range(-radius_bins, radius_bins + 1):
                        other_x = x_bin + dx
                        if other_x < 0 or other_x >= grid_width:
                            continue
                        if not _offset_in_disk(dx, dy, xy_bin_size, radius_px):
                            continue

                        other_pixel = other_y * grid_width + other_x
                        other_start = int(pixel_offsets[other_pixel])
                        other_end = int(pixel_offsets[other_pixel + 1])
                        if other_start >= other_end:
                            continue

                        other_touched_idx = other_start
                        other_count = int(corner_counts[other_touched_idx])
                        if other_count > max_slots:
                            other_count = max_slots

                        for other_slot in range(other_count):
                            if other_touched_idx == touched_idx and other_slot == slot:
                                continue

                            other_channel_a = _direction_channel(
                                int(corner_theta_a[other_touched_idx, other_slot]),
                                int(corner_dir_a[other_touched_idx, other_slot]),
                            )
                            other_channel_b = _direction_channel(
                                int(corner_theta_b[other_touched_idx, other_slot]),
                                int(corner_dir_b[other_touched_idx, other_slot]),
                            )
                            relation = _corner_channel_relation(
                                channel_a,
                                channel_b,
                                other_channel_a,
                                other_channel_b,
                                theta_radius,
                                theta_count,
                            )
                            if relation == 0:
                                continue

                            if relation == 1:
                                other_score_a = float(
                                    corner_score_a[other_touched_idx,
                                                   other_slot]
                                )
                                other_score_b = float(
                                    corner_score_b[other_touched_idx,
                                                   other_slot]
                                )
                                other_error_a = float(
                                    ridge_error_a[other_touched_idx,
                                                  other_slot]
                                )
                                other_error_b = float(
                                    ridge_error_b[other_touched_idx,
                                                  other_slot]
                                )
                                other_ok_a = int(
                                    first_ridge_optimal[other_touched_idx,
                                                        other_slot]
                                )
                                other_ok_b = int(
                                    second_ridge_optimal[other_touched_idx,
                                                         other_slot]
                                )
                            else:
                                other_score_a = float(
                                    corner_score_b[other_touched_idx,
                                                   other_slot]
                                )
                                other_score_b = float(
                                    corner_score_a[other_touched_idx,
                                                   other_slot]
                                )
                                other_error_a = float(
                                    ridge_error_b[other_touched_idx,
                                                  other_slot]
                                )
                                other_error_b = float(
                                    ridge_error_a[other_touched_idx,
                                                  other_slot]
                                )
                                other_ok_a = int(
                                    second_ridge_optimal[other_touched_idx,
                                                         other_slot]
                                )
                                other_ok_b = int(
                                    first_ridge_optimal[other_touched_idx,
                                                        other_slot]
                                )

                            # Always keep this obvious full-corner dominance rule:
                            # if the other corner is no worse on both matched
                            # sides and strictly better on at least one, this
                            # corner is not a local maximum.
                            if _two_side_score_dominates(
                                score_a,
                                score_b,
                                other_score_a,
                                other_score_b,
                                score_dominance_epsilon,
                            ):
                                keep = 0
                                break

                            if use_directional_pair_suppression:
                                weight_a = _offset_side_test_weight(
                                    dx,
                                    dy,
                                    theta_a,
                                    theta_bin_size,
                                    xy_bin_size,
                                    radius_px,
                                    min_normal_step_px,
                                    tangent_slack_px,
                                    max_tangent_over_normal,
                                    theta_is_side_direction,
                                )
                                weight_b = _offset_side_test_weight(
                                    dx,
                                    dy,
                                    theta_b,
                                    theta_bin_size,
                                    xy_bin_size,
                                    radius_px,
                                    min_normal_step_px,
                                    tangent_slack_px,
                                    max_tangent_over_normal,
                                    theta_is_side_direction,
                                )
                                if _directional_tested_side_other_wins(
                                    score_a,
                                    score_b,
                                    other_score_a,
                                    other_score_b,
                                    weight_a > 0.0,
                                    weight_b > 0.0,
                                    score_dominance_epsilon,
                                ):
                                    keep = 0
                                    break

                            if use_ridge_rank_fallback:
                                if _ridge_rank_other_wins(
                                    error_a,
                                    error_b,
                                    ok_a,
                                    ok_b,
                                    score_a,
                                    score_b,
                                    other_error_a,
                                    other_error_b,
                                    other_ok_a,
                                    other_ok_b,
                                    other_score_a,
                                    other_score_b,
                                    ridge_rank_epsilon,
                                    single_side_score_epsilon,
                                    stable_tie_break,
                                    touched_idx,
                                    slot,
                                    other_touched_idx,
                                    other_slot,
                                ):
                                    keep = 0
                                    break

                        if keep == 0:
                            break
                    if keep == 0:
                        break

            corner_keep[touched_idx, slot] = keep
            if keep != 0:
                corner_pixel_mask[touched_idx] = 1
                local_keep_count += 1
            else:
                local_suppressed_count += 1

        count_grid[touched_idx, 3] = local_keep_count
        count_grid[touched_idx, 4] = local_suppressed_count
        count_grid[touched_idx, 5] = local_hard_suppressed_count


@njit(cache=True, parallel=True)
def _compute_corner_xy_directional_graph_counts(
    touched_pixels: np.ndarray,
    pixel_offsets: np.ndarray,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
    theta_bin_size: float,
    theta_radius: int,
    radius_px: float,
    score_dominance_epsilon: float,
    min_normal_step_px: float,
    tangent_slack_px: float,
    max_tangent_over_normal: float,
    theta_is_side_direction: bool,
    side_test_weights: np.ndarray,
    radius_offset_dx: np.ndarray,
    radius_offset_dy: np.ndarray,
    radius_offset_count: int,
    corner_counts: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    directional_win_count: np.ndarray,
    directional_loss_count: np.ndarray,
    hard_dominated: np.ndarray,
) -> None:
    """
    Build a local directional dominance graph, but store only per-candidate
    graph counts.  This is the v8 cycle breaker.

    An edge j -> i exists if j suppresses i by either:
        * strict two-side Pareto dominance, or
        * the direction-wise tested-side rule.

    The old v7 used any incoming edge as an immediate kill, which can erase an
    entire patch when the directed graph has cycles.  v8 uses the same edges,
    but only hard-kills strict two-side dominance.  One-side directional edges
    contribute to win/loss counts, and the final NMS keeps local maxima of
    win_count - loss_count inside the conflict graph.

    This is still ridge logic only: no score sums, means, products, harmonic
    means, or combined corner strength are used.
    """
    theta_count = 0
    if theta_bin_size > 0.0:
        theta_count = int(round(math.pi / theta_bin_size))
    if theta_count <= 0:
        theta_count = 1

    radius_bins = side_test_weights.shape[1] // 2
    max_slots = corner_theta_a.shape[1]

    for touched_idx in prange(touched_pixels.shape[0]):
        pixel_idx = int(touched_pixels[touched_idx])
        x_bin = pixel_idx % grid_width
        y_bin = pixel_idx // grid_width

        count = int(corner_counts[touched_idx])
        if count > max_slots:
            count = max_slots

        for slot in range(count):
            theta_a = int(corner_theta_a[touched_idx, slot])
            theta_b = int(corner_theta_b[touched_idx, slot])
            channel_a = _direction_channel(
                theta_a,
                int(corner_dir_a[touched_idx, slot]),
            )
            channel_b = _direction_channel(
                theta_b,
                int(corner_dir_b[touched_idx, slot]),
            )
            score_a = float(corner_score_a[touched_idx, slot])
            score_b = float(corner_score_b[touched_idx, slot])

            wins = 0
            losses = 0
            hard = 0

            for offset_idx in range(radius_offset_count):
                dx = int(radius_offset_dx[offset_idx])
                dy = int(radius_offset_dy[offset_idx])
                other_y = y_bin + dy
                if other_y < 0 or other_y >= grid_height:
                    continue

                other_x = x_bin + dx
                if other_x < 0 or other_x >= grid_width:
                    continue

                other_pixel = other_y * grid_width + other_x
                other_start = int(pixel_offsets[other_pixel])
                other_end = int(pixel_offsets[other_pixel + 1])
                if other_start >= other_end:
                    continue

                other_touched_idx = other_start
                other_count = int(corner_counts[other_touched_idx])
                if other_count > max_slots:
                    other_count = max_slots

                for other_slot in range(other_count):
                        if other_touched_idx == touched_idx and other_slot == slot:
                            continue

                        raw_other_theta_a = int(
                            corner_theta_a[other_touched_idx, other_slot]
                        )
                        raw_other_theta_b = int(
                            corner_theta_b[other_touched_idx, other_slot]
                        )
                        raw_other_channel_a = _direction_channel(
                            raw_other_theta_a,
                            int(corner_dir_a[other_touched_idx, other_slot]),
                        )
                        raw_other_channel_b = _direction_channel(
                            raw_other_theta_b,
                            int(corner_dir_b[other_touched_idx, other_slot]),
                        )

                        relation = _corner_channel_relation(
                            channel_a,
                            channel_b,
                            raw_other_channel_a,
                            raw_other_channel_b,
                            theta_radius,
                            theta_count,
                        )
                        if relation == 0:
                            continue

                        raw_other_score_a = float(
                            corner_score_a[other_touched_idx, other_slot]
                        )
                        raw_other_score_b = float(
                            corner_score_b[other_touched_idx, other_slot]
                        )

                        # Scores of the neighbor expressed in the current
                        # candidate's A/B ordering.
                        if relation == 1:
                            other_score_a = raw_other_score_a
                            other_score_b = raw_other_score_b
                            current_as_other_a = score_a
                            current_as_other_b = score_b
                            other_theta_a = raw_other_theta_a
                            other_theta_b = raw_other_theta_b
                        else:
                            other_score_a = raw_other_score_b
                            other_score_b = raw_other_score_a
                            current_as_other_a = score_b
                            current_as_other_b = score_a
                            other_theta_a = raw_other_theta_b
                            other_theta_b = raw_other_theta_a

                        # Incoming edge: neighbor suppresses current.
                        incoming = False
                        if _two_side_score_dominates(
                            score_a,
                            score_b,
                            other_score_a,
                            other_score_b,
                            score_dominance_epsilon,
                        ):
                            incoming = True
                            hard = 1
                        else:
                            weight_a = _lookup_offset_side_test_weight(
                                side_test_weights,
                                theta_a,
                                dx,
                                dy,
                                radius_bins,
                            )
                            weight_b = _lookup_offset_side_test_weight(
                                side_test_weights,
                                theta_b,
                                dx,
                                dy,
                                radius_bins,
                            )
                            if _directional_tested_side_other_wins(
                                score_a,
                                score_b,
                                other_score_a,
                                other_score_b,
                                weight_a > 0.0,
                                weight_b > 0.0,
                                score_dominance_epsilon,
                            ):
                                incoming = True

                        if incoming:
                            losses += 1

                        # Outgoing edge: current suppresses neighbor.  This is
                        # evaluated in the neighbor's A/B ordering and with the
                        # reverse offset, because the side tested by an offset
                        # belongs to the candidate being challenged.
                        outgoing = False
                        if _two_side_score_dominates(
                            raw_other_score_a,
                            raw_other_score_b,
                            current_as_other_a,
                            current_as_other_b,
                            score_dominance_epsilon,
                        ):
                            outgoing = True
                        else:
                            other_weight_a = _lookup_offset_side_test_weight(
                                side_test_weights,
                                other_theta_a,
                                -dx,
                                -dy,
                                radius_bins,
                            )
                            other_weight_b = _lookup_offset_side_test_weight(
                                side_test_weights,
                                other_theta_b,
                                -dx,
                                -dy,
                                radius_bins,
                            )
                            if _directional_tested_side_other_wins(
                                raw_other_score_a,
                                raw_other_score_b,
                                current_as_other_a,
                                current_as_other_b,
                                other_weight_a > 0.0,
                                other_weight_b > 0.0,
                                score_dominance_epsilon,
                            ):
                                outgoing = True

                        if outgoing:
                            wins += 1

            directional_win_count[touched_idx, slot] = wins
            directional_loss_count[touched_idx, slot] = losses
            hard_dominated[touched_idx, slot] = hard


@njit(cache=True)
def _component_contains_candidate(
    comp_touched: np.ndarray,
    comp_slot: np.ndarray,
    comp_size: int,
    touched_idx: int,
    slot: int,
) -> bool:
    for i in range(comp_size):
        if int(comp_touched[i]) == touched_idx and int(comp_slot[i]) == slot:
            return True
    return False


@njit(cache=True)
def _component_touched_seen_before(
    comp_touched: np.ndarray,
    end: int,
    touched_idx: int,
) -> bool:
    for i in range(end):
        if int(comp_touched[i]) == touched_idx:
            return True
    return False


@njit(cache=True)
def _component_other_better_both_candidate(
    score_a: float,
    score_b: float,
    other_score_a: float,
    other_score_b: float,
    balance: int,
    other_balance: int,
    score_dominance_epsilon: float,
    stable_tie_break: bool,
    touched_idx: int,
    slot: int,
    other_touched_idx: int,
    other_slot: int,
) -> bool:
    """
    Comparator used only between both-ridge-local candidates in the same
    connected component.

    No combined score is used.  The order is:
        1. strict two-side Pareto dominance,
        2. directional graph balance,
        3. stable integer tie-break.
    """
    if _two_side_score_dominates(
        score_a,
        score_b,
        other_score_a,
        other_score_b,
        score_dominance_epsilon,
    ):
        return True
    if _two_side_score_dominates(
        other_score_a,
        other_score_b,
        score_a,
        score_b,
        score_dominance_epsilon,
    ):
        return False

    if other_balance > balance:
        return True
    if other_balance < balance:
        return False

    if stable_tie_break:
        if other_touched_idx < touched_idx:
            return True
        if other_touched_idx == touched_idx and other_slot < slot:
            return True

    return False


@njit(cache=True)
def _component_other_better_fallback_candidate(
    error_a: float,
    error_b: float,
    ok_a: int,
    ok_b: int,
    balance: int,
    other_error_a: float,
    other_error_b: float,
    other_ok_a: int,
    other_ok_b: int,
    other_balance: int,
    ridge_rank_epsilon: float,
    stable_tie_break: bool,
    touched_idx: int,
    slot: int,
    other_touched_idx: int,
    other_slot: int,
) -> bool:
    """
    Comparator when a component has no both-ridge-local candidate.

    This is still ridge/graph logic only:
        1. higher directional graph balance,
        2. more ridge-local sides,
        3. smaller worst-side ridge residual,
        4. smaller best-side ridge residual,
        5. stable integer tie-break.
    """
    if other_balance > balance:
        return True
    if other_balance < balance:
        return False

    count = _ridge_ok_count(ok_a, ok_b)
    other_count = _ridge_ok_count(other_ok_a, other_ok_b)
    if other_count > count:
        return True
    if other_count < count:
        return False

    error_max = error_a
    if error_b > error_max:
        error_max = error_b
    other_error_max = other_error_a
    if other_error_b > other_error_max:
        other_error_max = other_error_b
    if other_error_max < error_max - ridge_rank_epsilon:
        return True
    if other_error_max > error_max + ridge_rank_epsilon:
        return False

    error_min = error_a
    if error_b < error_min:
        error_min = error_b
    other_error_min = other_error_a
    if other_error_b < other_error_min:
        other_error_min = other_error_b
    if other_error_min < error_min - ridge_rank_epsilon:
        return True
    if other_error_min > error_min + ridge_rank_epsilon:
        return False

    if stable_tie_break:
        if other_touched_idx < touched_idx:
            return True
        if other_touched_idx == touched_idx and other_slot < slot:
            return True

    return False


@njit(cache=True, parallel=True)
def _mark_corner_xy_connected_component_nms(
    touched_pixels: np.ndarray,
    pixel_offsets: np.ndarray,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
    theta_bin_size: float,
    theta_radius: int,
    component_radius_px: float,
    component_prominence_radius_px: float,
    ridge_rank_epsilon: float,
    score_dominance_epsilon: float,
    both_component_min_side_fraction: float,
    stable_tie_break: bool,
    max_component_candidates: int,
    component_offset_dx: np.ndarray,
    component_offset_dy: np.ndarray,
    component_offset_count: int,
    prominence_offset_dx: np.ndarray,
    prominence_offset_dy: np.ndarray,
    prominence_offset_count: int,
    corner_counts: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    ridge_error_a: np.ndarray,
    ridge_error_b: np.ndarray,
    first_ridge_optimal: np.ndarray,
    second_ridge_optimal: np.ndarray,
    directional_win_count: np.ndarray,
    directional_loss_count: np.ndarray,
    hard_dominated: np.ndarray,
    corner_keep: np.ndarray,
    corner_pixel_mask: np.ndarray,
    count_grid: np.ndarray,
) -> None:
    """
    Connected-component NMS over compatible local candidates.

    Connectivity is transitive: two candidates are in the same component if
    there is a chain of compatible candidates where each adjacent pair is within
    component_radius_px.  Hard-dominated candidates may act as bridges, but they
    are never chosen as representatives.

    If a component contains at least one non-hard both-ridge-local candidate
    whose two side scores are separately prominent relative to this compatible
    component, only one such both-ridge representative is kept.  This collapses
    one-sided ridge representatives into the actual corner intersection without
    letting a tiny short-segment local maximum anchor the whole component.

    If a component contains no prominent both-ridge-local candidate, one fallback
    representative is kept using the v8 directional graph balance plus ridge
    residual tie-breaks.
    """
    theta_count = 0
    if theta_bin_size > 0.0:
        theta_count = int(round(math.pi / theta_bin_size))
    if theta_count <= 0:
        theta_count = 1

    max_slots = corner_theta_a.shape[1]

    if max_component_candidates < 1:
        max_component_candidates = 1

    for touched_idx in prange(touched_pixels.shape[0]):
        pixel_idx = int(touched_pixels[touched_idx])
        x_bin = pixel_idx % grid_width
        y_bin = pixel_idx // grid_width

        local_keep_count = 0
        local_suppressed_count = 0
        local_hard_suppressed_count = 0

        count = int(corner_counts[touched_idx])
        if count > max_slots:
            count = max_slots

        comp_touched = np.empty(max_component_candidates, dtype=np.int64)
        comp_slot = np.empty(max_component_candidates, dtype=np.int64)

        for slot in range(count):
            if int(hard_dominated[touched_idx, slot]) != 0:
                corner_keep[touched_idx, slot] = 0
                local_suppressed_count += 1
                local_hard_suppressed_count += 1
                continue

            comp_size = 1
            comp_touched[0] = touched_idx
            comp_slot[0] = slot
            head = 0
            overflow = 0

            # Breadth-first expansion of the compatible connected component.
            while head < comp_size:
                member_touched_idx = int(comp_touched[head])
                member_slot = int(comp_slot[head])
                head += 1

                member_pixel_idx = int(touched_pixels[member_touched_idx])
                member_x = member_pixel_idx % grid_width
                member_y = member_pixel_idx // grid_width
                member_channel_a = _direction_channel(
                    int(corner_theta_a[member_touched_idx, member_slot]),
                    int(corner_dir_a[member_touched_idx, member_slot]),
                )
                member_channel_b = _direction_channel(
                    int(corner_theta_b[member_touched_idx, member_slot]),
                    int(corner_dir_b[member_touched_idx, member_slot]),
                )

                for offset_idx in range(component_offset_count):
                    dx = int(component_offset_dx[offset_idx])
                    dy = int(component_offset_dy[offset_idx])
                    other_y = member_y + dy
                    if other_y < 0 or other_y >= grid_height:
                        continue

                    other_x = member_x + dx
                    if other_x < 0 or other_x >= grid_width:
                        continue

                    other_pixel = other_y * grid_width + other_x
                    other_start = int(pixel_offsets[other_pixel])
                    other_end = int(pixel_offsets[other_pixel + 1])
                    if other_start >= other_end:
                        continue

                    other_touched_idx = other_start
                    other_count = int(corner_counts[other_touched_idx])
                    if other_count > max_slots:
                        other_count = max_slots

                    for other_slot in range(other_count):
                        other_channel_a = _direction_channel(
                            int(corner_theta_a[other_touched_idx, other_slot]),
                            int(corner_dir_a[other_touched_idx, other_slot]),
                        )
                        other_channel_b = _direction_channel(
                            int(corner_theta_b[other_touched_idx, other_slot]),
                            int(corner_dir_b[other_touched_idx, other_slot]),
                        )
                        relation = _corner_channel_relation(
                            member_channel_a,
                            member_channel_b,
                            other_channel_a,
                            other_channel_b,
                            theta_radius,
                            theta_count,
                        )
                        if relation == 0:
                            continue

                        if _component_contains_candidate(
                            comp_touched,
                            comp_slot,
                            comp_size,
                            other_touched_idx,
                            other_slot,
                        ):
                            continue

                        if comp_size < max_component_candidates:
                            comp_touched[comp_size] = other_touched_idx
                            comp_slot[comp_size] = other_slot
                            comp_size += 1
                        else:
                            overflow = 1

            # The old v9 logic treated any both-ridge candidate as a
            # component anchor.  That is too strong: a short shifted segment can
            # have a tiny local maximum with ridge=(1,1), even while the main
            # component has much larger evidence on both sides.  Prominence is
            # evaluated below after mapping component scores into the current
            # candidate's A/B ordering.
            has_both = 0

            theta_a = int(corner_theta_a[touched_idx, slot])
            theta_b = int(corner_theta_b[touched_idx, slot])
            channel_a = _direction_channel(
                theta_a, int(corner_dir_a[touched_idx, slot]))
            channel_b = _direction_channel(
                theta_b, int(corner_dir_b[touched_idx, slot]))
            score_a = float(corner_score_a[touched_idx, slot])
            score_b = float(corner_score_b[touched_idx, slot])
            error_a = float(ridge_error_a[touched_idx, slot])
            error_b = float(ridge_error_b[touched_idx, slot])
            ok_a = int(first_ridge_optimal[touched_idx, slot])
            ok_b = int(second_ridge_optimal[touched_idx, slot])
            wins = int(directional_win_count[touched_idx, slot])
            losses = int(directional_loss_count[touched_idx, slot])
            balance = wins - losses

            # v11: evaluate side prominence against a larger compatible
            # neighborhood, not only against the connected component.  This is
            # what suppresses a separate nearby short/shifted segment whose own
            # component is locally valid but weak compared with the main ridge.
            component_max_a = 0.0
            component_max_b = 0.0
            ref_has_external = 0

            for k_ref in range(comp_size):
                ref_touched_idx = int(comp_touched[k_ref])
                if _component_touched_seen_before(
                    comp_touched,
                    k_ref,
                    ref_touched_idx,
                ):
                    continue
                ref_pixel_idx = int(touched_pixels[ref_touched_idx])
                ref_x = ref_pixel_idx % grid_width
                ref_y = ref_pixel_idx // grid_width

                for offset_ref in range(prominence_offset_count):
                    dx_ref = int(prominence_offset_dx[offset_ref])
                    dy_ref = int(prominence_offset_dy[offset_ref])
                    other_y_ref = ref_y + dy_ref
                    if other_y_ref < 0 or other_y_ref >= grid_height:
                        continue

                    other_x_ref = ref_x + dx_ref
                    if other_x_ref < 0 or other_x_ref >= grid_width:
                        continue

                    other_pixel_ref = other_y_ref * grid_width + other_x_ref
                    other_start_ref = int(pixel_offsets[other_pixel_ref])
                    other_end_ref = int(pixel_offsets[other_pixel_ref + 1])
                    if other_start_ref >= other_end_ref:
                        continue

                    other_touched_idx = other_start_ref
                    other_count = int(corner_counts[other_touched_idx])
                    if other_count > max_slots:
                        other_count = max_slots

                    for other_slot in range(other_count):
                        if int(hard_dominated[other_touched_idx, other_slot]) != 0:
                            continue

                        other_channel_a = _direction_channel(
                            int(corner_theta_a[other_touched_idx, other_slot]),
                            int(corner_dir_a[other_touched_idx, other_slot]),
                        )
                        other_channel_b = _direction_channel(
                            int(corner_theta_b[other_touched_idx, other_slot]),
                            int(corner_dir_b[other_touched_idx, other_slot]),
                        )
                        relation = _corner_channel_relation(
                            channel_a,
                            channel_b,
                            other_channel_a,
                            other_channel_b,
                            theta_radius,
                            theta_count,
                        )
                        if relation == 0:
                            continue

                        if relation == 1:
                            mapped_score_a = float(
                                corner_score_a[other_touched_idx, other_slot])
                            mapped_score_b = float(
                                corner_score_b[other_touched_idx, other_slot])
                        else:
                            mapped_score_a = float(
                                corner_score_b[other_touched_idx, other_slot])
                            mapped_score_b = float(
                                corner_score_a[other_touched_idx, other_slot])

                        if mapped_score_a > component_max_a:
                            component_max_a = mapped_score_a
                        if mapped_score_b > component_max_b:
                            component_max_b = mapped_score_b

                        if not _component_contains_candidate(
                            comp_touched,
                            comp_slot,
                            comp_size,
                            other_touched_idx,
                            other_slot,
                        ):
                            ref_has_external = 1

            min_prominent_a = both_component_min_side_fraction * component_max_a
            min_prominent_b = both_component_min_side_fraction * component_max_b

            current_prominent_both = 0
            if ok_a != 0 and ok_b != 0:
                if score_a + score_dominance_epsilon >= min_prominent_a and score_b + score_dominance_epsilon >= min_prominent_b:
                    current_prominent_both = 1

            for k in range(comp_size):
                other_touched_idx = int(comp_touched[k])
                other_slot = int(comp_slot[k])
                if int(hard_dominated[other_touched_idx, other_slot]) != 0:
                    continue
                if int(first_ridge_optimal[other_touched_idx, other_slot]) == 0:
                    continue
                if int(second_ridge_optimal[other_touched_idx, other_slot]) == 0:
                    continue

                other_channel_a = _direction_channel(
                    int(corner_theta_a[other_touched_idx, other_slot]),
                    int(corner_dir_a[other_touched_idx, other_slot]),
                )
                other_channel_b = _direction_channel(
                    int(corner_theta_b[other_touched_idx, other_slot]),
                    int(corner_dir_b[other_touched_idx, other_slot]),
                )
                relation = _corner_channel_relation(
                    channel_a,
                    channel_b,
                    other_channel_a,
                    other_channel_b,
                    theta_radius,
                    theta_count,
                )
                if relation == 0:
                    continue

                if relation == 1:
                    mapped_score_a = float(
                        corner_score_a[other_touched_idx, other_slot])
                    mapped_score_b = float(
                        corner_score_b[other_touched_idx, other_slot])
                else:
                    mapped_score_a = float(
                        corner_score_b[other_touched_idx, other_slot])
                    mapped_score_b = float(
                        corner_score_a[other_touched_idx, other_slot])

                if mapped_score_a + score_dominance_epsilon >= min_prominent_a and mapped_score_b + score_dominance_epsilon >= min_prominent_b:
                    has_both = 1
                    break

            keep = 1

            if has_both != 0:
                # Collapse the whole component into one both-ridge representative.
                if current_prominent_both == 0:
                    keep = 0
                else:
                    for k in range(comp_size):
                        other_touched_idx = int(comp_touched[k])
                        other_slot = int(comp_slot[k])
                        if other_touched_idx == touched_idx and other_slot == slot:
                            continue
                        if int(hard_dominated[other_touched_idx, other_slot]) != 0:
                            continue
                        if int(first_ridge_optimal[other_touched_idx, other_slot]) == 0:
                            continue
                        if int(second_ridge_optimal[other_touched_idx, other_slot]) == 0:
                            continue

                        other_channel_a = _direction_channel(
                            int(corner_theta_a[other_touched_idx, other_slot]),
                            int(corner_dir_a[other_touched_idx, other_slot]),
                        )
                        other_channel_b = _direction_channel(
                            int(corner_theta_b[other_touched_idx, other_slot]),
                            int(corner_dir_b[other_touched_idx, other_slot]),
                        )
                        relation = _corner_channel_relation(
                            channel_a,
                            channel_b,
                            other_channel_a,
                            other_channel_b,
                            theta_radius,
                            theta_count,
                        )
                        if relation == 0:
                            continue

                        if relation == 1:
                            other_score_a = float(
                                corner_score_a[other_touched_idx, other_slot])
                            other_score_b = float(
                                corner_score_b[other_touched_idx, other_slot])
                        else:
                            other_score_a = float(
                                corner_score_b[other_touched_idx, other_slot])
                            other_score_b = float(
                                corner_score_a[other_touched_idx, other_slot])

                        if other_score_a + score_dominance_epsilon < min_prominent_a:
                            continue
                        if other_score_b + score_dominance_epsilon < min_prominent_b:
                            continue

                        other_balance = int(directional_win_count[other_touched_idx, other_slot]) - int(
                            directional_loss_count[other_touched_idx, other_slot])
                        if _component_other_better_both_candidate(
                            score_a,
                            score_b,
                            other_score_a,
                            other_score_b,
                            balance,
                            other_balance,
                            score_dominance_epsilon,
                            stable_tie_break,
                            touched_idx,
                            slot,
                            other_touched_idx,
                            other_slot,
                        ):
                            keep = 0
                            break
            else:
                # Fallback when the sampled component has no exact both-ridge
                # point.  v11 first checks whether this component has any
                # candidate that is separately prominent on both sides relative
                # to the larger reference neighborhood.  If a nearby external
                # component has much stronger side evidence and none of this
                # component's candidates are prominent, this component keeps no
                # representative.
                has_prominent_fallback = 0
                current_prominent_fallback = 0
                if score_a + score_dominance_epsilon >= min_prominent_a and score_b + score_dominance_epsilon >= min_prominent_b:
                    current_prominent_fallback = 1

                for k_prom in range(comp_size):
                    prom_touched_idx = int(comp_touched[k_prom])
                    prom_slot = int(comp_slot[k_prom])
                    if int(hard_dominated[prom_touched_idx, prom_slot]) != 0:
                        continue

                    prom_channel_a = _direction_channel(
                        int(corner_theta_a[prom_touched_idx, prom_slot]),
                        int(corner_dir_a[prom_touched_idx, prom_slot]),
                    )
                    prom_channel_b = _direction_channel(
                        int(corner_theta_b[prom_touched_idx, prom_slot]),
                        int(corner_dir_b[prom_touched_idx, prom_slot]),
                    )
                    prom_relation = _corner_channel_relation(
                        channel_a,
                        channel_b,
                        prom_channel_a,
                        prom_channel_b,
                        theta_radius,
                        theta_count,
                    )
                    if prom_relation == 0:
                        continue
                    if prom_relation == 1:
                        prom_score_a = float(
                            corner_score_a[prom_touched_idx, prom_slot])
                        prom_score_b = float(
                            corner_score_b[prom_touched_idx, prom_slot])
                    else:
                        prom_score_a = float(
                            corner_score_b[prom_touched_idx, prom_slot])
                        prom_score_b = float(
                            corner_score_a[prom_touched_idx, prom_slot])

                    if prom_score_a + score_dominance_epsilon >= min_prominent_a and prom_score_b + score_dominance_epsilon >= min_prominent_b:
                        has_prominent_fallback = 1
                        break

                if has_prominent_fallback != 0 and current_prominent_fallback == 0:
                    keep = 0
                elif has_prominent_fallback == 0 and ref_has_external != 0:
                    keep = 0
                else:
                    for k in range(comp_size):
                        other_touched_idx = int(comp_touched[k])
                        other_slot = int(comp_slot[k])
                        if other_touched_idx == touched_idx and other_slot == slot:
                            continue
                        if int(hard_dominated[other_touched_idx, other_slot]) != 0:
                            continue
                        if has_prominent_fallback != 0:
                            other_channel_a = _direction_channel(
                                int(corner_theta_a[other_touched_idx, other_slot]),
                                int(corner_dir_a[other_touched_idx, other_slot]),
                            )
                            other_channel_b = _direction_channel(
                                int(corner_theta_b[other_touched_idx, other_slot]),
                                int(corner_dir_b[other_touched_idx, other_slot]),
                            )
                            other_relation = _corner_channel_relation(
                                channel_a,
                                channel_b,
                                other_channel_a,
                                other_channel_b,
                                theta_radius,
                                theta_count,
                            )
                            if other_relation == 0:
                                continue
                            if other_relation == 1:
                                other_mapped_score_a = float(
                                    corner_score_a[other_touched_idx, other_slot])
                                other_mapped_score_b = float(
                                    corner_score_b[other_touched_idx, other_slot])
                            else:
                                other_mapped_score_a = float(
                                    corner_score_b[other_touched_idx, other_slot])
                                other_mapped_score_b = float(
                                    corner_score_a[other_touched_idx, other_slot])
                            if other_mapped_score_a + score_dominance_epsilon < min_prominent_a:
                                continue
                            if other_mapped_score_b + score_dominance_epsilon < min_prominent_b:
                                continue

                        other_balance = int(directional_win_count[other_touched_idx, other_slot]) - int(
                            directional_loss_count[other_touched_idx, other_slot])
                        if _component_other_better_fallback_candidate(
                            error_a,
                            error_b,
                            ok_a,
                            ok_b,
                            balance,
                            float(
                                ridge_error_a[other_touched_idx, other_slot]),
                            float(
                                ridge_error_b[other_touched_idx, other_slot]),
                            int(first_ridge_optimal[other_touched_idx, other_slot]),
                            int(second_ridge_optimal[other_touched_idx, other_slot]),
                            other_balance,
                            ridge_rank_epsilon,
                            stable_tie_break,
                            touched_idx,
                            slot,
                            other_touched_idx,
                            other_slot,
                        ):
                            keep = 0
                            break

            corner_keep[touched_idx, slot] = keep
            if keep != 0:
                corner_pixel_mask[touched_idx] = 1
                local_keep_count += 1
            else:
                local_suppressed_count += 1

        count_grid[touched_idx, 3] = local_keep_count
        count_grid[touched_idx, 4] = local_suppressed_count
        count_grid[touched_idx, 5] = local_hard_suppressed_count


@njit(cache=True, parallel=True)
def _mark_corner_xy_directional_graph_nms(
    touched_pixels: np.ndarray,
    pixel_offsets: np.ndarray,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
    theta_bin_size: float,
    theta_radius: int,
    radius_px: float,
    score_dominance_epsilon: float,
    min_normal_step_px: float,
    tangent_slack_px: float,
    max_tangent_over_normal: float,
    theta_is_side_direction: bool,
    stable_tie_break: bool,
    side_test_weights: np.ndarray,
    radius_offset_dx: np.ndarray,
    radius_offset_dy: np.ndarray,
    radius_offset_count: int,
    corner_counts: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    directional_win_count: np.ndarray,
    directional_loss_count: np.ndarray,
    hard_dominated: np.ndarray,
    corner_keep: np.ndarray,
    corner_pixel_mask: np.ndarray,
    count_grid: np.ndarray,
) -> None:
    """
    Final v8 NMS.

    Strict two-side dominated candidates are still removed immediately.  For
    one-side directional conflicts, do not kill merely because one incoming
    edge exists.  Instead, keep local maxima of the directional graph balance:

        balance = outgoing_directional_wins - incoming_directional_losses

    inside the same local compatibility/conflict neighborhood.  This breaks
    cycles without using a combined score made from score_a/score_b.
    """
    theta_count = 0
    if theta_bin_size > 0.0:
        theta_count = int(round(math.pi / theta_bin_size))
    if theta_count <= 0:
        theta_count = 1

    radius_bins = side_test_weights.shape[1] // 2
    max_slots = corner_theta_a.shape[1]

    for touched_idx in prange(touched_pixels.shape[0]):
        pixel_idx = int(touched_pixels[touched_idx])
        x_bin = pixel_idx % grid_width
        y_bin = pixel_idx // grid_width

        local_keep_count = 0
        local_suppressed_count = 0
        local_hard_suppressed_count = 0

        count = int(corner_counts[touched_idx])
        if count > max_slots:
            count = max_slots

        for slot in range(count):
            if int(hard_dominated[touched_idx, slot]) != 0:
                corner_keep[touched_idx, slot] = 0
                local_suppressed_count += 1
                local_hard_suppressed_count += 1
                continue

            theta_a = int(corner_theta_a[touched_idx, slot])
            theta_b = int(corner_theta_b[touched_idx, slot])
            channel_a = _direction_channel(
                theta_a,
                int(corner_dir_a[touched_idx, slot]),
            )
            channel_b = _direction_channel(
                theta_b,
                int(corner_dir_b[touched_idx, slot]),
            )
            score_a = float(corner_score_a[touched_idx, slot])
            score_b = float(corner_score_b[touched_idx, slot])
            wins = int(directional_win_count[touched_idx, slot])
            losses = int(directional_loss_count[touched_idx, slot])
            balance = wins - losses

            keep = 1

            for offset_idx in range(radius_offset_count):
                dx = int(radius_offset_dx[offset_idx])
                dy = int(radius_offset_dy[offset_idx])
                other_y = y_bin + dy
                if other_y < 0 or other_y >= grid_height:
                    continue

                other_x = x_bin + dx
                if other_x < 0 or other_x >= grid_width:
                    continue

                other_pixel = other_y * grid_width + other_x
                other_start = int(pixel_offsets[other_pixel])
                other_end = int(pixel_offsets[other_pixel + 1])
                if other_start >= other_end:
                    continue

                other_touched_idx = other_start
                other_count = int(corner_counts[other_touched_idx])
                if other_count > max_slots:
                    other_count = max_slots

                for other_slot in range(other_count):
                    if other_touched_idx == touched_idx and other_slot == slot:
                        continue
                    if int(hard_dominated[other_touched_idx, other_slot]) != 0:
                        continue

                    raw_other_theta_a = int(
                        corner_theta_a[other_touched_idx, other_slot]
                    )
                    raw_other_theta_b = int(
                        corner_theta_b[other_touched_idx, other_slot]
                    )
                    raw_other_channel_a = _direction_channel(
                        raw_other_theta_a,
                        int(corner_dir_a[other_touched_idx, other_slot]),
                    )
                    raw_other_channel_b = _direction_channel(
                        raw_other_theta_b,
                        int(corner_dir_b[other_touched_idx, other_slot]),
                    )
                    relation = _corner_channel_relation(
                        channel_a,
                        channel_b,
                        raw_other_channel_a,
                        raw_other_channel_b,
                        theta_radius,
                        theta_count,
                    )
                    if relation == 0:
                        continue

                    raw_other_score_a = float(
                        corner_score_a[other_touched_idx, other_slot]
                    )
                    raw_other_score_b = float(
                        corner_score_b[other_touched_idx, other_slot]
                    )

                    if relation == 1:
                        other_score_a = raw_other_score_a
                        other_score_b = raw_other_score_b
                        current_as_other_a = score_a
                        current_as_other_b = score_b
                        other_theta_a = raw_other_theta_a
                        other_theta_b = raw_other_theta_b
                    else:
                        other_score_a = raw_other_score_b
                        other_score_b = raw_other_score_a
                        current_as_other_a = score_b
                        current_as_other_b = score_a
                        other_theta_a = raw_other_theta_b
                        other_theta_b = raw_other_theta_a

                    # Only compare graph balance inside an actual conflict edge.
                    incoming = False
                    if _two_side_score_dominates(
                        score_a,
                        score_b,
                        other_score_a,
                        other_score_b,
                        score_dominance_epsilon,
                    ):
                        incoming = True
                    else:
                        weight_a = _lookup_offset_side_test_weight(
                            side_test_weights,
                            theta_a,
                            dx,
                            dy,
                            radius_bins,
                        )
                        weight_b = _lookup_offset_side_test_weight(
                            side_test_weights,
                            theta_b,
                            dx,
                            dy,
                            radius_bins,
                        )
                        if _directional_tested_side_other_wins(
                            score_a,
                            score_b,
                            other_score_a,
                            other_score_b,
                            weight_a > 0.0,
                            weight_b > 0.0,
                            score_dominance_epsilon,
                        ):
                            incoming = True

                    outgoing = False
                    if _two_side_score_dominates(
                        raw_other_score_a,
                        raw_other_score_b,
                        current_as_other_a,
                        current_as_other_b,
                        score_dominance_epsilon,
                    ):
                        outgoing = True
                    else:
                        other_weight_a = _lookup_offset_side_test_weight(
                            side_test_weights,
                            other_theta_a,
                            -dx,
                            -dy,
                            radius_bins,
                        )
                        other_weight_b = _lookup_offset_side_test_weight(
                            side_test_weights,
                            other_theta_b,
                            -dx,
                            -dy,
                            radius_bins,
                        )
                        if _directional_tested_side_other_wins(
                            raw_other_score_a,
                            raw_other_score_b,
                            current_as_other_a,
                            current_as_other_b,
                            other_weight_a > 0.0,
                            other_weight_b > 0.0,
                            score_dominance_epsilon,
                        ):
                            outgoing = True

                    if not incoming and not outgoing:
                        continue

                    other_wins = int(
                        directional_win_count[other_touched_idx, other_slot])
                    other_losses = int(
                        directional_loss_count[other_touched_idx, other_slot])
                    other_balance = other_wins - other_losses

                    if other_balance > balance:
                        keep = 0
                        break
                    if other_balance == balance and stable_tie_break:
                        if other_touched_idx < touched_idx:
                            keep = 0
                            break
                        if other_touched_idx == touched_idx and other_slot < slot:
                            keep = 0
                            break

                if keep == 0:
                    break

            corner_keep[touched_idx, slot] = keep
            if keep != 0:
                corner_pixel_mask[touched_idx] = 1
                local_keep_count += 1
            else:
                local_suppressed_count += 1

        count_grid[touched_idx, 3] = local_keep_count
        count_grid[touched_idx, 4] = local_suppressed_count
        count_grid[touched_idx, 5] = local_hard_suppressed_count


def mark_corner_xy_ridge_local_optima(
    touched_pixels: np.ndarray,
    pixel_offsets: np.ndarray,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
    theta_bin_size: float,
    theta_radius: int,
    radius_px: float,
    corner_counts: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    *,
    ridge_tolerance: float = 0.0,
    ridge_rank_epsilon: float | None = None,
    score_dominance_epsilon: float = 0.0,
    single_side_score_epsilon: float | None = None,
    side_theta_radius: int | None = None,
    min_normal_step_px: float | None = None,
    tangent_slack_px: float = 0.0,
    max_tangent_over_normal: float = 1.0,
    theta_is_side_direction: bool = False,
    weight_score_improvement: bool = False,
    use_directional_pair_suppression: bool = True,
    use_ridge_rank_fallback: bool = False,
    require_both_ridge_optimal: bool = False,
    stable_tie_break: bool = True,
    use_connected_component_nms: bool = True,
    component_radius_px: float | None = None,
    component_prominence_radius_px: float | None = None,
    max_component_candidates: int = 512,
    both_component_min_side_fraction: float = 0.10,
):
    """
    Survivor-safe ridge-local corner selection.

    The current pipeline stores corner_theta_a/b as Hough normal theta-bin
    indices, not side tangent angles, so theta_is_side_direction defaults to
    False.  dir_a/b are used only through oriented channel matching.

    Ridge residuals are side-wise:
        side A of current may compare to side A or side B of another candidate
        side B of current may compare to side A or side B of another candidate
    provided the oriented side channel matches within side_theta_radius.

    Final NMS is survivor-safe by default:
        side residuals define a ridge rank, but candidates are not hard-killed
        merely because one side has a better nearby sample.  This avoids v5's
        empty-region failure mode.  Set require_both_ridge_optimal=True only for
        debugging the strict local-maximum predicate.

    The default final NMS uses directional tested-side Pareto suppression:
    a neighbor can only compare a side if the offset is a valid normal/tangent
    sample for that side.  Diagonal moves can compare both sides for orthogonal
    corners; mostly-tangent moves do not count for that side.

    use_ridge_rank_fallback is available for experiments, but defaults to False
    because the goal here is direction-wise NMS rather than a combined rank.

    No score sum, mean, product, harmonic mean, or combined score is used.

    Return values:
        side_a_count,
        side_b_count,
        both_side_count,
        kept_count,
        suppressed_count,
        hard_side_suppressed_count,
        first_ridge_optimal,
        second_ridge_optimal,
        corner_keep,
        first_pixel_mask,
        second_pixel_mask,
        corner_pixel_mask,
        ridge_error_a,
        ridge_error_b
    """
    if xy_bin_size <= 0.0:
        raise ValueError("xy_bin_size must be positive")
    if theta_bin_size <= 0.0:
        raise ValueError("theta_bin_size must be positive")
    if radius_px <= 0.0:
        raise ValueError("radius_px must be positive")

    if ridge_rank_epsilon is None:
        ridge_rank_epsilon = ridge_tolerance
    if single_side_score_epsilon is None:
        single_side_score_epsilon = score_dominance_epsilon
    if side_theta_radius is None:
        # Side ridge tests are allowed to be slightly more tolerant than the
        # final full-corner relation.  This catches common 1-2 bin drift such as
        # 282deg -> 284deg while keeping final corner matching unchanged.
        side_theta_radius = int(theta_radius) + 1
    if min_normal_step_px is None:
        min_normal_step_px = 0.5 * float(xy_bin_size)
    if tangent_slack_px < 0.0:
        tangent_slack_px = 0.0
    if max_tangent_over_normal < 0.0:
        max_tangent_over_normal = 0.0
    if component_radius_px is None:
        component_radius_px = radius_px
    if component_radius_px <= 0.0:
        component_radius_px = radius_px
    if component_prominence_radius_px is None:
        component_prominence_radius_px = 3.0 * component_radius_px
    if component_prominence_radius_px < component_radius_px:
        component_prominence_radius_px = component_radius_px
    if max_component_candidates < 1:
        max_component_candidates = 1
    if both_component_min_side_fraction < 0.0:
        both_component_min_side_fraction = 0.0

    theta_count = int(round(math.pi / float(theta_bin_size)))
    if theta_count <= 0:
        theta_count = 1
    radius_bins = int(math.ceil(float(radius_px) / float(xy_bin_size)))
    side_test_weights = _build_offset_side_test_weights(
        theta_count,
        radius_bins,
        float(theta_bin_size),
        float(xy_bin_size),
        float(radius_px),
        float(min_normal_step_px),
        float(tangent_slack_px),
        float(max_tangent_over_normal),
        bool(theta_is_side_direction),
    )
    radius_offset_dx, radius_offset_dy, radius_offset_count = _build_disk_offsets(
        radius_bins,
        float(xy_bin_size),
        float(radius_px),
    )
    component_radius_bins = int(
        math.ceil(float(component_radius_px) / float(xy_bin_size))
    )
    component_offset_dx, component_offset_dy, component_offset_count = (
        _build_disk_offsets(
            component_radius_bins,
            float(xy_bin_size),
            float(component_radius_px),
        )
    )
    prominence_radius_bins = int(
        math.ceil(float(component_prominence_radius_px) / float(xy_bin_size))
    )
    prominence_offset_dx, prominence_offset_dy, prominence_offset_count = (
        _build_disk_offsets(
            prominence_radius_bins,
            float(xy_bin_size),
            float(component_prominence_radius_px),
        )
    )

    first_ridge_optimal = np.zeros(corner_theta_a.shape, dtype=np.int8)
    second_ridge_optimal = np.zeros(corner_theta_a.shape, dtype=np.int8)
    corner_keep = np.zeros(corner_theta_a.shape, dtype=np.int8)

    first_pixel_mask = np.zeros(touched_pixels.shape[0], dtype=np.int8)
    second_pixel_mask = np.zeros(touched_pixels.shape[0], dtype=np.int8)
    corner_pixel_mask = np.zeros(touched_pixels.shape[0], dtype=np.int8)

    ridge_error_a = np.zeros(corner_theta_a.shape, dtype=np.float32)
    ridge_error_b = np.zeros(corner_theta_a.shape, dtype=np.float32)

    directional_win_count = np.zeros(corner_theta_a.shape, dtype=np.int32)
    directional_loss_count = np.zeros(corner_theta_a.shape, dtype=np.int32)
    hard_dominated = np.zeros(corner_theta_a.shape, dtype=np.int8)

    # Columns:
    #   0: side A ridge-optimal count
    #   1: side B ridge-optimal count
    #   2: both-side ridge-optimal count
    #   3: final kept count
    #   4: final suppressed count
    #   5: hard side-suppressed count
    count_grid = np.zeros((touched_pixels.shape[0], 6), dtype=np.int64)

    _strip_nms_debug_start = time.perf_counter()
    _compute_corner_xy_sidewise_ridge_errors(
        touched_pixels,
        pixel_offsets,
        int(grid_width),
        int(grid_height),
        float(xy_bin_size),
        float(theta_bin_size),
        int(side_theta_radius),
        float(radius_px),
        float(min_normal_step_px),
        float(tangent_slack_px),
        float(max_tangent_over_normal),
        bool(theta_is_side_direction),
        float(ridge_tolerance),
        bool(weight_score_improvement),
        side_test_weights,
        corner_counts,
        corner_theta_a,
        corner_theta_b,
        corner_dir_a,
        corner_dir_b,
        corner_score_a,
        corner_score_b,
        ridge_error_a,
        ridge_error_b,
        first_ridge_optimal,
        second_ridge_optimal,
        first_pixel_mask,
        second_pixel_mask,
        count_grid,
    )
    logger.debug(
        f"{(time.perf_counter() - _strip_nms_debug_start)*1000:.2f} ms for strip-NMS ridge side errors"
    )

    _strip_nms_debug_start = time.perf_counter()
    _compute_corner_xy_directional_graph_counts(
        touched_pixels,
        pixel_offsets,
        int(grid_width),
        int(grid_height),
        float(xy_bin_size),
        float(theta_bin_size),
        int(theta_radius),
        float(radius_px),
        float(score_dominance_epsilon),
        float(min_normal_step_px),
        float(tangent_slack_px),
        float(max_tangent_over_normal),
        bool(theta_is_side_direction),
        side_test_weights,
        radius_offset_dx,
        radius_offset_dy,
        int(radius_offset_count),
        corner_counts,
        corner_theta_a,
        corner_theta_b,
        corner_dir_a,
        corner_dir_b,
        corner_score_a,
        corner_score_b,
        directional_win_count,
        directional_loss_count,
        hard_dominated,
    )
    logger.debug(
        f"{(time.perf_counter() - _strip_nms_debug_start)*1000:.2f} ms for strip-NMS directional graph counts"
    )

    _strip_nms_debug_start = time.perf_counter()
    if use_connected_component_nms:
        _mark_corner_xy_connected_component_nms(
            touched_pixels,
            pixel_offsets,
            int(grid_width),
            int(grid_height),
            float(xy_bin_size),
            float(theta_bin_size),
            int(theta_radius),
            float(component_radius_px),
            float(component_prominence_radius_px),
            float(ridge_rank_epsilon),
            float(score_dominance_epsilon),
            float(both_component_min_side_fraction),
            bool(stable_tie_break),
            int(max_component_candidates),
            component_offset_dx,
            component_offset_dy,
            int(component_offset_count),
            prominence_offset_dx,
            prominence_offset_dy,
            int(prominence_offset_count),
            corner_counts,
            corner_theta_a,
            corner_theta_b,
            corner_dir_a,
            corner_dir_b,
            corner_score_a,
            corner_score_b,
            ridge_error_a,
            ridge_error_b,
            first_ridge_optimal,
            second_ridge_optimal,
            directional_win_count,
            directional_loss_count,
            hard_dominated,
            corner_keep,
            corner_pixel_mask,
            count_grid,
        )
        logger.debug(
            f"{(time.perf_counter() - _strip_nms_debug_start)*1000:.2f} ms for strip-NMS connected-component selection"
        )
    else:
        _mark_corner_xy_directional_graph_nms(
            touched_pixels,
            pixel_offsets,
            int(grid_width),
            int(grid_height),
            float(xy_bin_size),
            float(theta_bin_size),
            int(theta_radius),
            float(radius_px),
            float(score_dominance_epsilon),
            float(min_normal_step_px),
            float(tangent_slack_px),
            float(max_tangent_over_normal),
            bool(theta_is_side_direction),
            bool(stable_tie_break),
            side_test_weights,
            radius_offset_dx,
            radius_offset_dy,
            int(radius_offset_count),
            corner_counts,
            corner_theta_a,
            corner_theta_b,
            corner_dir_a,
            corner_dir_b,
            corner_score_a,
            corner_score_b,
            directional_win_count,
            directional_loss_count,
            hard_dominated,
            corner_keep,
            corner_pixel_mask,
            count_grid,
        )
        logger.debug(
            f"{(time.perf_counter() - _strip_nms_debug_start)*1000:.2f} ms for strip-NMS directional graph selection"
        )

    return (
        int(np.sum(count_grid[:, 0])),
        int(np.sum(count_grid[:, 1])),
        int(np.sum(count_grid[:, 2])),
        int(np.sum(count_grid[:, 3])),
        int(np.sum(count_grid[:, 4])),
        int(np.sum(count_grid[:, 5])),
        first_ridge_optimal,
        second_ridge_optimal,
        corner_keep,
        first_pixel_mask,
        second_pixel_mask,
        corner_pixel_mask,
        ridge_error_a,
        ridge_error_b,
    )


# Compatibility wrapper for the old function name.  This now uses the pipeline's
# Hough-normal theta convention by default.
def mark_corner_xy_strip_local_optima(
    touched_pixels: np.ndarray,
    pixel_offsets: np.ndarray,
    grid_width: int,
    grid_height: int,
    xy_bin_size: float,
    theta_bin_size: float,
    corner_counts: np.ndarray,
    corner_theta_a: np.ndarray,
    corner_theta_b: np.ndarray,
    corner_dir_a: np.ndarray,
    corner_dir_b: np.ndarray,
    corner_score_a: np.ndarray,
    corner_score_b: np.ndarray,
    *,
    theta_radius: int = DEFAULT_CORNER_NMS_THETA_RADIUS_BINS,
    radius_px: float = DEFAULT_CORNER_XY_STRIP_NMS_RADIUS_PX,
    strip_half_width_px: float = DEFAULT_CORNER_XY_STRIP_NMS_HALF_WIDTH_PX,
):
    # Kept as a keyword default for compatibility with older strip-NMS callers.
    # The current ridge-local implementation uses radius-based side tests.
    _ = strip_half_width_px

    (
        _side_a_count,
        _side_b_count,
        _both_side_count,
        kept_count,
        suppressed_count,
        _hard_side_suppressed_count,
        _first_ridge_optimal,
        _second_ridge_optimal,
        corner_keep,
        _first_pixel_mask,
        _second_pixel_mask,
        corner_pixel_mask,
        _ridge_error_a,
        _ridge_error_b,
    ) = mark_corner_xy_ridge_local_optima(
        touched_pixels,
        pixel_offsets,
        grid_width,
        grid_height,
        xy_bin_size,
        theta_bin_size,
        theta_radius,
        radius_px,
        corner_counts,
        corner_theta_a,
        corner_theta_b,
        corner_dir_a,
        corner_dir_b,
        corner_score_a,
        corner_score_b,
        ridge_tolerance=0.0,
        ridge_rank_epsilon=0.0,
        side_theta_radius=int(theta_radius) + 1,
        min_normal_step_px=0.5 * float(xy_bin_size),
        tangent_slack_px=0.0,
        max_tangent_over_normal=1.0,
        theta_is_side_direction=False,
        weight_score_improvement=False,
        use_directional_pair_suppression=True,
        use_ridge_rank_fallback=False,
        require_both_ridge_optimal=False,
        stable_tie_break=True,
        use_connected_component_nms=True,
        component_radius_px=radius_px,
        component_prominence_radius_px=3.0 * radius_px,
        max_component_candidates=512,
        both_component_min_side_fraction=0.10,
    )

    return (
        kept_count,
        suppressed_count,
        corner_keep,
        corner_pixel_mask,
    )


_build_offset_side_test_weights.compile(
    (
        int64,
        int64,
        float64,
        float64,
        float64,
        float64,
        float64,
        float64,
        boolean,
    )
)
_build_disk_offsets.compile((int64, float64, float64))

_compute_corner_xy_sidewise_ridge_errors.compile(
    (
        I64_1D,
        I64_1D,
        int64,
        int64,
        float64,
        float64,
        int64,
        float64,
        float64,
        float64,
        float64,
        boolean,
        float64,
        boolean,
        F64_3D,
        I64_1D,
        I64_2D,
        I64_2D,
        I8_2D,
        I8_2D,
        F64_2D,
        F64_2D,
        F32_2D,
        F32_2D,
        I8_2D,
        I8_2D,
        I8_1D,
        I8_1D,
        I64_2D,
    )
)

_compute_corner_xy_directional_graph_counts.compile(
    (
        I64_1D,
        I64_1D,
        int64,
        int64,
        float64,
        float64,
        int64,
        float64,
        float64,
        float64,
        float64,
        float64,
        boolean,
        F64_3D,
        I64_1D,
        I64_1D,
        int64,
        I64_1D,
        I64_2D,
        I64_2D,
        I8_2D,
        I8_2D,
        F64_2D,
        F64_2D,
        I32_2D,
        I32_2D,
        I8_2D,
    )
)

_mark_corner_xy_connected_component_nms.compile(
    (
        I64_1D,
        I64_1D,
        int64,
        int64,
        float64,
        float64,
        int64,
        float64,
        float64,
        float64,
        float64,
        float64,
        boolean,
        int64,
        I64_1D,
        I64_1D,
        int64,
        I64_1D,
        I64_1D,
        int64,
        I64_1D,
        I64_2D,
        I64_2D,
        I8_2D,
        I8_2D,
        F64_2D,
        F64_2D,
        F32_2D,
        F32_2D,
        I8_2D,
        I8_2D,
        I32_2D,
        I32_2D,
        I8_2D,
        I8_2D,
        I8_1D,
        I64_2D,
    )
)
