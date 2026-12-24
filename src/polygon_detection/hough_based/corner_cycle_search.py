from __future__ import annotations

import numpy as np
from numba import float64, int64, int8, njit

F64_1D = float64[::1]
I8_1D = int8[::1]
I64_1D = int64[::1]
I64_2D = int64[:, ::1]


@njit(cache=True)
def _build_outgoing_offsets(
    node_count: int,
    edge_from_corner: np.ndarray,
    out_offsets: np.ndarray,
) -> None:
    for edge_idx in range(edge_from_corner.shape[0]):
        src = int(edge_from_corner[edge_idx])
        if 0 <= src < node_count:
            out_offsets[src + 1] += 1
    for node_idx in range(node_count):
        out_offsets[node_idx + 1] += out_offsets[node_idx]


@njit(cache=True)
def _fill_outgoing_edges(
    edge_from_corner: np.ndarray,
    out_offsets: np.ndarray,
    write_offsets: np.ndarray,
    out_edges: np.ndarray,
) -> None:
    for edge_idx in range(edge_from_corner.shape[0]):
        src = int(edge_from_corner[edge_idx])
        if src < 0 or src + 1 >= out_offsets.shape[0]:
            continue
        write_idx = int(write_offsets[src])
        out_edges[write_idx] = edge_idx
        write_offsets[src] = write_idx + 1


@njit(cache=True, inline="always")
def _same_cycle_set(
    a0: int,
    a1: int,
    a2: int,
    a3: int,
    b0: int,
    b1: int,
    b2: int,
    b3: int,
) -> bool:
    hit0 = a0 == b0 or a0 == b1 or a0 == b2 or a0 == b3
    hit1 = a1 == b0 or a1 == b1 or a1 == b2 or a1 == b3
    hit2 = a2 == b0 or a2 == b1 or a2 == b2 or a2 == b3
    hit3 = a3 == b0 or a3 == b1 or a3 == b2 or a3 == b3
    return hit0 and hit1 and hit2 and hit3


@njit(cache=True)
def _count_strict_3_cycles(
    node_count: int,
    edge_from_side: np.ndarray,
    edge_to_corner: np.ndarray,
    edge_to_side: np.ndarray,
    edge_quality: np.ndarray,
    min_average_fill: float,
    out_offsets: np.ndarray,
    out_edges: np.ndarray,
) -> int:
    cycle_count = 0
    has_quality = edge_quality.shape[0] == edge_to_corner.shape[0]
    for start_node in range(node_count):
        start1 = int(out_offsets[start_node])
        end1 = int(out_offsets[start_node + 1])
        for pos1 in range(start1, end1):
            edge1 = int(out_edges[pos1])
            n2 = int(edge_to_corner[edge1])
            if n2 <= start_node:
                continue
            side2_in = int(edge_to_side[edge1])

            start2 = int(out_offsets[n2])
            end2 = int(out_offsets[n2 + 1])
            for pos2 in range(start2, end2):
                edge2 = int(out_edges[pos2])
                if int(edge_from_side[edge2]) == side2_in:
                    continue
                n3 = int(edge_to_corner[edge2])
                if n3 <= n2:
                    continue
                side3_in = int(edge_to_side[edge2])

                start3 = int(out_offsets[n3])
                end3 = int(out_offsets[n3 + 1])
                for pos3 in range(start3, end3):
                    edge3 = int(out_edges[pos3])
                    if int(edge_from_side[edge3]) == side3_in:
                        continue
                    if int(edge_to_corner[edge3]) != start_node:
                        continue
                    if int(edge_to_side[edge3]) == int(edge_from_side[edge1]):
                        continue
                    if min_average_fill > 0.0:
                        if not has_quality:
                            continue
                        average_fill = (
                            float(edge_quality[edge1])
                            + float(edge_quality[edge2])
                            + float(edge_quality[edge3])
                        ) / 3.0
                        if average_fill < min_average_fill:
                            continue
                    cycle_count += 1

    return cycle_count


@njit(cache=True)
def _count_strict_4_cycles(
    node_count: int,
    edge_from_side: np.ndarray,
    edge_to_corner: np.ndarray,
    edge_to_side: np.ndarray,
    edge_quality: np.ndarray,
    min_average_fill: float,
    out_offsets: np.ndarray,
    out_edges: np.ndarray,
) -> int:
    cycle_count = 0
    has_quality = edge_quality.shape[0] == edge_to_corner.shape[0]
    for start_node in range(node_count):
        start1 = int(out_offsets[start_node])
        end1 = int(out_offsets[start_node + 1])
        for pos1 in range(start1, end1):
            edge1 = int(out_edges[pos1])
            n2 = int(edge_to_corner[edge1])
            if n2 <= start_node:
                continue
            side2_in = int(edge_to_side[edge1])

            start2 = int(out_offsets[n2])
            end2 = int(out_offsets[n2 + 1])
            for pos2 in range(start2, end2):
                edge2 = int(out_edges[pos2])
                if int(edge_from_side[edge2]) == side2_in:
                    continue
                n3 = int(edge_to_corner[edge2])
                if n3 <= start_node or n3 == n2:
                    continue
                side3_in = int(edge_to_side[edge2])

                start3 = int(out_offsets[n3])
                end3 = int(out_offsets[n3 + 1])
                for pos3 in range(start3, end3):
                    edge3 = int(out_edges[pos3])
                    if int(edge_from_side[edge3]) == side3_in:
                        continue
                    n4 = int(edge_to_corner[edge3])
                    if n4 <= start_node or n4 <= n2 or n4 == n3:
                        continue
                    side4_in = int(edge_to_side[edge3])

                    start4 = int(out_offsets[n4])
                    end4 = int(out_offsets[n4 + 1])
                    for pos4 in range(start4, end4):
                        edge4 = int(out_edges[pos4])
                        if int(edge_from_side[edge4]) == side4_in:
                            continue
                        if int(edge_to_corner[edge4]) != start_node:
                            continue
                        if int(edge_to_side[edge4]) == int(edge_from_side[edge1]):
                            continue
                        if min_average_fill > 0.0:
                            if not has_quality:
                                continue
                            average_fill = 0.25 * (
                                float(edge_quality[edge1])
                                + float(edge_quality[edge2])
                                + float(edge_quality[edge3])
                                + float(edge_quality[edge4])
                            )
                            if average_fill < min_average_fill:
                                continue
                        cycle_count += 1

    return cycle_count


@njit(cache=True)
def _fill_strict_3_cycles(
    node_count: int,
    edge_from_side: np.ndarray,
    edge_to_corner: np.ndarray,
    edge_to_side: np.ndarray,
    edge_distance: np.ndarray,
    edge_quality: np.ndarray,
    min_average_fill: float,
    out_offsets: np.ndarray,
    out_edges: np.ndarray,
    out_cycle_nodes: np.ndarray,
    out_cycle_edges: np.ndarray,
    out_cycle_scores: np.ndarray,
    cycle_write_start: int,
) -> None:
    cycle_count = int(cycle_write_start)
    has_quality = edge_quality.shape[0] == edge_distance.shape[0]
    for start_node in range(node_count):
        start1 = int(out_offsets[start_node])
        end1 = int(out_offsets[start_node + 1])
        for pos1 in range(start1, end1):
            edge1 = int(out_edges[pos1])
            n2 = int(edge_to_corner[edge1])
            if n2 <= start_node:
                continue
            side2_in = int(edge_to_side[edge1])

            start2 = int(out_offsets[n2])
            end2 = int(out_offsets[n2 + 1])
            for pos2 in range(start2, end2):
                edge2 = int(out_edges[pos2])
                if int(edge_from_side[edge2]) == side2_in:
                    continue
                n3 = int(edge_to_corner[edge2])
                if n3 <= n2:
                    continue
                side3_in = int(edge_to_side[edge2])

                start3 = int(out_offsets[n3])
                end3 = int(out_offsets[n3 + 1])
                for pos3 in range(start3, end3):
                    edge3 = int(out_edges[pos3])
                    if int(edge_from_side[edge3]) == side3_in:
                        continue
                    if int(edge_to_corner[edge3]) != start_node:
                        continue
                    if int(edge_to_side[edge3]) == int(edge_from_side[edge1]):
                        continue
                    quality_sum = 0.0
                    if has_quality:
                        quality_sum = (
                            float(edge_quality[edge1])
                            + float(edge_quality[edge2])
                            + float(edge_quality[edge3])
                        )
                    if min_average_fill > 0.0:
                        if not has_quality:
                            continue
                        if quality_sum / 3.0 < min_average_fill:
                            continue
                    score = (
                        float(edge_distance[edge1])
                        + float(edge_distance[edge2])
                        + float(edge_distance[edge3])
                    )
                    if has_quality:
                        score += 0.05 * quality_sum

                    out_cycle_nodes[cycle_count, 0] = start_node
                    out_cycle_nodes[cycle_count, 1] = n2
                    out_cycle_nodes[cycle_count, 2] = n3
                    out_cycle_nodes[cycle_count, 3] = start_node
                    out_cycle_edges[cycle_count, 0] = edge1
                    out_cycle_edges[cycle_count, 1] = edge2
                    out_cycle_edges[cycle_count, 2] = edge3
                    out_cycle_edges[cycle_count, 3] = -1
                    out_cycle_scores[cycle_count] = score
                    cycle_count += 1


@njit(cache=True)
def _fill_strict_4_cycles(
    node_count: int,
    edge_from_side: np.ndarray,
    edge_to_corner: np.ndarray,
    edge_to_side: np.ndarray,
    edge_distance: np.ndarray,
    edge_quality: np.ndarray,
    min_average_fill: float,
    out_offsets: np.ndarray,
    out_edges: np.ndarray,
    out_cycle_nodes: np.ndarray,
    out_cycle_edges: np.ndarray,
    out_cycle_scores: np.ndarray,
    cycle_write_start: int,
) -> None:
    cycle_count = int(cycle_write_start)
    has_quality = edge_quality.shape[0] == edge_distance.shape[0]
    for start_node in range(node_count):
        start1 = int(out_offsets[start_node])
        end1 = int(out_offsets[start_node + 1])
        for pos1 in range(start1, end1):
            edge1 = int(out_edges[pos1])
            n2 = int(edge_to_corner[edge1])
            if n2 <= start_node:
                continue
            side2_in = int(edge_to_side[edge1])

            start2 = int(out_offsets[n2])
            end2 = int(out_offsets[n2 + 1])
            for pos2 in range(start2, end2):
                edge2 = int(out_edges[pos2])
                if int(edge_from_side[edge2]) == side2_in:
                    continue
                n3 = int(edge_to_corner[edge2])
                if n3 <= start_node or n3 == n2:
                    continue
                side3_in = int(edge_to_side[edge2])

                start3 = int(out_offsets[n3])
                end3 = int(out_offsets[n3 + 1])
                for pos3 in range(start3, end3):
                    edge3 = int(out_edges[pos3])
                    if int(edge_from_side[edge3]) == side3_in:
                        continue
                    n4 = int(edge_to_corner[edge3])
                    if n4 <= start_node or n4 <= n2 or n4 == n3:
                        continue
                    side4_in = int(edge_to_side[edge3])

                    start4 = int(out_offsets[n4])
                    end4 = int(out_offsets[n4 + 1])
                    for pos4 in range(start4, end4):
                        edge4 = int(out_edges[pos4])
                        if int(edge_from_side[edge4]) == side4_in:
                            continue
                        if int(edge_to_corner[edge4]) != start_node:
                            continue
                        if int(edge_to_side[edge4]) == int(edge_from_side[edge1]):
                            continue
                        quality_sum = 0.0
                        if has_quality:
                            quality_sum = (
                                float(edge_quality[edge1])
                                + float(edge_quality[edge2])
                                + float(edge_quality[edge3])
                                + float(edge_quality[edge4])
                            )
                        if min_average_fill > 0.0:
                            if not has_quality:
                                continue
                            if 0.25 * quality_sum < min_average_fill:
                                continue
                        score = (
                            float(edge_distance[edge1])
                            + float(edge_distance[edge2])
                            + float(edge_distance[edge3])
                            + float(edge_distance[edge4])
                        )
                        if has_quality:
                            score += 0.05 * quality_sum

                        out_cycle_nodes[cycle_count, 0] = start_node
                        out_cycle_nodes[cycle_count, 1] = n2
                        out_cycle_nodes[cycle_count, 2] = n3
                        out_cycle_nodes[cycle_count, 3] = n4
                        out_cycle_edges[cycle_count, 0] = edge1
                        out_cycle_edges[cycle_count, 1] = edge2
                        out_cycle_edges[cycle_count, 2] = edge3
                        out_cycle_edges[cycle_count, 3] = edge4
                        out_cycle_scores[cycle_count] = score
                        cycle_count += 1


def find_long_4_cycles(
    node_count: int,
    edge_from_corner: np.ndarray,
    edge_from_side: np.ndarray,
    edge_to_corner: np.ndarray,
    edge_to_side: np.ndarray,
    edge_distance: np.ndarray,
    edge_quality: np.ndarray | None = None,
    *,
    min_average_fill: float = 0.0,
    max_cycles: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return strict directed 3- and 4-cycles, ranked by total length.

    Triangles are encoded as four-node rows by repeating the first node in the
    fourth slot. Their fourth edge id is -1.
    """
    if max_cycles is not None and max_cycles < 1:
        raise ValueError("max_cycles must be positive")
    if min_average_fill < 0.0:
        raise ValueError("min_average_fill must be non-negative")
    from_corner = np.ascontiguousarray(edge_from_corner, dtype=np.int64)
    from_side = np.ascontiguousarray(edge_from_side, dtype=np.int8)
    to_corner = np.ascontiguousarray(edge_to_corner, dtype=np.int64)
    to_side = np.ascontiguousarray(edge_to_side, dtype=np.int8)
    distance = np.ascontiguousarray(edge_distance, dtype=np.float64)
    if edge_quality is None:
        quality = np.empty(0, dtype=np.float64)
    else:
        quality = np.ascontiguousarray(edge_quality, dtype=np.float64)

    edge_count = int(from_corner.shape[0])
    if (
        from_side.shape[0] != edge_count
        or to_corner.shape[0] != edge_count
        or to_side.shape[0] != edge_count
        or distance.shape[0] != edge_count
    ):
        raise ValueError("edge arrays must have equal length")
    if quality.shape[0] not in (0, edge_count):
        raise ValueError("edge_quality must be empty or match edge arrays")
    if min_average_fill > 0.0 and quality.shape[0] != edge_count:
        raise ValueError("edge_quality is required when min_average_fill is positive")

    out_offsets = np.zeros(int(node_count) + 1, dtype=np.int64)
    _build_outgoing_offsets(int(node_count), from_corner, out_offsets)
    out_edges = np.empty(edge_count, dtype=np.int64)
    write_offsets = out_offsets[:-1].copy()
    _fill_outgoing_edges(from_corner, out_offsets, write_offsets, out_edges)

    triangle_count = _count_strict_3_cycles(
        int(node_count),
        from_side,
        to_corner,
        to_side,
        quality,
        float(min_average_fill),
        out_offsets,
        out_edges,
    )
    quad_count = _count_strict_4_cycles(
        int(node_count),
        from_side,
        to_corner,
        to_side,
        quality,
        float(min_average_fill),
        out_offsets,
        out_edges,
    )
    cycle_count = triangle_count + quad_count
    cycle_nodes = np.empty((cycle_count, 4), dtype=np.int64)
    cycle_edges = np.empty((cycle_count, 4), dtype=np.int64)
    cycle_scores = np.empty(cycle_count, dtype=np.float64)
    if triangle_count > 0:
        _fill_strict_3_cycles(
            int(node_count),
            from_side,
            to_corner,
            to_side,
            distance,
            quality,
            float(min_average_fill),
            out_offsets,
            out_edges,
            cycle_nodes,
            cycle_edges,
            cycle_scores,
            0,
        )
    if quad_count > 0:
        _fill_strict_4_cycles(
            int(node_count),
            from_side,
            to_corner,
            to_side,
            distance,
            quality,
            float(min_average_fill),
            out_offsets,
            out_edges,
            cycle_nodes,
            cycle_edges,
            cycle_scores,
            int(triangle_count),
        )
    if max_cycles is None:
        return cycle_nodes, cycle_edges, cycle_scores

    order = np.argsort(cycle_scores)[::-1]
    if order.shape[0] > int(max_cycles):
        order = order[: int(max_cycles)]
    return cycle_nodes[order], cycle_edges[order], cycle_scores[order]


def find_four_long_cycles(
    node_count: int,
    edge_from_corner: np.ndarray,
    edge_from_side: np.ndarray,
    edge_to_corner: np.ndarray,
    edge_to_side: np.ndarray,
    edge_distance: np.ndarray,
    edge_quality: np.ndarray | None = None,
    *,
    min_average_fill: float = 0.0,
    max_cycles: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return find_long_4_cycles(
        node_count,
        edge_from_corner,
        edge_from_side,
        edge_to_corner,
        edge_to_side,
        edge_distance,
        edge_quality,
        min_average_fill=min_average_fill,
        max_cycles=max_cycles,
    )


_build_outgoing_offsets.compile((int64, I64_1D, I64_1D))
_fill_outgoing_edges.compile((I64_1D, I64_1D, I64_1D, I64_1D))
_same_cycle_set.compile((int64, int64, int64, int64, int64, int64, int64, int64))
_count_strict_3_cycles.compile(
    (
        int64,
        I8_1D,
        I64_1D,
        I8_1D,
        F64_1D,
        float64,
        I64_1D,
        I64_1D,
    )
)
_count_strict_4_cycles.compile(
    (
        int64,
        I8_1D,
        I64_1D,
        I8_1D,
        F64_1D,
        float64,
        I64_1D,
        I64_1D,
    )
)
_fill_strict_3_cycles.compile(
    (
        int64,
        I8_1D,
        I64_1D,
        I8_1D,
        F64_1D,
        F64_1D,
        float64,
        I64_1D,
        I64_1D,
        I64_2D,
        I64_2D,
        F64_1D,
        int64,
    )
)
_fill_strict_4_cycles.compile(
    (
        int64,
        I8_1D,
        I64_1D,
        I8_1D,
        F64_1D,
        F64_1D,
        float64,
        I64_1D,
        I64_1D,
        I64_2D,
        I64_2D,
        F64_1D,
        int64,
    )
)
