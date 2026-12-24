from loguru import logger
import numpy as np
from numba import njit


@njit(cache=True)
def extract_quadrilateral_edges(
    cluster_centers,      # (N, 2)
    cluster_dirs,         # (N, 2)
    uv_u, uv_v, uv_offsets,
    lr_l, lr_r, lr_offsets,
    active_labels,        # (N_pairs,) from cluster_peak_pairs
    pair_x,               # (N_pairs,) physical x coords of the pairs
    pair_y,               # (N_pairs,) physical y coords of the pairs
    quantization_step,
    min_side_length, max_side_length,
    band_half_width,
    angle_tol,
):
    N = cluster_centers.shape[0]
    N_pairs = active_labels.shape[0]
    cos_tol = np.cos(angle_tol)

    # ---------------------------------------------------------
    # 1. Build CSR Mapping: Cluster ID -> List of Cell (X, Y)
    # ---------------------------------------------------------
    counts = np.zeros(N, dtype=np.int32)
    for p in range(N_pairs):
        cid = active_labels[p]
        if cid >= 0:
            counts[cid] += 1

    head = np.empty(N + 1, dtype=np.int32)
    head[0] = 0
    for i in range(N):
        head[i + 1] = head[i] + counts[i]

    cell_x = np.empty(head[N], dtype=np.float64)
    cell_y = np.empty(head[N], dtype=np.float64)
    write_offsets = head[:-1].copy()

    for p in range(N_pairs):
        cid = active_labels[p]
        if cid >= 0:
            w = write_offsets[cid]
            cell_x[w] = pair_x[p]
            cell_y[w] = pair_y[p]
            write_offsets[cid] += 1

    # ---------------------------------------------------------
    # 2. Main Edge Extraction
    # ---------------------------------------------------------
    max_edges = N * (N - 1) // 2
    out_i = np.empty(max_edges, dtype=np.int32)
    out_j = np.empty(max_edges, dtype=np.int32)
    out_dir_i = np.empty(max_edges, dtype=np.int32)
    out_dir_j = np.empty(max_edges, dtype=np.int32)
    out_coverage = np.empty(max_edges, dtype=np.float64)
    out_length = np.empty(max_edges, dtype=np.float64)
    edge_count = 0

    for i in range(N):
        for j in range(i):
            cx_i, cy_i = cluster_centers[i]
            cx_j, cy_j = cluster_centers[j]

            dx_ij = cx_j - cx_i
            dy_ij = cy_j - cy_i
            dist_ij = np.sqrt(dx_ij**2 + dy_ij**2)

            if dist_ij < min_side_length or dist_ij > max_side_length:
                continue

            v_ij_x = dx_ij / dist_ij
            v_ij_y = dy_ij / dist_ij

            # -------------------------------------------------
            # 1. Select Main Directions (Closest to v_ij and -v_ij)
            # -------------------------------------------------
            # For i: compare against v_ij
            di_0 = cluster_dirs[i, 0]
            di_1 = cluster_dirs[i, 1]
            dot_i_0 = np.cos(di_0)*v_ij_x + np.sin(di_0)*v_ij_y
            dot_i_1 = np.cos(di_1)*v_ij_x + np.sin(di_1)*v_ij_y

            if dot_i_0 >= dot_i_1:
                main_dir_i = 0
                dot_i = dot_i_0
            else:
                main_dir_i = 1
                dot_i = dot_i_1

            # For j: compare against -v_ij
            dj_0 = cluster_dirs[j, 0]
            dj_1 = cluster_dirs[j, 1]
            dot_j_0 = np.cos(dj_0)*(-v_ij_x) + np.sin(dj_0)*(-v_ij_y)
            dot_j_1 = np.cos(dj_1)*(-v_ij_x) + np.sin(dj_1)*(-v_ij_y)

            if dot_j_0 >= dot_j_1:
                main_dir_j = 0
                dot_j = dot_j_0
            else:
                main_dir_j = 1
                dot_j = dot_j_1

            # -------------------------------------------------
            # 2. Angle Check
            # -------------------------------------------------
            # BOTH must be within the allowed tolerance
            if dot_i < cos_tol or dot_j < cos_tol:
                continue

            # -------------------------------------------------
            # 3. Transverse "Same Side" Check
            # -------------------------------------------------
            # Check the other (transverse) directions
            trans_angle_i = cluster_dirs[i, 1 - main_dir_i]
            trans_angle_j = cluster_dirs[j, 1 - main_dir_j]

            # Cross product with v_ij to check which side of the vector they point to
            cross_i = v_ij_x * np.sin(trans_angle_i) - \
                v_ij_y * np.cos(trans_angle_i)
            cross_j = v_ij_x * np.sin(trans_angle_j) - \
                v_ij_y * np.cos(trans_angle_j)

            # If they point to opposite sides, the product is negative
            if (cross_i * cross_j) < 0:
                continue

            # -------------------------------------------------
            # 4. Regional Band Check (Symmetric)
            # -------------------------------------------------
            di_angle = cluster_dirs[i, main_dir_i]
            di_x = np.cos(di_angle)
            di_y = np.sin(di_angle)

            # Does i's ray hit any part of j's cluster?
            j_in_band = False
            for idx in range(head[j], head[j+1]):
                vx = cell_x[idx] - cx_i
                vy = cell_y[idx] - cy_i
                if np.abs(di_x * vy - di_y * vx) <= (band_half_width + quantization_step / 2):
                    j_in_band = True
                    break
            if not j_in_band:
                continue

            dj_angle = cluster_dirs[j, main_dir_j]
            dj_x = np.cos(dj_angle)
            dj_y = np.sin(dj_angle)

            # Does j's ray hit any part of i's cluster?
            i_in_band = False
            for idx in range(head[i], head[i+1]):
                vx = cell_x[idx] - cx_j
                vy = cell_y[idx] - cy_j
                if np.abs(dj_x * vy - dj_y * vx) <= (band_half_width + quantization_step / 2):
                    i_in_band = True
                    break
            if not i_in_band:
                continue

            # -------------------------------------------------
            # 5. LR Interval Check & UV Coverage Check
            # -------------------------------------------------
            # Using i's main direction as the source for the interval lookup
            t_j_proj = dot_i * dist_ij
            phi_id_i = 2 * i + main_dir_i

            lr_start = lr_offsets[phi_id_i]
            lr_end = lr_offsets[phi_id_i + 1]

            in_lr = False
            for k in range(lr_start, lr_end):
                if lr_l[k] <= t_j_proj <= lr_r[k]:
                    in_lr = True
                    break
            if not in_lr:
                continue

            uv_start = uv_offsets[phi_id_i]
            uv_end = uv_offsets[phi_id_i + 1]

            covered_length = 0.0
            for k in range(uv_start, uv_end):
                c_u = max(0.0, uv_u[k])
                c_v = min(t_j_proj, uv_v[k])
                if c_v > c_u:
                    covered_length += (c_v - c_u)

            coverage_ratio = covered_length / t_j_proj

            out_i[edge_count] = i
            out_j[edge_count] = j
            out_dir_i[edge_count] = main_dir_i
            out_dir_j[edge_count] = main_dir_j
            out_coverage[edge_count] = coverage_ratio
            out_length[edge_count] = t_j_proj
            edge_count += 1

    return (
        out_i[:edge_count], out_j[:edge_count],
        out_dir_i[:edge_count], out_dir_j[:edge_count],
        out_coverage[:edge_count], out_length[:edge_count]
    )


@njit(cache=True)
def find_quadrilaterals(
    cluster_centers,
    cluster_dirs,
    edges_i,
    edges_j,
    edges_dir_i,
    edges_dir_j,
    edge_coverages,
    edge_lengths,
    min_avg_fill,
    min_angle_rad,
    max_angle_rad
):
    N = cluster_centers.shape[0]
    num_edges = edges_i.shape[0]

    # ---------------------------------------------------------
    # 1. Precompute Internal Angles (mapped to [0, pi])
    # ---------------------------------------------------------
    alphas = np.empty(N, dtype=np.float64)
    for i in range(N):
        diff = np.abs(cluster_dirs[i, 0] - cluster_dirs[i, 1])
        # Shortest angular distance
        if diff > np.pi:
            diff = 2.0 * np.pi - diff
        alphas[i] = diff

    # ---------------------------------------------------------
    # 2. Build Bi-directional Adjacency List (CSR format)
    # ---------------------------------------------------------
    degrees = np.zeros(N, dtype=np.int32)
    for e in range(num_edges):
        degrees[edges_i[e]] += 1
        degrees[edges_j[e]] += 1

    head = np.empty(N + 1, dtype=np.int32)
    head[0] = 0
    for i in range(N):
        head[i + 1] = head[i] + degrees[i]

    adj_nodes = np.empty(2 * num_edges, dtype=np.int32)
    adj_covs = np.empty(2 * num_edges, dtype=np.float64)
    adj_lens = np.empty(2 * num_edges, dtype=np.float64)

    # NEW: Store which directions were used for the connection
    adj_my_dir = np.empty(2 * num_edges, dtype=np.int32)
    adj_their_dir = np.empty(2 * num_edges, dtype=np.int32)

    # Use degrees array as temporary write offsets
    write_offsets = head[:-1].copy()
    for e in range(num_edges):
        u = edges_i[e]
        v = edges_j[e]
        cov = edge_coverages[e]
        len = edge_lengths[e]
        dir_u = edges_dir_i[e]
        dir_v = edges_dir_j[e]

        wu = write_offsets[u]
        adj_nodes[wu] = v
        adj_covs[wu] = cov
        adj_lens[wu] = len
        adj_my_dir[wu] = dir_u       # u connects using dir_u
        adj_their_dir[wu] = dir_v    # v will be entered via dir_v
        write_offsets[u] += 1

        wv = write_offsets[v]
        adj_nodes[wv] = u
        adj_covs[wv] = cov
        adj_lens[wv] = len
        adj_my_dir[wv] = dir_v       # v connects using dir_v
        adj_their_dir[wv] = dir_u    # u will be entered via dir_u
        write_offsets[v] += 1

    # ---------------------------------------------------------
    # 3. Pruned DFS Traversal
    # ---------------------------------------------------------
    max_quads = 10000
    quads = np.empty((max_quads, 4, 2), dtype=np.float64)
    quad_count = 0

    two_pi = 2.0 * np.pi

    for n1 in range(N):
        s1 = alphas[n1]

        # Rule: Angle 1
        if not (3 * min_angle_rad <= two_pi - s1 <= 3 * max_angle_rad):
            continue

        start1 = head[n1]
        end1 = head[n1 + 1]

        for idx1 in range(start1, end1):
            n2 = adj_nodes[idx1]
            if n2 <= n1:  # Symmetry breaking: start node must be lowest ID
                continue

            # c1 = adj_covs[idx1]
            dir1_out = adj_my_dir[idx1]
            dir2_in = adj_their_dir[idx1]

            # # Rule: Coverage 1
            # if c1 + 3.0 < target_coverage_sum:
            #     continue

            s2 = s1 + alphas[n2]
            # Rule: Angle 2
            if not (2 * min_angle_rad <= two_pi - s2 <= 2 * max_angle_rad):
                continue

            start2 = head[n2]
            end2 = head[n2 + 1]

            for idx2 in range(start2, end2):
                # RULE: Must use the other side of corner 2
                dir2_out = adj_my_dir[idx2]
                if dir2_in == dir2_out:
                    continue

                n3 = adj_nodes[idx2]
                if n3 <= n1 or n3 == n2:
                    continue

                # c2 = c1 + adj_covs[idx2]
                dir3_in = adj_their_dir[idx2]

                # # Rule: Coverage 2
                # if c2 + 2.0 < target_coverage_sum:
                #     continue

                s3 = s2 + alphas[n3]
                # Rule: Angle 3
                if not (min_angle_rad <= two_pi - s3 <= max_angle_rad):
                    continue

                start3 = head[n3]
                end3 = head[n3 + 1]

                for idx3 in range(start3, end3):
                    # RULE: Must use the other side of corner 3
                    dir3_out = adj_my_dir[idx3]
                    if dir3_in == dir3_out:
                        continue

                    n4 = adj_nodes[idx3]

                    # Prevent reverse loops (n1-n4-n3-n2) by ensuring n2 < n4
                    if n4 <= n1 or n4 <= n2 or n4 == n3:
                        continue

                    # c3 = c2 + adj_covs[idx3]
                    dir4_in = adj_their_dir[idx3]

                    # # Rule: Coverage 3
                    # if c3 + 1.0 < target_coverage_sum:
                    #     continue

                    # -------------------------------------------------
                    # 4. The Closure Check (Does n4 connect to n1?)
                    # -------------------------------------------------
                    start4 = head[n4]
                    end4 = head[n4 + 1]

                    closure_cov = -1.0
                    closure_len = -1.0
                    dir4_out = -1
                    dir1_in = -1

                    for idx4 in range(start4, end4):
                        if adj_nodes[idx4] == n1:
                            closure_cov = adj_covs[idx4]
                            closure_len = adj_lens[idx4]
                            dir4_out = adj_my_dir[idx4]
                            dir1_in = adj_their_dir[idx4]
                            break

                    if closure_cov < 0 or closure_len < 0:
                        continue  # Not a cycle

                    # RULE: Must use the other side of corner 4
                    if dir4_in == dir4_out:
                        continue

                    # RULE: Must enter corner 1 on its unused side
                    if dir1_in == dir1_out:
                        continue

                    # c4 = c3 + closure_cov

                    total_cov_sum = (adj_covs[idx1] * adj_lens[idx1] +
                                     adj_covs[idx2] * adj_lens[idx2] +
                                     adj_covs[idx3] * adj_lens[idx3] +
                                     closure_cov * closure_len)
                    total_len_sum = adj_lens[idx1] + \
                        adj_lens[idx2] + adj_lens[idx3] + closure_len

                    if total_cov_sum / total_len_sum < min_avg_fill:
                        continue

                    # Rule: Final Coverage
                    # if c4 < target_coverage_sum:
                    #     continue

                    # -------------------------------------------------
                    # 5. The Bowtie / Winding Check
                    # -------------------------------------------------
                    cx1, cy1 = cluster_centers[n1]
                    cx2, cy2 = cluster_centers[n2]
                    cx3, cy3 = cluster_centers[n3]
                    cx4, cy4 = cluster_centers[n4]

                    v1x, v1y = cx2 - cx1, cy2 - cy1
                    v2x, v2y = cx3 - cx2, cy3 - cy2
                    v3x, v3y = cx4 - cx3, cy4 - cy3
                    v4x, v4y = cx1 - cx4, cy1 - cy4

                    # 2D Cross Products
                    cross1 = v1x * v2y - v1y * v2x
                    cross2 = v2x * v3y - v2y * v3x
                    cross3 = v3x * v4y - v3y * v4x
                    cross4 = v4x * v1y - v4y * v1x

                    # If signs alternate, it's a crossed bowtie (or highly concave)
                    all_pos = (cross1 > 0) and (cross2 > 0) and (
                        cross3 > 0) and (cross4 > 0)
                    all_neg = (cross1 < 0) and (cross2 < 0) and (
                        cross3 < 0) and (cross4 < 0)

                    # assert all_pos or all_neg, "Unexpected colinear points in quadrilateral detection." # TODO: This actually happend once
                    if not (all_pos or all_neg):
                        continue

                    # VALID QUADRILATERAL FOUND!
                    # Handle dynamic array sizing in Numba
                    if quad_count >= max_quads:
                        new_quads = np.empty(
                            (max_quads * 2, 4, 2), dtype=np.float64)
                        new_quads[:max_quads] = quads
                        quads = new_quads
                        max_quads *= 2

                    quads[quad_count, 0, 0] = cx1
                    quads[quad_count, 0, 1] = cy1

                    quads[quad_count, 1, 0] = cx2
                    quads[quad_count, 1, 1] = cy2

                    quads[quad_count, 2, 0] = cx3
                    quads[quad_count, 2, 1] = cy3

                    quads[quad_count, 3, 0] = cx4
                    quads[quad_count, 3, 1] = cy4

                    quad_count += 1

    return quads[:quad_count]
