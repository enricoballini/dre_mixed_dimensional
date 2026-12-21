
import numpy as np

import porepy as pp


def determine_mesh_size(pts, pts_on_boundary=None, lines=None, **kwargs):
    num_pts = pts.shape[1]
    val = kwargs.get("mesh_size_frac", 1)
    val_bound = kwargs.get("mesh_size_bound", None)
    val_min = kwargs.get("mesh_size_min", None)
    tol = kwargs.get("tol", 1e-5)
    vals = val * np.ones(num_pts)
    if val_bound is not None:
        vals[pts_on_boundary] = val_bound
    if val_min is None:
        val_min = 1e-8 * val
    pts_id = lines[:2, :]
    dist = np.linalg.norm(pts[:, pts_id[0, :]] - pts[:, pts_id[1, :]], axis=0)
    dist_pts = np.tile(np.inf, pts.shape[1])

    for i, pt_id in enumerate(pts_id.T):
        distances = np.array([dist_pts[pt_id], [dist[i]] * 2, vals[pt_id]])
        dist_pts[pt_id] = np.amin(distances, axis=0)

    num_pts = pts.shape[1]

    pts_extra = np.empty((pts.shape[0], 0))
    dist_extra = np.empty(0)
    pts_id_extra = np.empty(0, dtype=int)
    vals_extra = np.empty(0)


    x_min = np.minimum(pts[0, lines[0]], pts[0, lines[1]])
    x_max = np.maximum(pts[0, lines[0]], pts[0, lines[1]])
    y_min = np.minimum(pts[1, lines[0]], pts[1, lines[1]])
    y_max = np.maximum(pts[1, lines[0]], pts[1, lines[1]])

    for line_ind, line in enumerate(lines.T):
        start, end = pts[:, line[0]], pts[:, line[1]]

        buff = 1.1 * np.minimum(vals[line[0]], vals[line[1]])

        outside_lines = np.logical_or.reduce(
            (
                x_max < x_min[line_ind] - buff,
                x_min > x_max[line_ind] + buff,
                y_max < y_min[line_ind] - buff,
                y_min > y_max[line_ind] + buff,
            )
        )

        inside_lines = np.where(np.logical_not(outside_lines))[0].ravel()

        inside_pts = np.unique(lines[:2, inside_lines])

        dist, cp = pp.distances.points_segments(pts[:, inside_pts], start, end)

        dist = dist[:, 0]
        hit = np.where(
            np.logical_and(
                dist < vals[inside_pts], np.logical_not(np.isclose(dist, 0.0))
            )
        )[0]
        dist_pts[inside_pts[hit]] = np.minimum(dist_pts[inside_pts[hit]], dist[hit])

        dist_start = pp.distances.point_pointset(start, cp[hit, 0].T)
        dist_end = pp.distances.point_pointset(end, cp[hit, 0].T)

        to_add = np.logical_and.reduce((dist[hit] < dist_start, dist[hit] < dist_end))
        if np.any(to_add):
            dist_extra = np.r_[
                dist_extra, np.minimum(dist[hit[to_add]], vals[hit[to_add]])
            ]
            pts_extra = np.c_[pts_extra, cp[hit[to_add], 0].T]
            pts_id_extra = np.r_[
                pts_id_extra, line[3] * np.ones(to_add.sum(), dtype=int)
            ]
            vals_extra = np.r_[vals_extra, vals[hit[to_add]]]

    old_lines = lines
    old_pts = pts

    extra_ids, inv_index = np.unique(pts_id_extra, return_inverse=True)

    to_remove = np.empty(0, dtype=int)

    for idx, i in enumerate(extra_ids):
        mask = np.flatnonzero(inv_index == idx)
        if mask.size > 1:
            mesh_matrix = np.tile(dist_extra[mask], (mask.size, 1))
            dist_matrix = np.ones((mask.size, mask.size)) * np.inf

            for pt1_id_loc in np.arange(mask.size):
                for pt2_id_loc in np.arange(pt1_id_loc + 1, mask.size):
                    pt1_id = mask[pt1_id_loc]
                    pt2_id = mask[pt2_id_loc]
                    pt1 = pts_extra[:, pt1_id]
                    pt2 = pts_extra[:, pt2_id]
                    pts_id = np.array([pt1_id, pt2_id])
                    pts_id_loc = np.array([pt1_id_loc, pt2_id_loc])
                    pos_min = np.argmin(dist_extra[pts_id])
                    pos_max = np.argmax(dist_extra[pts_id])
                    dist_matrix[pts_id_loc[pos_min], pts_id_loc[pos_max]] = (
                        np.linalg.norm(pt1 - pt2)
                    )

            to_remove_loc = np.any(dist_matrix < mesh_matrix, axis=0)
            to_remove = np.r_[to_remove, mask[to_remove_loc]]

    pts_extra = np.delete(pts_extra, to_remove, axis=1)
    dist_extra = np.delete(dist_extra, to_remove)
    pts_id_extra = np.delete(pts_id_extra, to_remove)
    vals_extra = np.delete(vals_extra, to_remove)

    pts = np.c_[pts, pts_extra]
    dist_pts = np.r_[dist_pts, dist_extra]
    vals = np.r_[vals, vals_extra]
    seg_ids = np.unique(lines[3, :])
    new_lines = np.empty((4, 0), dtype=int)
    for seg_id in seg_ids:
        mask_bool = lines[3, :] == seg_id
        extra_mask_bool = pts_id_extra == seg_id
        if not np.any(extra_mask_bool):
            new_lines = np.c_[new_lines, lines[:, mask_bool]]
        else:
            pts_frac_id = np.hstack(
                (
                    lines[0:2, mask_bool].ravel(),
                    np.flatnonzero(extra_mask_bool) + num_pts,
                )
            )
            pts_frac_id = np.unique(pts_frac_id)
            pts_frac = pts[:, pts_frac_id]

            pts_frac_aug = np.vstack((pts_frac, np.zeros(pts_frac.shape[1])))
            pts_frac_id = pts_frac_id[
                pp.map_geometry.sort_points_on_line(pts_frac_aug, tol)
            ]
            pts_frac_id = np.vstack((pts_frac_id[:-1], pts_frac_id[1:]))
            other_info = np.tile(
                lines[2:, mask_bool][:, 0], (pts_frac_id.shape[1], 1)
            ).T
            new_lines = np.c_[new_lines, np.vstack((pts_frac_id, other_info))]

    x_min_new = np.minimum(pts[0, new_lines[0]], pts[0, new_lines[1]])
    x_max_new = np.maximum(pts[0, new_lines[0]], pts[0, new_lines[1]])
    y_min_new = np.minimum(pts[1, new_lines[0]], pts[1, new_lines[1]])
    y_max_new = np.maximum(pts[1, new_lines[0]], pts[1, new_lines[1]])

    relax = kwargs.get("relaxation", 0.8)

    line_list = []

    for seg_ind, seg in enumerate(new_lines.T):
        mesh_size_pt1 = dist_pts[seg[0]]
        mesh_size_pt2 = dist_pts[seg[1]]
        dist = np.linalg.norm(pts[:, seg[0]] - pts[:, seg[1]])
        if (
            mesh_size_pt1 >= relax * vals[seg[0]]
            and mesh_size_pt2 >= relax * vals[seg[1]]
        ) or (relax * dist <= 2 * mesh_size_pt1 and relax * dist <= 2 * mesh_size_pt2):
            line_list.append(seg.tolist())
        else:
            pt_id = pts.shape[1]
            new_pt = 0.5 * (pts[:, seg[0]] + pts[:, seg[1]])
            pts = np.c_[pts, new_pt]

            mesh_size = np.amin(np.r_[vals[seg[:2]], dist / 2.0])

            buff = 1.1 * mesh_size

            outside_lines = np.logical_or.reduce(
                (
                    x_max < x_min_new[seg_ind] - buff,
                    x_min > x_max_new[seg_ind] + buff,
                    y_max < y_min_new[seg_ind] - buff,
                    y_min > y_max_new[seg_ind] + buff,
                )
            )

            inside_lines = np.where(np.logical_not(outside_lines))[0].ravel()

            if inside_lines.size > 0:
                start_old = old_pts[:, old_lines[0, inside_lines]]
                end_old = old_pts[:, old_lines[1, inside_lines]]

                dist1, _ = pp.distances.points_segments(new_pt, start_old, end_old)

                dist1[np.isclose(dist1, 0.0)] = mesh_size * 10

            else:
                dist1 = np.array([mesh_size * 10])

            mesh_size = np.minimum(mesh_size, dist1.min())

            dist_pts = np.r_[dist_pts, mesh_size]
            vals = np.r_[vals, mesh_size]
            line_list.append([seg[0], pt_id, seg[2], seg[3]])
            line_list.append([pt_id, seg[1], seg[2], seg[3]])

    lines = np.array(line_list, dtype=int).T

    return dist_pts, pts, lines


