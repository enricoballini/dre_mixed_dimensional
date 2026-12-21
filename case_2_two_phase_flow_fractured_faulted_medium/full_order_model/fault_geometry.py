import copy
import tempfile
from pathlib import Path

import numpy as np

import porepy as pp
import pygem

X_MIN, X_MAX, Y_MIN, Y_MAX = -0.2, 1.2, -0.2, 1.2
Y_HORIZON = 0.5
MAIN_FAULT = 4
HORIZON = 20

FRACTURES = [
    [[0.05, 0.416 - 0.2], [0.15217391304347827, 0.20347826086956522 - 0.2]],
    [[0.22, 0.0624 - 0.2], [0.15217391304347827, 0.20347826086956522 - 0.2]],
    [[0.05, 0.275 - 0.2], [0.15217391304347827, 0.20347826086956522 - 0.2]],
    [[0.25, 0.135 - 0.2], [0.15217391304347827, 0.20347826086956522 - 0.2]],
    [[0.15, 0.63], [0.45, 0.09]],
    [[0.15, 0.9167], [0.18634062556499725, 0.8561274453082626]],
    [[0.4, 0.5], [0.18634062556499725, 0.8561274453082626]],
    [[0.65, 0.8333], [0.6620579744829095, 0.7931108772454312]],
    [[0.849723, 0.167625], [0.7, 0.235]],
    [[0.849723, 0.167625], [0.8150369245622153, 0.28323338394700304]],
    [[0.6, 0.38], [0.8150369245622153, 0.28323338394700304]],
    [[0.85, 0.2675], [0.8150369245622153, 0.28323338394700304]],
    [[0.35, 0.9714], [0.3732601169869882, 0.9581107198281008]],
    [[0.8, 0.7143], [0.6620579744829095, 0.7931108772454312]],
    [[0.75, 0.9574], [0.95, 0.8155]],
    [[0.15, 0.8363], [0.18634062556499725, 0.8561274453082626]],
    [[0.4, 0.9727], [0.3732601169869882, 0.9581107198281008]],
    [[0.18634062556499725, 0.8561274453082626], [0.3732601169869882, 0.9581107198281008]],
    [[0.8150369245622153, 0.28323338394700304], [0.6620579744829095, 0.7931108772454312]],
    [[0.6620579744829095, 0.7931108772454312], [0.3732601169869882, 0.9581107198281008]],
    [[X_MIN, Y_HORIZON], [X_MAX, Y_HORIZON]],
]


def create_grid():
    domain = pp.Domain(bounding_box={"xmin": X_MIN, "xmax": X_MAX, "ymin": Y_MIN, "ymax": Y_MAX})
    fractures = [pp.LineFracture(np.array(end_points).T) for end_points in FRACTURES]
    network = pp.create_fracture_network(fractures, domain)
    with tempfile.TemporaryDirectory() as folder:
        mdg = pp.create_mdg(
            "simplex",
            {"cell_size": 0.05, "cell_size_fracture": 0.05},
            network,
            constraints=np.array([HORIZON]),
            file_name=str(Path(folder) / "mesh.msh"),
        )
    pp.set_local_coordinate_projections(mdg)
    for i, sd in enumerate(mdg.subdomains()):
        sd.change_id(i)
    for i, intf in enumerate(mdg.interfaces()):
        intf.change_id(i)
    return domain, mdg


def apply_fault_throw(mdg, throw):
    deformed_mdg = copy.deepcopy(mdg)
    old_grid = deformed_mdg.subdomains(dim=2)[0]
    grid = copy.deepcopy(mdg).subdomains(dim=2)[0]
    grid.nodes[:2] += fault_displacement(grid, throw).T
    deformed_mdg.replace_subdomains_and_interfaces({old_grid: grid})
    deformed_mdg.compute_geometry()
    return deformed_mdg


def unique_rows(points):
    _, first = np.unique(points, axis=0, return_index=True)
    return points[np.sort(first)]


def fault_displacement(grid, throw):
    nodes = grid.nodes[:2].T.copy()
    face_nodes = grid.face_nodes.indices.reshape(-1, 2)
    tips = np.where(grid.tags["node_is_fracture_tip"])[0]

    negative = np.setdiff1d(face_nodes[grid.frac_pairs[1]].flatten(), tips)
    positive = np.setdiff1d(face_nodes[grid.frac_pairs[0]].flatten(), negative)

    def fracture_nodes(i):
        return np.unique(face_nodes[np.where(grid.tags[f"fracture_{i}_faces"])[0]])

    fault_nodes = fracture_nodes(MAIN_FAULT)
    fault_negative = np.setdiff1d(np.intersect1d(fault_nodes, negative), tips)
    fault_positive = np.setdiff1d(np.intersect1d(fault_nodes, positive), tips)

    boundary = nodes[grid.get_boundary_nodes()]
    eps = 1e-8
    left = boundary[:, 0] < X_MIN + eps
    sliding = boundary[left & (np.abs(boundary[:, 1] - 0.5) < (Y_MAX - Y_MIN) / 2 - eps)]
    fixed_boundary = np.concatenate([
        boundary[boundary[:, 0] > X_MIN + eps],
        boundary[left & (boundary[:, 1] > Y_MAX - eps)],
        boundary[left & (boundary[:, 1] < Y_MIN + eps)],
    ])

    (x_top, y_top), (x_bottom, y_bottom) = FRACTURES[MAIN_FAULT]
    x_fault = x_bottom + (x_top - x_bottom) / (y_top - y_bottom) * (Y_HORIZON - y_bottom)
    horizon = nodes[grid.face_nodes * grid.tags[f"auxiliary_line_{HORIZON}_faces"]]
    horizon_left = horizon[(horizon[:, 0] < x_fault - eps) & (horizon[:, 0] > X_MIN + eps)]
    horizon_left = np.vstack((horizon_left, [x_fault, Y_HORIZON]))
    horizon_right = horizon[(horizon[:, 0] > x_fault + eps) & (horizon[:, 0] < X_MAX - eps)]

    other_fractures = [nodes[np.intersect1d(fracture_nodes(i), positive)]
                       for i in range(19) if i != MAIN_FAULT]
    fault_tips = nodes[np.intersect1d(tips, fault_nodes)]

    face = np.where(grid.tags[f"fracture_{MAIN_FAULT}_faces"])[0][0]
    normal = grid.face_normals[:, face]
    normal = normal / np.sqrt(np.dot(normal, normal))
    tangent = np.array([1, -normal[0] / normal[1], 0])
    tangent = tangent / np.sqrt(np.dot(tangent, tangent))
    normal, tangent = -normal[:2], tangent[:2]

    def imposed_points(left_horizon):
        return unique_rows(np.concatenate(
            [fixed_boundary, left_horizon, horizon_right, *other_fractures, fault_tips]
        ))

    moved_left = horizon_left.copy()
    slope = throw * tangent[0] / tangent[1] / (x_fault - X_MIN)
    moved_left[:, 0] += slope * (moved_left[:, 0] - X_MIN)
    moved_left[:, 1] += throw

    groups = [imposed_points(horizon_left), nodes[fault_negative], sliding, nodes[fault_positive]]
    ids = np.split(np.arange(sum(map(len, groups))), np.cumsum([len(g) for g in groups[:-1]]))
    control_points = np.concatenate(groups)
    moved_points = np.concatenate([imposed_points(moved_left), *groups[1:]])

    return pygem.deform_across_fault(
        nodes,
        np.setdiff1d(fault_nodes, tips),
        control_points,
        moved_points - control_points,
        fault_positive_nodes=fault_positive,
        fault_displacement_ids=ids[1],
        sliding_ids=ids[2],
        fault_sliding_ids=ids[3],
        fault_positive_nodes_ids=ids[3],
        sliding_tangent=[0, 1],
        sliding_normal=[1, 0],
        fault_tangent=tangent,
        fault_normal=normal,
        fault_point=[(x_top + x_bottom) / 2, (y_top + y_bottom) / 2],
        radius=0.2,
    )
