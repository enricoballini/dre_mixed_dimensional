import numpy as np
from scipy.spatial.distance import cdist


def deform_across_fault(nodes, nodes_on_fault, control_points, control_displacement,
                        fault_positive_nodes, fault_displacement_ids, sliding_ids,
                        fault_sliding_ids, fault_positive_nodes_ids, sliding_tangent,
                        sliding_normal, fault_tangent, fault_normal, fault_point, radius):
    num_control = len(control_points)
    num_imposed = sliding_ids[0]

    on_fault = np.zeros(num_control, dtype=bool)
    on_fault[fault_displacement_ids] = True
    on_fault[fault_sliding_ids] = True

    def side(points, positive_ids):
        is_positive = (points - fault_point) @ fault_normal > 1e-10
        is_positive[positive_ids] = True
        return is_positive

    control_side = side(control_points, fault_positive_nodes_ids)

    def kernel(points, points_side, points_on_fault):
        same_side = points_side[:, None] == control_side[None, :]
        visible = np.where(points_on_fault[:, None], ~on_fault | same_side, ~on_fault & same_side)
        return cdist(points, control_points) / radius * visible

    def rows(ids):
        return kernel(control_points[ids], control_side[ids], on_fault[ids])

    imposed = rows(np.arange(num_imposed))
    zeros = np.zeros_like(imposed)
    no_penetration = [
        [rows(ids) * normal[0], rows(ids) * normal[1]]
        for ids, normal in ((sliding_ids, sliding_normal), (fault_sliding_ids, fault_normal))
    ]
    identity = np.eye(num_control)
    free_tangential = [
        [identity[ids] * tangent[0], identity[ids] * tangent[1]]
        for ids, tangent in ((sliding_ids, sliding_tangent), (fault_sliding_ids, fault_tangent))
    ]
    matrix = np.block([[imposed, zeros], [zeros, imposed], *no_penetration, *free_tangential])

    rhs = np.zeros(2 * num_control)
    rhs[: 2 * num_imposed] = control_displacement[:num_imposed].ravel(order="F")
    weights = np.linalg.solve(matrix, rhs).reshape(num_control, 2, order="F")

    nodes_side = side(nodes, fault_positive_nodes)
    nodes_fault_mask = np.zeros(len(nodes), dtype=bool)
    nodes_fault_mask[nodes_on_fault] = True
    return kernel(nodes, nodes_side, nodes_fault_mask) @ weights
