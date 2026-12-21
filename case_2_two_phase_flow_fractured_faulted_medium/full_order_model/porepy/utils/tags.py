import numpy as np


def append_tags(tags, keys, appendices):
    for i, key in enumerate(keys):
        tags[key] = np.append(tags[key], appendices[i])


def standard_face_tags():
    return ["fracture_faces", "tip_faces", "domain_boundary_faces"]


def standard_node_tags():
    return ["fracture_nodes", "tip_nodes", "domain_boundary_nodes"]


def all_tags(parent, ft):
    return np.logical_or(np.logical_or(parent[ft[0]], parent[ft[1]]), parent[ft[2]])


def all_face_tags(parent):
    return all_tags(parent, standard_face_tags())






def add_tags(parent, new_tags):
    old_tags = getattr(parent, "tags", {}).copy()
    nt = dict(old_tags)
    nt.update(new_tags)
    parent.tags = nt


