from pathlib import Path

import numpy as np

import fault_geometry

IDX_MU_FIELDS = (138, 139)
FOLDER = Path(__file__).resolve().parent
OUTPUT = FOLDER.parent / "data" / "geometry"


def cells_vertices(sd):
    cell_nodes = sd.cell_nodes().tocsc()
    return [sd.nodes[:2, cell_nodes.indices[cell_nodes.indptr[c]:cell_nodes.indptr[c + 1]]].T
            for c in range(sd.num_cells)]


OUTPUT.mkdir(parents=True, exist_ok=True)
for idx_mu in IDX_MU_FIELDS:
    mu = np.loadtxt(FOLDER / "mu_params.txt")[idx_mu]
    mdg = fault_geometry.apply_fault_throw(fault_geometry.create_grid()[1], mu[1])

    segments, segment_cells, offset = [], [], 0
    for sd in mdg.subdomains():
        if sd.dim == 2:
            triangles, offset_2d = np.array(cells_vertices(sd)), offset
        elif sd.dim == 1:
            segments += cells_vertices(sd)
            segment_cells += list(offset + np.arange(sd.num_cells))
        offset += sd.num_cells

    np.savez(OUTPUT / f"geometry_{idx_mu}.npz", mu=mu, triangles=triangles, offset_2d=offset_2d,
             segments=np.array(segments), segment_cells=np.array(segment_cells),
             num_cells_total=offset)
    print(f"geometry_{idx_mu}.npz written")
