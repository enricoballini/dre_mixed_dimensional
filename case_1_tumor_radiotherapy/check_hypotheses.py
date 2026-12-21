import numpy as np

import data
import dre_model

(states_training, _), (states_validation, _) = data.load_runs("training"), data.load_runs("validation")
states = np.concatenate((states_training, states_validation)).astype(np.float32)
ids = np.concatenate((data.dataset_ids("training"), data.dataset_ids("validation")))
n_runs, n_times, n_dofs = states.shape
n_nodes = n_dofs // 2

rows = data.manifest()
graph = np.array([int(r["baseline_network_id"]) * 10 + int(r["pruning_percent"]) // 30 for r in rows])[ids]
x = states.copy()
x[..., :n_nodes] /= x[..., :n_nodes].std()
x[..., n_nodes:] /= x[..., n_nodes:].std()
flat = x.reshape(-1, n_dofs)
run = np.repeat(np.arange(n_runs), n_times)
median_step = np.median(np.sqrt(((x[:, 1:] - x[:, :-1]) ** 2).mean(-1)))
squares = (flat.astype(np.float64) ** 2).sum(1)
nearest = np.full(flat.shape[0], np.inf)
for s in range(0, flat.shape[0], 512):
    block = flat[s : s + 512].astype(np.float64)
    d2 = (squares[s : s + 512, None] + squares[None, :] - 2 * block @ flat.T.astype(np.float64)) / n_dofs
    d2[graph[run[s : s + 512], None] == graph[run][None, :]] = np.inf
    nearest[s : s + 512] = np.sqrt(np.maximum(d2.min(1), 0))
ratio = nearest / median_step
print("distance to the nearest snapshot of another graph / median step:")
print(f"    min {ratio.min():.3f}, median {np.median(ratio):.3f}")

params, scaling = dre_model.load(data.RESULTS / "dre_seed0")
A, b = (np.asarray(v, dtype=np.float64) for v in scaling[:2])
snapshots = (states.astype(np.float64) * A + b).reshape(-1, n_dofs)
pairs = np.triu_indices(snapshots.shape[0], 1)
print("latent distance / distance of the snapshots:")
for name, encoder, dofs in (("log10_SF", "encoder_sf", slice(0, n_nodes)), ("pO2", "encoder_oxygen", slice(n_nodes, None))):
    values = snapshots[:, dofs]
    latent = values @ np.asarray(params[encoder]["w"], dtype=np.float64)
    distances, latent_distances = (
        np.sqrt(np.maximum((v**2).sum(1)[:, None] + (v**2).sum(1)[None] - 2 * v @ v.T, 0))[pairs]
        for v in (values, latent)
    )
    distinct = distances > 1e-6 * np.median(distances)
    print(f"    {name}: min {(latent_distances[distinct] / distances[distinct]).min():.3f}")
