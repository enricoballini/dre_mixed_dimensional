import os

os.environ["OMP_NUM_THREADS"] = "1"

import multiprocessing
from pathlib import Path

import numpy as np

import two_phase_model

NUM_PROCESSES = 4
FOLDER = Path(__file__).resolve().parent
DATA = FOLDER.parent / "data"
STRIDE = 20
TIMESTEP_NN = STRIDE * two_phase_model.TIMESTEP
TRAINING_IDS, VALIDATION_IDS, TEST_IDS = np.arange(100), np.arange(100, 120), np.arange(120, 140)
NUM_SNAPSHOTS_TRAINING, NUM_SNAPSHOTS_TEST = 68, 100


def write_global_files(mu_params):
    DATA.mkdir(exist_ok=True)
    files = {
        "TIMESTEP": [two_phase_model.TIMESTEP],
        "TIMESTEP_NN": [TIMESTEP_NN],
        "TRAINING_TIMES": np.arange(0, 1.36 + TIMESTEP_NN, TIMESTEP_NN)[:NUM_SNAPSHOTS_TRAINING - 1],
        "TEST_TIMES": np.arange(0, 2 + TIMESTEP_NN, TIMESTEP_NN)[:NUM_SNAPSHOTS_TEST - 1],
        "num_params": [mu_params.shape[1]],
        "parameters_range": [[np.log(5e-3), -0.05], [np.log(2e3), 0.05]],
        "training_dataset_id": TRAINING_IDS,
        "validation_dataset_id": VALIDATION_IDS,
        "test_dataset_id": TEST_IDS,
    }
    files |= {f"mu_param_{i}": mu for i, mu in enumerate(mu_params)}
    for name, values in files.items():
        np.savetxt(DATA / name, values)


def simulate(idx_mu):
    folder = DATA / str(idx_mu)
    if (folder / "end_file").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)

    model = two_phase_model.TwoPhaseModel(np.loadtxt(DATA / f"mu_param_{idx_mu}"))
    num_snapshots = NUM_SNAPSHOTS_TEST if idx_mu in TEST_IDS else NUM_SNAPSHOTS_TRAINING
    times = []
    for time, state in model.run(num_snapshots, STRIDE):
        np.save(folder / f"solution_{time:.10f}.npy", state)
        times.append(time)
    np.savetxt(folder / "PRUNED_TRAINING_TIMES", times)

    dofs = np.empty(2, dtype=object)
    for i, variable in enumerate(model.variable_names[:2]):
        dofs[i] = model.equation_system.dofs_of([variable])
    np.save(folder / "dofs_primary_vars", dofs)
    np.save(folder / "dofs_tot", len(dofs[0]) + len(dofs[1]))
    np.save(folder / "dofs_constraint", dofs[1])
    np.save(folder / "vars_domain", np.array([0, 0]))
    for name, grids in (("subdomains", model.mdg.subdomains()), ("interfaces", model.mdg.interfaces())):
        np.save(folder / f"volumes_{name}", np.concatenate([grid.cell_volumes for grid in grids]))
    (folder / "end_file").touch()
    print(f"simulation {idx_mu} done", flush=True)


if __name__ == "__main__":
    write_global_files(np.loadtxt(FOLDER / "mu_params.txt"))
    with multiprocessing.Pool(NUM_PROCESSES, maxtasksperchild=1) as pool:
        pool.map(simulate, range(140), chunksize=1)
