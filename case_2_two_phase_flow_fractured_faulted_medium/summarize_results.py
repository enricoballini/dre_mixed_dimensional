import json

import numpy as np

import data
import evaluation

SEEDS = (0, 1, 2, 3, 4)
RESULTS = data.DATA.parent / "results"


def load_errors(folder):
    return dict(np.load(RESULTS / folder if folder.endswith(".npz") else RESULTS / folder / "errors.npz"))


def mean_over_seeds(values):
    return {key: float(np.mean([v[key] for v in values])) for key in values[0]}


def table_numbers(files):
    out = {}
    for variable in ("S", "p"):
        errors = [load_errors(file) for file in files]
        stats = mean_over_seeds([evaluation.statistics(e[variable], e["times"]) for e in errors])
        out.update({f"{variable}_{key}": value for key, value in stats.items()})
    if "reconstruction_S" in errors[0]:
        values = []
        for e in errors:
            err, centers = evaluation.time_windows(e["reconstruction_S"], e["times"])
            train = (centers >= 0) & (centers <= evaluation.T_TRAIN_END)
            values.append(100 * err.mean(axis=0)[train].mean())
        out["representation_S"] = float(np.mean(values))
    return out


def show(title, numbers):
    print(f"\n{title}")
    for key, value in numbers.items():
        print(f"    {key:24s} {value}" if isinstance(value, int) else f"    {key:24s} {value:.4g}")


with open(RESULTS / "pod_seed0" / "summary.json") as file:
    pod_selected = json.load(file)["selected"]

print("---- Table case_2_baselines (errors in percent; huge values: the ROM diverges) ----")
show("DRE", table_numbers([f"dre_seed{s}" for s in SEEDS]))
show("SINDy", table_numbers([f"sindy_seed{s}" for s in SEEDS]))
show("POD-NODE, n = 3", table_numbers([f"pod_seed{s}/errors_same_size_as_dre.npz" for s in SEEDS]))
show(f"POD-NODE, n = {pod_selected['n']}", table_numbers([f"pod_seed{s}/errors.npz" for s in SEEDS]))

print("\n---- SINDy: test runs diverged by t = 1.6 ----")
close_seeds = []
for seed in SEEDS:
    errors = load_errors(f"sindy_seed{seed}")
    kept = errors["times"] <= evaluation.T_TEST_END + 1e-9
    diverged = (~np.isfinite(errors["S"]) | (errors["p"] > 1))[:, kept]
    first = errors["times"][kept][diverged.any(axis=0)][0] if diverged.any() else None
    print(f"seed {seed}: {diverged.any(axis=1).sum()} runs, first at t = {first}")
    if first is not None and first > evaluation.T_TRAIN_END:
        close_seeds.append(seed)
for name in ("sindy", "dre"):
    value = table_numbers([f"{name}_seed{s}" for s in close_seeds])["S_train_mean"]
    print(f"{name}: mean on S in the training time range, seeds {close_seeds}: {value:.3g} %")

print("\n---- Table baselines ----")
for seed in SEEDS:
    with open(RESULTS / f"sindy_seed{seed}" / "summary.json") as file:
        print(f"SINDy seed {seed}: {json.load(file)}")
    with open(RESULTS / f"pod_seed{seed}" / "summary.json") as file:
        selected = json.load(file)["selected"]
    print(f"POD-NODE seed {seed}: {selected}")

print("\n---- Table case_2_trainings ----")
strategies = {
    "fully data-driven": "dre_seed{}",
    "then free latent": "dre_seed{}/free_latent_after_dre",
    "free latent only": "free_latent_only_seed{}",
}
validation = {}
for name, pattern in strategies.items():
    folders = [pattern.format(s) for s in SEEDS]
    numbers = table_numbers(folders)
    numbers.pop("representation_S")
    histories = [[np.load(RESULTS / f / "history.npz")] for f in folders]
    if name == "then free latent":
        for seed, history in zip(SEEDS, histories):
            history.append(np.load(RESULTS / f"dre_seed{seed}" / "history.npz"))
    epochs = [sum(len(h["training"]) for h in history) for history in histories]
    updates = [sum(int(h["number_of_updates"]) for h in history) for history in histories]
    minutes = [sum(float(h["training_time_minutes"]) for h in history) for history in histories]
    numbers.update(epochs=epochs[0], updates=updates[0], time_min_seed_0=minutes[0], time_min_mean=np.mean(minutes))
    validation[name] = np.array([load_errors(f)["validation_S"] for f in folders])
    numbers["validation_S"] = 100 * float(validation[name].mean())
    show(name, numbers)
ratio = validation["then free latent"] / validation["fully data-driven"]
print(f"\nvalidation error on S lowered by the free latent training after the DRE: {100 * (1 - ratio).mean():.2f} %")
