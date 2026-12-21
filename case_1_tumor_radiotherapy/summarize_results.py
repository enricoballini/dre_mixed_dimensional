import json

import numpy as np

import data
import dre_model
from evaluation import SEEDS, spread, statistics
from networks import number_of_weights

FRACTIONS = (1, 5, 10, 15)
EPOCHS_OF_THE_SWEEP = (101, 201, 301, 501)
FOM_LQ_COEFFICIENTS = {"alpha_0": 0.0764, "alpha_inf": 0.306, "sqrt_beta_0": 0.0121, "sqrt_beta_inf": 0.324}


def load_errors(name):
    return dict(np.load(data.RESULTS / name / "errors.npz"))


def load_json(name):
    with open(data.RESULTS / name / "summary.json") as file:
        return json.load(file)


def seeds_of(method):
    return [load_errors(f"{method}_seed{seed}") for seed in SEEDS]


def mean_per_fraction(errors, key):
    return np.array([statistics(e[key])[0] for e in errors])


def p95_per_fraction(errors, key):
    return np.array([statistics(e[key])[1] for e in errors])


def show_spread(values):
    s = spread(values)
    return f"{s['mean']:.3f} [{s['min']:.3f}, {s['max']:.3f}]"


dre, single, sindy, pod = (seeds_of(m) for m in ("dre", "single_latent_state", "sindy", "pod"))
dre_log10 = mean_per_fraction(dre, "test_log10")

print("---- Table lq_calibration ----")
lq = data.lq_coefficients()
for name, value in FOM_LQ_COEFFICIENTS.items():
    print(f"    {name:14s} FOM {value:.3g}   fitted {lq[name]:.3g}")


def decrement(c, weight):
    alpha = c["alpha_inf"] * weight + c["alpha_0"] * (1 - weight)
    sqrt_beta = c["sqrt_beta_inf"] * weight + c["sqrt_beta_0"] * (1 - weight)
    return -(alpha * lq["dose"] + sqrt_beta**2 * lq["dose"] ** 2) / np.log(10)


weight = np.linspace(0, 1, 100001)  # pO2 / (pO2 + p_half)
fitted, fom = decrement(lq, weight), decrement(FOM_LQ_COEFFICIENTS, weight)
differences = np.abs(np.polyfit(1 - weight, fitted, 2) / np.polyfit(1 - weight, fom, 2) - 1)  # in w of the paper
print(f"    rms residual {lq['rms_residual']:.2g} decades")
print(f"    decrement per fraction: {-fitted[0]:.2f} (well oxygenated at {-fitted[-1]:.2f}) decades")
print(f"    three coefficients: largest difference from the FOM {100 * differences.max():.2g}%")
print(f"    largest difference of R from the FOM {np.abs(fitted - fom).max():.2g} decades")

print("\n---- Dataset ----")
volumes = data.volumes()
n_nodes = volumes.size
sizes = {name: len(data.dataset_ids(name)) for name in data.BASELINE_GRAPHS}
print(f"    nodes {n_nodes}, simulations {sizes}, with reflections {sizes['training'] * (1 + len(data.REFLECTIONS))}")
decades = np.concatenate([-data.load_runs(name)[0][:, -1, :n_nodes].mean(axis=1) for name in data.BASELINE_GRAPHS])
print(f"    decrease of SF, mean over the tissue of a run: {decades.min():.1f} to {decades.max():.1f} orders of magnitude")

print("\n---- Table bio_ablation: error on log10(SF), fractions 1, 5, 10, 15 and 1-15 ----")
for label, errors in (("single latent state", single), ("DRE", dre)):
    m = mean_per_fraction(errors, "test_log10")
    per_fraction = "  ".join(f"{m[:, k].mean():.2f}" for k in FRACTIONS)
    print(f"    {label:20s} {per_fraction}  {show_spread(m[:, 1:].mean(axis=1))}")
ratio = dre_log10[:, 1:].mean(axis=1) / mean_per_fraction(single, "test_log10")[:, 1:].mean(axis=1)
print(f"    reduction by the separate encoders {100 * (1 - ratio.mean()):.0f}%, smaller in {(ratio < 1).sum()} trainings")

print("\n---- Figure bio_err ----")
curves = {key: (mean_per_fraction(dre, f"test_{key}").mean(axis=0), p95_per_fraction(dre, f"test_{key}").mean(axis=0))
          for key in ("log10", "relative", "absolute")}
mean, p95 = curves["log10"]
print(f"    log10(SF): {mean[1]:.2f} after fraction 1, {mean[-1]:.2f} after 15, P95 at most {p95.max():.2f} decades")
mean, p95 = curves["relative"]
print(f"    relative: {100 * mean[1]:.0f}% after fraction 1, up to {100 * mean[1:].max():.0f}%, P95 at most {100 * p95.max():.0f}%")
mean, p95 = curves["absolute"]
print(f"    absolute P95: {100 * p95[1]:.0f}% of the cells after fraction 1, {p95[-1]:.2g} after 15")

print("\n---- Hypoxic simulations, first training ----")
states_test = data.load_runs("test")[0]
hypoxic_volume = np.array([volumes[u[0, n_nodes:] < lq["p_half"]].sum() / volumes.sum() for u in states_test])
above = np.zeros(len(states_test), dtype=bool)
for key in ("log10", "relative", "absolute"):
    error = dre[0][f"test_{key}"][:, 1:]
    above |= (error > np.percentile(error, 95, axis=0)).any(axis=1)
largest = dre[0]["test_log10"][hypoxic_volume >= 0.3, 1:].max()
print(f"    runs above the P95: hypoxic volume at least {100 * hypoxic_volume[above].min():.0f}%")
print(f"    runs with hypoxic volume >= 30%: error at most {largest:.2f} decades, a factor {10**largest:.1f} on SF")

print("\n---- Variation among the trainings ----")
relative = mean_per_fraction(dre, "test_relative")[:, 1:].mean(axis=1)
print(f"    test log10(SF) {show_spread(dre_log10[:, 1:].mean(axis=1))}")
print(f"    test relative [%] {show_spread(100 * relative)}")
validation = mean_per_fraction(dre, "validation_relative")[:, 1:].mean(axis=1)
print("    validation relative [%], per training:", ", ".join(f"{100 * v:.3g}" for v in validation))
print(f"    validation relative, P95 at most {100 * p95_per_fraction(dre, 'validation_relative').max():.0f}%")

print("\n---- Table bio_baselines: log10(SF) at 10, 15, 1-15, P95; oxygen [mmHg] at 10, 15 ----")
for label, errors in (("DRE", dre), ("SINDy", sindy), ("POD-NODE", pod)):
    m, o = mean_per_fraction(errors, "test_log10"), mean_per_fraction(errors, "test_oxygen")
    p95_max = p95_per_fraction(errors, "test_log10").max(axis=1)
    print(f"    {label:9s} {m[:, 10].mean():.2f}  {m[:, 15].mean():.2f}  {show_spread(m[:, 1:].mean(axis=1))}"
          f"  {p95_max.mean():.2f}  {o[:, 10].mean():.2g}  {o[:, 15].mean():.2g}")
for label, errors in (("SINDy", sindy), ("POD-NODE", pod)):
    ratio = mean_per_fraction(errors, "test_log10")[:, 1:].mean(axis=1) / dre_log10[:, 1:].mean(axis=1)
    print(f"    {label}: {100 * (ratio.mean() - 1):.0f}% less accurate than the DRE, less accurate in {(ratio > 1).sum()} trainings")
for label, errors in (("DRE", dre), ("SINDy", sindy)):
    o = mean_per_fraction(errors, "test_oxygen").mean(axis=0)
    print(f"    oxygen per fraction, {label}:", " ".join(f"{v:.2g}" for v in o))

print("\n---- Settings of the baselines ----")
for seed in SEEDS:
    print(f"    SINDy, training {seed}: {load_json(f'sindy_seed{seed}')}")
    print(f"    POD-NODE, training {seed}: {load_json(f'pod_seed{seed}')['training_time_s'] / 60:.1f} min")

print("\n---- Computational cost ----")
histories = [dict(np.load(data.RESULTS / f"dre_seed{seed}" / "history.npz")) for seed in SEEDS]
print(f"    training {np.mean([h['training_time_s'] for h in histories]) / 60:.1f} min")
print(f"    online {np.loadtxt(data.RESULTS / 'online_time_ms.txt').mean():.2f} ms per simulation")

print("\n---- Table bio_nn: weights ----")
params = dre_model.load(data.RESULTS / "dre_seed0")[0]
for name, network in params.items():
    print(f"    {name:16s} {number_of_weights(network)}")
trained = [network for name, network in params.items() if not name.startswith("encoder")]
print(f"    total trainable  {sum(number_of_weights(network) for network in trained)}")

print("\n---- Figure bio_loss ----")
print("    epoch of the smallest validation N_2:", [int(10 * h["validation"][:, 1].argmin() + 1) for h in histories])
for epochs in EPOCHS_OF_THE_SWEEP + (1001,):
    errors = dre if epochs == 1001 else [load_errors(f"epochs_{epochs}_seed{seed}") for seed in SEEDS]
    relative = mean_per_fraction(errors, "validation_relative")[:, 1:].mean(axis=1)
    others = relative[relative <= 0.9]
    print(f"    {epochs:4d} epochs: validation relative error above 90% in {(relative > 0.9).sum()} trainings, "
          f"largest {100 * relative.max():.2g}%, largest of the others {100 * others.max() if others.size else np.nan:.0f}%")
