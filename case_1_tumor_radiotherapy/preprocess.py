import json

import numpy as np
from scipy.optimize import least_squares

import data

KAPPA_T = 3.89e-5  # mlO2/cm^3/mmHg
P_HALF = 2.5  # mmHg
NUMBER_OF_SAMPLES_LQ_FIT = 500000


def nodal_volumes(points, tetrahedra):
    vertices = points[tetrahedra]
    edges = [vertices[:, i] - vertices[:, 0] for i in (1, 2, 3)]
    volumes_tetrahedra = np.abs(np.einsum("ij,ij->i", edges[0], np.cross(edges[1], edges[2]))) / 6
    volumes = np.zeros(points.shape[0])
    np.add.at(volumes, tetrahedra.ravel(), np.repeat(volumes_tetrahedra / 4, 4))
    return volumes


def fit_lq(log10_sf, oxygen, dose, rng):
    decrement = (log10_sf[:, 1:] - log10_sf[:, :-1]).ravel()
    pressure = oxygen[:, :-1].ravel()
    sample = rng.choice(decrement.size, min(NUMBER_OF_SAMPLES_LQ_FIT, decrement.size), replace=False)

    def model(theta, p):
        alpha_0, alpha_inf, sqrt_beta_0, sqrt_beta_inf = theta
        weight = p / (p + P_HALF)
        alpha = alpha_inf * weight + alpha_0 * (1 - weight)
        sqrt_beta = sqrt_beta_inf * weight + sqrt_beta_0 * (1 - weight)
        return -(alpha * dose + sqrt_beta**2 * dose**2) / np.log(10.0)

    fit = least_squares(
        lambda theta: model(theta, pressure[sample]) - decrement[sample],
        x0=[0.1, 0.3, 0.05, 0.1],
        bounds=(0.0, np.inf),
    )
    residual = model(fit.x, pressure) - decrement
    names = ("alpha_0", "alpha_inf", "sqrt_beta_0", "sqrt_beta_inf")
    coefficients = {name: float(value) for name, value in zip(names, fit.x)}
    coefficients.update(p_half=P_HALF, dose=float(dose), rms_residual=float(np.sqrt(np.mean(residual**2))))
    return coefficients


inputs = data.SNAPSHOTS / "inputs"
sf, concentration = (
    np.stack(
        [np.load(data.SNAPSHOTS / "outputs" / f"{name}_{k:03d}.npy") for k in range(data.NUMBER_OF_FRACTIONS + 1)],
        axis=1,
    ).astype(np.float64)
    for name in ("SF", "Ct")
)
oxygen = concentration / KAPPA_T
log10_sf = np.log10(sf)

np.save(data.DATA / "states.npy", np.concatenate((log10_sf, oxygen), axis=-1))
np.save(data.DATA / "parameters.npy", np.load(inputs / "physical_parameters.npy"))
points = np.load(inputs / "vtk_points.npy").astype(np.float64)
np.save(data.DATA / "volumes.npy", nodal_volumes(points, np.load(inputs / "vtk_tetrahedra.npy")))

training = data.dataset_ids("training")
dose = np.load(inputs / "snapshot_dose_Gy.npy")[1]  # same for all fractions
lq = fit_lq(log10_sf[training], oxygen[training], dose, np.random.default_rng(0))
with open(data.DATA / "lq_coefficients.json", "w") as file:
    json.dump(lq, file, indent=2)
print("LQ coefficients fitted on the training runs:", lq)
