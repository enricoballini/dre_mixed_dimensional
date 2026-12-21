import numpy as np

import data

SEEDS = (0, 1, 2, 3, 4)


def errors(u_rom, u_fom, volumes):
    n = volumes.shape[0]
    weights = volumes / volumes.sum()
    with np.errstate(over="ignore", invalid="ignore"):
        sf_rom, sf_fom = 10.0 ** u_rom[..., :n], 10.0 ** u_fom[..., :n]
        out = {
            "log10": np.sqrt((u_rom[..., :n] - u_fom[..., :n]) ** 2 @ weights),
            "relative": np.sqrt(((sf_rom - sf_fom) ** 2 @ volumes) / (sf_fom**2 @ volumes)),
            "absolute": np.sqrt((sf_rom - sf_fom) ** 2 @ weights),
            "oxygen": np.sqrt((u_rom[..., n:] - u_fom[..., n:]) ** 2 @ weights),
        }
    return {key: np.where(np.isfinite(value), value, np.inf) for key, value in out.items()}


def rom_errors(solve_batch, scaling):
    A, b, A_mu, b_mu = (np.asarray(x) for x in scaling)
    out = {}
    for name in ("validation", "test"):
        u_fom, mu = data.load_runs(name)
        u_rom = solve_batch(u_fom[:, 0] * A + b, mu * A_mu + b_mu)
        u_rom = (np.asarray(u_rom, dtype=np.float64) - b) / A
        out.update({f"{name}_{key}": value for key, value in errors(u_rom, u_fom, data.volumes()).items()})
    return out


def statistics(error):
    return error.mean(axis=0), np.percentile(error, 95, axis=0)


def spread(values):
    values = [float(v) for v in values]
    return {"values": values, "mean": float(np.mean(values)), "min": min(values), "max": max(values)}
