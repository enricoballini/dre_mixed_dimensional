import time

import jax
import numpy as np

import data
import dre_model

solve = dre_model.online_rom(*dre_model.load(data.RESULTS / "dre_seed0"), data.lq_coefficients())
u_fom, parameters = data.load_runs("training")


def milliseconds_of(u_0, mu):
    start = time.time()
    jax.block_until_ready(solve(u_0, mu))
    return 1000 * (time.time() - start)


milliseconds_of(u_fom[0, 0], parameters[0])  # compilation
milliseconds = [milliseconds_of(u_0, mu) for u_0, mu in zip(u_fom[:, 0], parameters)]
np.savetxt(data.RESULTS / "online_time_ms.txt", milliseconds)
print(f"mean time per simulation: {np.mean(milliseconds):.3f} ms")
