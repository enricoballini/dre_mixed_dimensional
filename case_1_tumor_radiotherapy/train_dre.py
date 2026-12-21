import sys
import time

import numpy as np

import data
import dre_model
import training
from networks import number_of_weights

seed = int(sys.argv[1])
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else training.EPOCHS
folder = data.RESULTS / (f"epochs_{epochs}_seed{seed}" if len(sys.argv) > 2 else f"dre_seed{seed}")

training_set, validation_set, scaling = data.training_data()
start_time = time.time()
params = dre_model.initial_params(training_set[0], seed)
for name, network in params.items():
    print(f"weights of the {name}: {number_of_weights(network)}")
params, history = training.train(
    params, training_set, validation_set, scaling, seed, epochs, volumes=data.volumes()
)
history["training_time_s"] = time.time() - start_time
dre_model.save(folder, params, scaling)
np.savez(folder / "history.npz", **history)
