import pandas as pd
from pathlib import Path
import os

from sklearn.neural_network import MLPClassifier

# Getting Data
os.chdir(Path("../Data")) 

train = pd.read_csv('red_training.csv')
val = pd.read_csv('red_validation.csv')
test = pd.read_csv('red_test.csv')

# setting up model
model = MLPClassifier(random_state=888)

# Setting up Grid Search
param_distributions = [
    {"solver": ["lbfgs"],
    "activation": ["relu", "logistic", "tanh"],  # removed duplicate relu
    "hidden_layer_sizes": [(1,), (3,), (5,), (10,), (15,), (20,)],
    "alpha": [0.0001, 0.001, 0.01, 0.05, 0.1],
    "max_iter": [200, 500, 1000],
    },

    {"solver": ["sgd"],
    "activation": ["relu", "logistic", "tanh"],
    "hidden_layer_sizes": [(1,), (3,), (5,), (10,), (15,), (20,)],
    "alpha": [0.0001, 0.001, 0.01, 0.05, 0.1],
    "batch_size": [50, 100, 400],
    "learning_rate": ["constant", "invscaling", "adaptive"],
    "learning_rate_init": [0.001, 0.005, 0.01, 0.1],
    "momentum": [0.5, 0.9],
    "max_iter": [200, 500, 1000]
    },

    { "solver": ["adam"],
    "activation": ["relu", "logistic", "tanh"],
    "hidden_layer_sizes": [(1,), (3,), (5,), (10,), (15,), (20,)],
    "alpha": [0.0001, 0.001, 0.01, 0.05, 0.1],
    "batch_size": [50, 100, 400],
    "learning_rate_init": [0.001, 0.005, 0.01, 0.1],
    "max_iter": [200, 500, 1000]
    },
]

