import pandas as pd
from scipy.stats import bootstrap
import numpy as np

# removes column with index [feat] from dataset
def removal(data, feat):
    dataCopy = data.copy()
    for i in range(feat):
        dataCopy.drop(dataCopy.columns[feat[i]], axis=1)
    return dataCopy

# baseline is often noise or mean
# m is some mask between 0 to 1 (must figure out how to calculate)
def reduction(data, baseline, m, feat=None): #softmasking
    dataCopy = data.copy()

    if feat is None:
        return m * dataCopy + (1 - m) * baseline
    else:
        col = dataCopy.columns[feat]
        dataCopy[col] = m * dataCopy[col] + (1 - m) * baseline
        return dataCopy

# Can I steal what LIME does?
# def recreation(data, model): #bootstrapping
#     resid = bootstrap(data, np.mean, confidence_level=0.95, method="BCa", random_state=888)

def replacement(data, feat, replace):
    dataCopy = data.copy()
    col = dataCopy.columns[feat]
    dataCopy[col] = replace
    return dataCopy

# assuming greater than for now
def thresholdReplacement(data, threshold, replace):
    dataCopy = data.copy()
    dataCopy.mask(dataCopy > threshold, replace)
    return dataCopy