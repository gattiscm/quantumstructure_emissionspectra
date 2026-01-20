# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Sub-driver specific to density processing. Acts as the main
#          driver for ddensity preproessing requirements.
# ######################################################################

import pandas as pd
import numpy as np
import config
from sklearn.neighbors import NearestNeighbors
from pathlib import Path

Path("data/density_features").mkdir(parents=True, exist_ok=True)

for element in config.ELEMENTS:
    print(f"Building density for {element}")

    df = pd.read_csv(f"data/{element}.csv")
    df = df.dropna(subset=[config.MEASUREMENT_TARGET])

    X = df[[config.MEASUREMENT_TARGET]].values

    nbrs = NearestNeighbors(
        n_neighbors=config.DENSITY_KNN_K,
        algorithm="ball_tree"
    ).fit(X)

    distances, _ = nbrs.kneighbors(X)

    # Inverse mean distance = local density proxy
    local_density = 1.0 / (np.mean(distances[:, 1:], axis=1) + 1e-12)

    # Bin density
    density_regime = pd.qcut(
        local_density,
        q=config.DENSITY_BINS,
        labels=False,
        duplicates="drop"
    )

    out = pd.DataFrame({
        "local_density": local_density,
        "density_regime": density_regime.astype(int)
    })

    out.to_csv(f"data/density_features/density_{element}.csv", index=False)
