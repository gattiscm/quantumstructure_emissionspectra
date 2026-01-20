# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Sub-driver specific to density preprocessing requirements.
#          Acts as the main driver for this and contains sub functions.
# ######################################################################

import os
import numpy as np
import pandas as pd

import config
import nn_functions as fn
from config import DATA_DIR
from data_functions import resolve_element


def compute_density_simple_window(df: pd.DataFrame, window: int = 5) -> np.ndarray:
    """
    Simple local density proxy: count of lines in a +/- window (by sorted energy index).

    @param          df : pandas dataframe

                window : KWARG, int

    @return       dens : float

    @exception      na : na

    @note              : na
    """

    n = len(df)
    dens = np.zeros(n, dtype=np.float32)
    for i in range(n):
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        dens[i] = (hi - lo)
    return dens


def run_density_for_element(
    element: str,
    data_dir: str = DATA_DIR,
    out_dir: str = f"{DATA_DIR}/density_features",
    window: int = 5,
) -> str:
    """
    Generates: data/density_features/density_{element}.csv

    @param element : string

           data_dir : KWARG, string from config file

            out_dir : KWARG, string from config file

             window : KWARG, int

    @return outpath : na

    @exception   na : na

    @note           : Applies fn.automated_uncertainty_drops
                      BEFORE density to guarantee alignment.
    """

    element_data = resolve_element(element)
    element = element_data['key']
    os.makedirs(out_dir, exist_ok=True)

    in_path = os.path.join(data_dir, f"{element}.csv")
    out_path = os.path.join(out_dir, f"density_{element}.csv")

    df = pd.read_csv(in_path)
    df = fn.automated_uncertainty_drops(df)

    # Must match model ordering basis:
    df = df.sort_values(config.MEASUREMENT_TARGET).reset_index(drop=True)

    df["local_density"] = compute_density_simple_window(df, window=window)

    # Use config bins; qcut can drop bins if duplicates -> that's fine
    df["density_regime"] = pd.qcut(
        df["local_density"],
        q=config.DENSITY_BINS,
        labels=False,
        duplicates="drop",
    ).astype("Int64")

    # Keep a stable row alignment key (optional but useful)
    df["row_id"] = np.arange(len(df), dtype=np.int64)

    out = df[["row_id", "local_density", "density_regime"]]
    out.to_csv(out_path, index=False)

    print(f"[✓] Density features written: {out_path} (rows={len(out)})")
    return out_path


def run_density_all(
    elements=None,
    data_dir: str = DATA_DIR,
    out_dir: str = f"{DATA_DIR}/density_features",
    window: int = 5,
):
    """
    This function is the sub-application driver.

    @param elements : KWARG, array

           data_dir : KWARG, string from config file

            out_dir : KWARG, string from config file

             window : KWARG, int

    @return       na : na

    @exception    el : flags via output window and continues

    @note            : Controls are found in config.py
    """

    if elements is None:
        elements = config.ELEMENTS

    for el in elements:
        try:
            run_density_for_element(el, data_dir=data_dir, out_dir=out_dir, window=window)
        except:
            print(f'Insufficient data : {el}')


if __name__ == "__main__":
    run_density_all()
