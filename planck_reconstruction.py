# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Sub-driver specific to models. Acts as the main driver for
#          the Planck-Einstein relation regressive model.
# ######################################################################

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import config

def reconstruction():
    """
    This function is the sub-application driver.

    @param        na : na

    @return       na : na

    @exception     e : flags via output window and continues

    @note            : Controls are found in config.py
    """
    df = pd.read_csv("data/all.csv", low_memory=False)

    # Force numeric conversion explicitly
    df["wl_nm"] = pd.to_numeric(df[config.MEASUREMENT_TARGET], errors="coerce")
    df["Ei_eV"] = pd.to_numeric(df["Ei_eV"], errors="coerce")
    df["Ek_eV"] = pd.to_numeric(df["Ek_eV"], errors="coerce")


    df['freq'] = config.SPEED_OF_LIGHT / (df['wl_nm'] * 1e-9)
    df['photon_eV'] = abs(df['Ei_eV'] - df['Ek_eV'])
    print(df.keys)

    drop = [
        'element', 'A', 'symbol',
        'wl_obs', 'wl_obs_unc',
        'wl_ritz', 'wl_ritz_unc',
        'wl_obs_vac', 'wl_ritz_vac',
        'wl_use', 'wl_m',
        'Ei_eV', 'Ek_eV', 'intens', 'Aki_s',
        'conf_i', 'conf_k', 'term_i', 'term_k',
        'J_i', 'J_k',
        'n_i', 'l_i', 'parity_i',
        'n_k', 'l_k', 'parity_k', 'delta_l',
        'S_i', 'S_k', 'delta_S',
        'E1_orbital_allowed', 'E1_J_allowed',
        'spin_forbidden'
    ]

    df = df.drop(drop,axis='columns')

    if config.VERBOSE == True:
        print(df.head())
        print(df.shape)
    df = df.dropna()
    if config.VERBOSE == True:
        print(df.head())
        print(df.shape)

    X = df["freq"].values.reshape(-1, 1)
    y = df["photon_eV"].values

    model = LinearRegression(fit_intercept=True)
    model.fit(X, y)
    slope = model.coef_[0]
    intercept = model.intercept_
    r_square = model.score(X, y)

    print("Slope:", slope)
    print("Intercept (eV):", intercept)
    print("R²:", r_square)
    if config.COMPARE_TO_h == True:
        print(f'Ratio of Slope over h (eV): {float(model.coef_[0]) / config.PLANCK_CONSTANT_EV}')

    if config.SHOW_PLOTS == True:

        # Assume df has columns: 'freq' (Hz), 'photon_eV'
        # and you already computed slope m and intercept b

        # Subsample for visualization
        plot_df = df.sample(n=5000, random_state=42)

        # Generate regression line
        nu_line = np.linspace(df["freq"].min(), df["freq"].max(), 500)
        E_line = slope * nu_line + intercept

        plt.figure(figsize=(8, 6))

        plt.scatter(
            plot_df["freq"],
            plot_df["photon_eV"],
            s=5,
            alpha=0.3,
            label="Observed transitions"
        )

        plt.plot(
            nu_line,
            E_line,
            color="red",
            linewidth=2,
            label=r"$E = m\nu + b$"
        )

        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Photon energy (eV)")
        plt.title("Empirical Energy–Frequency Relation")
        plt.legend()
        plt.tight_layout()
        plt.show()

        df["residual_eV"] = df["photon_eV"] - (slope * df["freq"] + intercept)

        res_df = df.sample(n=5000, random_state=42)

        plt.figure(figsize=(8, 4))
        plt.scatter(
            res_df["freq"],
            res_df["residual_eV"],
            s=5,
            alpha=0.3
        )
        plt.axhline(0, color="red", linewidth=1)

        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Residual (eV)")
        plt.title("Residuals of Linear Energy–Frequency Fit")
        plt.tight_layout()
        plt.show()
