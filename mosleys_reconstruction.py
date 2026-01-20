# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Sub-driver specific to models. Acts as the main driver for
#          the Mosley's Law reconstruction.
# ######################################################################


import csv
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

import config


def fit_sigma_grid(g, sigma_min=0.0, sigma_max=20.0, steps=200):
    """
    This function is the sub-application driver.

    @param        g : pandas dataframe

          sigma_min : float

          sigma_max : float

              steps : int

    @return     best : keyword dictionary

    @exception    na : na

    @note            : Controls are found in config.py
    """
    # Fit E ≈ A (Z - sigma)^2 * delta  with best A for each sigma
    Z = g["Z"].to_numpy()
    delta = g["delta_inv_n2"].to_numpy()
    E = g["photon_eV"].to_numpy()

    sigmas = np.linspace(sigma_min, sigma_max, steps)
    best = None

    for s in sigmas:
        P = ((Z - s)**2) * delta
        if np.any(P <= 0):
            continue
        # best A in least squares: A = (P·E)/(P·P)
        A = float(np.dot(P, E) / np.dot(P, P))
        resid = E - A * P
        sse = float(np.dot(resid, resid))
        if (best is None) or (sse < best["sse"]):
            best = {"sigma": float(s), "A": A, "sse": sse}
    return best

def reconstruction():
    """
    This function is the sub-application driver.

    @param        na : na

    @return       na : na

    @exception     e : flags via output window and continues

    @note            : Controls are found in config.py
    """
    # -----------------------
    # Load Z lookup
    # -----------------------
    z_lookup = {}
    with open('isotope_data.csv', 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            z_lookup[row['Element_Symbol'].strip()] = int(row['Z'])

    # -----------------------
    # Load base dataframe ONCE
    # -----------------------
    df0 = pd.read_csv("data/all.csv", low_memory=False)

    df0["wl_nm"] = pd.to_numeric(df0[config.MEASUREMENT_TARGET], errors="coerce")
    df0["Ei_eV"] = pd.to_numeric(df0["Ei_eV"], errors="coerce")
    df0["Ek_eV"] = pd.to_numeric(df0["Ek_eV"], errors="coerce")

    df0["photon_eV"] = (df0["Ei_eV"] - df0["Ek_eV"]).abs()
    df0["Z"] = df0["symbol"].map(z_lookup)

    df0 = df0.dropna(subset=["photon_eV", "Z", "n_i", "n_k"]).copy()

    if config.CLASSIC_MOSELEY == True:

        # ============================================================
        # PATH 1 — Classic Moseley collapse (expected to fail globally)
        # ============================================================
        df1 = df0.copy()

        df1["delta_inv_n2"] = (1 / df1["n_k"]**2 - 1 / df1["n_i"]**2).abs()
        df1 = df1[df1["delta_inv_n2"] > 0].copy()

        df1["X"] = df1["Z"]**2 * df1["delta_inv_n2"]

        X1 = df1[["X"]].values
        y1 = df1["photon_eV"].values

        model1 = LinearRegression()
        model1.fit(X1, y1)

        print("\nPATH 1 — Collapsed Moseley")
        print("Slope:", model1.coef_[0])
        print("Intercept:", model1.intercept_)
        print("R²:", model1.score(X1, y1))

    if config.SCALING_MOSELEY == True:

        # ============================================================
        # PATH 2 — Scaling test (true Moseley question)
        # ============================================================
        df2 = df0.copy()

        df2["delta_inv_n2"] = (1 / df2["n_k"]**2 - 1 / df2["n_i"]**2).abs()
        df2 = df2[df2["delta_inv_n2"] > 0].copy()

        df2["E_scaled"] = df2["photon_eV"] / (df2["Z"]**2)

        X2 = df2[["delta_inv_n2"]].values
        y2 = df2["E_scaled"].values

        model2 = LinearRegression()
        model2.fit(X2, y2)

        print("\nPATH 2 — Moseley scaling")
        print("Scaled slope (eV):", model2.coef_[0])
        print("Intercept:", model2.intercept_)
        print("R²:", model2.score(X2, y2))

    if config.NEGATIVE_RESULT == True:

        # ============================================================
        # PATH 3 — Negative result (global absolute-energy failure)
        # ============================================================
        df3 = df0.copy()

        df3["X_k"] = df3["Z"]**2 / df3["n_k"]**2
        df3["X_i"] = df3["Z"]**2 / df3["n_i"]**2
        df3 = df3[df3["n_k"] != df3["n_i"]].copy()

        X3 = df3[["X_k", "X_i"]].values
        y3 = df3["photon_eV"].values

        model3 = LinearRegression()
        model3.fit(X3, y3)

        print("\nPATH 3 — Global linear failure")
        print("β_k:", model3.coef_[0])
        print("β_i:", model3.coef_[1])
        print("Intercept:", model3.intercept_)
        print("R²:", model3.score(X3, y3))

        ### Part IV

        dfL = df0.copy()

        dfL["delta_inv_n2"] = (1/dfL["n_k"]**2 - 1/dfL["n_i"]**2).abs()
        dfL = dfL.dropna(subset=["photon_eV", "Z", "delta_inv_n2"]).copy()

        # Power-law predictor P = Z^2 * Δ(1/n^2)
        dfL = dfL[(dfL["photon_eV"] > 0) & (dfL["Z"] > 0) & (dfL["delta_inv_n2"] > 0)].copy()
        dfL["P"] = (dfL["Z"]**2) * dfL["delta_inv_n2"]

        # log-log fit: log(E) vs log(P)
        x = np.log(dfL["P"].to_numpy()).reshape(-1, 1)
        y = np.log(dfL["photon_eV"].to_numpy())

        m = LinearRegression(fit_intercept=True)
        m.fit(x, y)

        print("\nLOG-LOG Test A: log(E) = a + b log(P)")
        print("b (expected ~1):", float(m.coef_[0]))
        print("a:", float(m.intercept_))
        print("R²:", float(m.score(x, y)))

        ### Part V
        dfZ = df0.copy()

        dfZ["delta_inv_n2"] = (1/dfZ["n_k"]**2 - 1/dfZ["n_i"]**2).abs()
        dfZ = dfZ.dropna(subset=["photon_eV", "Z", "delta_inv_n2"]).copy()
        dfZ = dfZ[(dfZ["photon_eV"] > 0) & (dfZ["Z"] > 0) & (dfZ["delta_inv_n2"] > 0)].copy()

        # Target: log(E / Δ)
        y = np.log((dfZ["photon_eV"] / dfZ["delta_inv_n2"]).to_numpy())

        # Predictor: log(Z)
        x = np.log(dfZ["Z"].to_numpy()).reshape(-1, 1)

        m = LinearRegression(fit_intercept=True)
        m.fit(x, y)

        print("\nLOG-LOG Test B: log(E/Δ) = a + p log(Z)")
        print("p (Moseley expects ~2 hydrogenic):", float(m.coef_[0]))
        print("a:", float(m.intercept_))
        print("R²:", float(m.score(x, y)))

        dfA = df0.copy()
        dfA["delta_inv_n2"] = (1/dfA["n_k"]**2 - 1/dfA["n_i"]**2).abs()
        dfA = dfA[(dfA["delta_inv_n2"] > 0) & (dfA["photon_eV"] > 0)].copy()

        # group by exact (n_i, n_k)
        results = []
        min_group = 200  # set higher if you want very stable fits

        for (ni, nk), g in dfA.groupby(["n_i", "n_k"]):
            if len(g) < min_group:
                continue
            X = (g["Z"]**2).to_numpy().reshape(-1, 1)
            y = g["photon_eV"].to_numpy()

            m = LinearRegression(fit_intercept=True)
            m.fit(X, y)

            results.append({
                "n_i": int(ni),
                "n_k": int(nk),
                "N": len(g),
                "slope_eV_per_Z2": float(m.coef_[0]),
                "intercept_eV": float(m.intercept_),
                "R2": float(m.score(X, y)),
            })

        res_df = pd.DataFrame(results).sort_values(["R2", "N"], ascending=[False, False])
        print("\nRECONSTRUCTION A — Per-(n_i,n_k) fits (top 20 by R²):")
        print(res_df.head(20))
        print("\nWorst 20 by R² (diagnostic):")
        print(res_df.tail(20))

        dfB = df0.copy()
        dfB = dfB[(dfB["n_k"] != dfB["n_i"]) & (dfB["photon_eV"] > 0)].copy()
        dfB["X_k"] = dfB["Z"]**2 / dfB["n_k"]**2
        dfB["X_i"] = dfB["Z"]**2 / dfB["n_i"]**2

        dfB = dfB.reset_index(drop=True)

        X = dfB[["X_k", "X_i"]].to_numpy()
        y = dfB["photon_eV"].to_numpy()

        base = LinearRegression().fit(X, y)
        yhat_base = base.predict(X)
        dfB["resid"] = y - yhat_base

        K = 8
        km = KMeans(n_clusters=K, random_state=42, n_init=10)
        dfB["cluster"] = km.fit_predict(X)

        yhat = np.zeros(len(dfB))

        cluster_stats = []
        for c, g in dfB.groupby("cluster"):
            Xc = g[["X_k","X_i"]].to_numpy()
            yc = g["photon_eV"].to_numpy()

            mc = LinearRegression().fit(Xc, yc)
            yhat[g.index.values] = mc.predict(Xc)

            cluster_stats.append(
                (int(c), len(g), float(mc.score(Xc, yc)),
                 float(mc.coef_[0]), float(mc.coef_[1]))
            )

        print("\nRECONSTRUCTION B — Piecewise linear by latent clusters")
        print("Global R² (piecewise):", float(r2_score(y, yhat)))
        print("Cluster stats: (cluster, N, R²_cluster, beta_k, beta_i)")
        for row in sorted(cluster_stats, key=lambda t: t[2], reverse=True):
            print(row)

        dfC = df0.copy()
        dfC["delta_inv_n2"] = (1/dfC["n_k"]**2 - 1/dfC["n_i"]**2).abs()
        dfC = dfC[(dfC["delta_inv_n2"] > 0) & (dfC["photon_eV"] > 0)].copy()

        min_group = 500
        sigma_results = []
        for (ni, nk), g in dfC.groupby(["n_i","n_k"]):
            if len(g) < min_group:
                continue
            best = fit_sigma_grid(g, sigma_min=0.0, sigma_max=30.0, steps=300)
            if best:
                sigma_results.append({"n_i": int(ni), "n_k": int(nk), "N": len(g), **best})

        sigma_df = pd.DataFrame(sigma_results).sort_values("sse")
        print("\nRECONSTRUCTION C — Screening fit per (n_i,n_k) (top 20):")
        print(sigma_df.head(20))

    if config.H_ONLY == True:

        # ============================================================
        # CONTROL — Hydrogen-only reconstruction
        # ============================================================
        dfH = df0.copy()
        dfH = dfH[(dfH["symbol"] == "Li") & (dfH["photon_eV"] > 0)].copy()

        # Compute Δ(1/n^2)
        dfH["delta_inv_n2"] = (1/dfH["n_k"]**2 - 1/dfH["n_i"]**2).abs()
        dfH = dfH[dfH["delta_inv_n2"] > 0].copy()

        # Linear fit: E = m * Δ(1/n^2) + b
        X = dfH[["delta_inv_n2"]].to_numpy()
        y = dfH["photon_eV"].to_numpy()

        model = LinearRegression(fit_intercept=True)
        model.fit(X, y)

        print("\nHYDROGEN-ONLY CONTROL")
        print("Slope (expected ~13.6 eV):", float(model.coef_[0]))
        print("Intercept (expected ~0):", float(model.intercept_))
        print("R²:", float(model.score(X, y)))
        print("N:", len(dfH))
