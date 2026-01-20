# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Function container specific to each model. Consolidates
#          model code outside of main and sub-driver loops.
# ######################################################################

import tensorflow as tf
tf.get_logger().setLevel("ERROR")
import os
import numpy as np
from sklearn.metrics import classification_report
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam

from data_functions import resolve_element
import nn_functions as fn
import visualization_functions as vis
import config


# ----------------------------
# n-only model
# ----------------------------

def run_n_model(
    element: str,
    data_dir: str = config.DATA_DIR,
    density_dir: str = config.DENSITY_DIR,
    fig_dir: str = config.FIGURES_DIR,
    results_dir: str = config.RESULTS_DIR,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    random_state: int = config.SEED,
    show_plots: bool = config.SHOW_PLOTS,
    use_density: bool = config.USE_DENSITY,
):
    """
    Existence-proof: recover (n_i, n_k).

    @param     element : string

              data_dir : KWARG, str

           density_dir : KWARG, str

               fig_dir : KWARG, str

           results_dir : KWARG, str

                epochs : KWARG, int

            batch_size : KWARG, int

          random_state : KWARG, int

            show_plots : KWARG, bool

           use_density : KWARG, bool

    @return    summary : keyword dictionary

    @exception      na : na

    @note              : Saves: loss + confusion plots + JSON summary.
                         Controls are found in config.py
    """

    element_data = resolve_element(element)
    try:
        element = element_data['key']
    except:
        element = 'all'
    fn.ensure_dir(fig_dir)
    fn.ensure_dir(results_dir)

    print(f"\n[n-model] Running on element: {element}")

    df = fn.load_element(
        element,
        data_dir=data_dir,
        density_dir=density_dir,
        require_density=use_density,
    )

    FEATURE_COLS = fn.base_feature_cols(use_density=use_density)
    TARGET_COLS = ["n_i", "n_k"]

    df = df.dropna(subset=FEATURE_COLS + TARGET_COLS).copy()
    df["n_i"] = df["n_i"].astype(int)
    df["n_k"] = df["n_k"].astype(int)

    X_train, X_test, y_train, y_test, scaler, test_idx = fn.build_train_test_split(
        df,
        feature_cols=FEATURE_COLS,
        target_cols=TARGET_COLS,
        random_state=random_state,
    )

    # categorical (n is sparse; label encoding helps)
    ytr_ni, yte_ni, le_ni, ni_classes, _, _ = fn.encode_target_np(y_train, y_test, "n_i")
    ytr_nk, yte_nk, le_nk, nk_classes, _, _ = fn.encode_target_np(y_train, y_test, "n_k")

    inputs = Input(shape=(X_train.shape[1],), name="inputs")
    x = Dense(32, activation="relu")(inputs)
    x = Dense(32, activation="relu")(x)

    out_ni = Dense(ni_classes, activation="sigmoid", name="n_i")(x)
    out_nk = Dense(nk_classes, activation="sigmoid", name="n_k")(x)

    model = Model(inputs=inputs, outputs=[out_ni, out_nk])
    model.compile(
        optimizer=Adam(1e-3),
        loss={
            "n_i": "binary_crossentropy",
            "n_k": fn.categorical_focal_loss(gamma=2.0, alpha=0.25),
        },
        metrics={
            "n_i": "accuracy",
            "n_k": "accuracy",
        }
    )

    history = model.fit(
        X_train,
        {"n_i": ytr_ni, "n_k": ytr_nk},
        validation_data=(X_test, {"n_i": yte_ni, "n_k": yte_nk}),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    pred_ni, pred_nk = model.predict(X_test, verbose=0)
    pred_ni = le_ni.inverse_transform(np.argmax(pred_ni, axis=1))
    pred_nk = le_nk.inverse_transform(np.argmax(pred_nk, axis=1))

    true_ni = np.asarray(y_test["n_i"]).ravel()
    true_nk = np.asarray(y_test["n_k"]).ravel()

    print("\n=== n_i classification ===")
    print(classification_report(true_ni, pred_ni, digits=3, zero_division=0))
    print("\n=== n_k classification ===")
    print(classification_report(true_nk, pred_nk, digits=3, zero_division=0))

    fig_base = os.path.join(fig_dir, f"n_{element}")
    vis._plot_loss(history, f"{fig_base}_loss.png", f"Training convergence (n, {element})", show_plots)
    vis._plot_confusions(
        {"n_i": true_ni, "n_k": true_nk},
        {"n_i": pred_ni, "n_k": pred_nk},
        f"{fig_base}_confusion.png",
        f"Confusion matrices (n, {element})",
        show_plots,
    )

    metrics_ni = fn.compute_metrics(true_ni, pred_ni)
    metrics_nk = fn.compute_metrics(true_nk, pred_nk)

    summary = {
        "element": element,
        "mode": "n_only",
        "use_density": bool(use_density),
        "n_samples": int(len(df)),
        "n_i_classes": int(ni_classes),
        "n_k_classes": int(nk_classes),
        "feature_cols": FEATURE_COLS,

        "n_i_accuracy": metrics_ni["accuracy"],
        "n_i_balanced_accuracy": metrics_ni["balanced_accuracy"],

        "n_k_accuracy": metrics_nk["accuracy"],
        "n_k_balanced_accuracy": metrics_nk["balanced_accuracy"],
    }

    out_json = os.path.join(results_dir, f"n_{element}.json")
    fn.save_json(summary, out_json)

    print(f"[n-model] Accuracy n_i: {metrics_ni['accuracy']:.4f}")
    print(f"[n-model] Balanced Accuracy n_i: {metrics_ni['balanced_accuracy']:.4f}")

    print(f"[n-model] Accuracy n_k: {metrics_nk['accuracy']:.4f}")
    print(f"[n-model] Balanced Accuracy n_k: {metrics_nk['balanced_accuracy']:.4f}")

    return summary


# ----------------------------
# l-only model
# ----------------------------

def run_l_model(
    element: str,
    data_dir: str = config.DATA_DIR,
    density_dir: str = config.DENSITY_DIR,
    fig_dir: str = config.FIGURES_DIR,
    results_dir: str = config.RESULTS_DIR,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    random_state: int = config.SEED,
    show_plots: bool = config.SHOW_PLOTS,
    use_density: bool = config.USE_DENSITY,
):
    """
    Existence-proof: recover (l_i, l_k).

    @param     element : string

              data_dir : KWARG, str

           density_dir : KWARG, str

               fig_dir : KWARG, str

           results_dir : KWARG, str

                epochs : KWARG, int

            batch_size : KWARG, int

          random_state : KWARG, int

            show_plots : KWARG, bool

           use_density : KWARG, bool

    @return    summary : keyword dictionary

    @exception      na : na

    @note              : Saves: loss + confusion plots + JSON summary.
                         Controls are found in config.py
    """

    element_data = resolve_element(element)
    try:
        element = element_data['key']
    except:
        element = 'all'
    fn.ensure_dir(fig_dir)
    fn.ensure_dir(results_dir)

    print(f"\n[l-model] Running on element: {element}")

    df = fn.load_element(
        element,
        data_dir=data_dir,
        density_dir=density_dir,
        require_density=use_density,
    )

    FEATURE_COLS = fn.base_feature_cols(use_density=use_density)
    TARGET_COLS = ["l_i", "l_k"]

    df = df.dropna(subset=FEATURE_COLS + TARGET_COLS).copy()
    df["l_i"] = df["l_i"].astype(int)
    df["l_k"] = df["l_k"].astype(int)

    X_train, X_test, y_train, y_test, scaler, test_idx = fn.build_train_test_split(
        df,
        feature_cols=FEATURE_COLS,
        target_cols=TARGET_COLS,
        random_state=random_state,
    )

    ytr_li, yte_li, le_li, li_classes, _, _ = fn.encode_target_np(y_train, y_test, "l_i")
    ytr_lk, yte_lk, le_lk, lk_classes, _, _ = fn.encode_target_np(y_train, y_test, "l_k")

    inputs = Input(shape=(X_train.shape[1],), name="inputs")
    x = Dense(32, activation="relu")(inputs)
    x = Dense(32, activation="relu")(x)

    out_li = Dense(li_classes, activation="sigmoid", name="l_i")(x)
    out_lk = Dense(lk_classes, activation="sigmoid", name="l_k")(x)

    model = Model(inputs=inputs, outputs=[out_li, out_lk])
    model.compile(
        optimizer=Adam(1e-3),
        loss={
            "l_i": "binary_crossentropy",
            "l_k": "binary_crossentropy",
        },
        metrics={
            "l_i": "accuracy",
            "l_k": "accuracy",
        }
    )

    history = model.fit(
        X_train,
        {"l_i": ytr_li, "l_k": ytr_lk},
        validation_data=(X_test, {"l_i": yte_li, "l_k": yte_lk}),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    pred_li, pred_lk = model.predict(X_test, verbose=0)
    pred_li = le_li.inverse_transform(np.argmax(pred_li, axis=1))
    pred_lk = le_lk.inverse_transform(np.argmax(pred_lk, axis=1))

    true_li = np.asarray(y_test["l_i"]).ravel()
    true_lk = np.asarray(y_test["l_k"]).ravel()

    print("\n=== l_i classification ===")
    print(classification_report(true_li, pred_li, digits=3, zero_division=0))
    print("\n=== l_k classification ===")
    print(classification_report(true_lk, pred_lk, digits=3, zero_division=0))

    fig_base = os.path.join(fig_dir, f"l_{element}")
    vis._plot_loss(history, f"{fig_base}_loss.png", f"Training convergence (l, {element})", show_plots)
    vis._plot_confusions(
        {"l_i": true_li, "l_k": true_lk},
        {"l_i": pred_li, "l_k": pred_lk},
        f"{fig_base}_confusion.png",
        f"Confusion matrices (l, {element})",
        show_plots,
    )

    metrics_li = fn.compute_metrics(true_li, pred_li)
    metrics_lk = fn.compute_metrics(true_lk, pred_lk)

    summary = {
        "element": element,
        "mode": "l_only",
        "use_density": bool(use_density),
        "n_samples": int(len(df)),
        "l_i_classes": int(li_classes),
        "l_k_classes": int(lk_classes),
        "feature_cols": FEATURE_COLS,

        "l_i_accuracy": metrics_li["accuracy"],
        "l_i_balanced_accuracy": metrics_li["balanced_accuracy"],

        "l_k_accuracy": metrics_lk["accuracy"],
        "l_k_balanced_accuracy": metrics_lk["balanced_accuracy"],
    }

    out_json = os.path.join(results_dir, f"l_{element}.json")
    fn.save_json(summary, out_json)

    print(f"[l-model] Accuracy l_i: {metrics_li['accuracy']:.4f}")
    print(f"[l-model] Balanced Accuracy l_i: {metrics_li['balanced_accuracy']:.4f}")

    print(f"[l-model] Accuracy l_k: {metrics_lk['accuracy']:.4f}")
    print(f"[l-model] Balanced Accuracy l_k: {metrics_lk['balanced_accuracy']:.4f}")

    return summary


# ----------------------------
# combined model
# ----------------------------

def run_combined_model(
    element: str,
    data_dir: str = config.DATA_DIR,
    density_dir: str = config.DENSITY_DIR,
    fig_dir: str = config.FIGURES_DIR,
    results_dir: str = config.RESULTS_DIR,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    random_state: int = config.SEED,
    show_plots: bool = config.SHOW_PLOTS,
    use_density: bool = config.USE_DENSITY,
):
    """
    Existence-proof: joint recoverability (n_i, l_i, n_k, l_k)
                     using spectral observables only.

    @param     element : string

              data_dir : KWARG, str

           density_dir : KWARG, str

               fig_dir : KWARG, str

           results_dir : KWARG, str

                epochs : KWARG, int

            batch_size : KWARG, int

          random_state : KWARG, int

            show_plots : KWARG, bool

           use_density : KWARG, bool

    @return    summary : keyword dictionary

    @exception      na : na

    @note              : Saves: loss + confusion plots + JSON summary.
                         Controls are found in config.py
    """

    # ----------------------------
    # setup
    # ----------------------------
    element_data = resolve_element(element)
    try:
        element = element_data['key']
    except:
        element = 'all'

    fn.ensure_dir(fig_dir)
    fn.ensure_dir(results_dir)

    print(f"\n[combined-model] Running on element: {element}")

    # ----------------------------
    # data loading
    # ----------------------------
    df = fn.load_element(
        element,
        data_dir=data_dir,
        density_dir=density_dir,
        require_density=use_density,
    )

    FEATURE_COLS = fn.base_feature_cols(use_density=use_density)
    TARGET_COLS = ["n_i", "l_i", "n_k", "l_k"]

    df = df.dropna(subset=FEATURE_COLS + TARGET_COLS).copy()
    for c in TARGET_COLS:
        df[c] = df[c].astype(int)

    X_train, X_test, y_train, y_test, scaler, test_idx = fn.build_train_test_split(
        df,
        feature_cols=FEATURE_COLS,
        target_cols=TARGET_COLS,
        random_state=random_state,
    )

    # ----------------------------
    # target encoding
    # ----------------------------
    ytr_ni, yte_ni, le_ni, ni_classes, _, _ = fn.encode_target_np(y_train, y_test, "n_i")
    ytr_li, yte_li, le_li, li_classes, _, _ = fn.encode_target_np(y_train, y_test, "l_i")
    ytr_nk, yte_nk, le_nk, nk_classes, _, _ = fn.encode_target_np(y_train, y_test, "n_k")
    ytr_lk, yte_lk, le_lk, lk_classes, _, _ = fn.encode_target_np(y_train, y_test, "l_k")

    # ----------------------------
    # model
    # ----------------------------
    inputs = Input(shape=(X_train.shape[1],), name="inputs")
    x = Dense(32, activation="relu")(inputs)
    x = Dense(32, activation="relu")(x)

    outputs = {
        "n_i": Dense(ni_classes, activation="sigmoid", name="n_i")(x),
        "l_i": Dense(li_classes, activation="sigmoid", name="l_i")(x),
        "n_k": Dense(nk_classes, activation="sigmoid", name="n_k")(x),
        "l_k": Dense(lk_classes, activation="sigmoid", name="l_k")(x),
    }

    model = Model(inputs=inputs, outputs=list(outputs.values()))
    model.compile(
        optimizer=Adam(1e-3),
        loss={
            "n_i": "binary_crossentropy",
            "l_i": "binary_crossentropy",
            "n_k": fn.categorical_focal_loss(gamma=2.0, alpha=0.25),
            "l_k": "binary_crossentropy",
        },
        metrics={k: "accuracy" for k in outputs},
    )

    history = model.fit(
        X_train,
        {
            "n_i": ytr_ni,
            "l_i": ytr_li,
            "n_k": ytr_nk,
            "l_k": ytr_lk,
        },
        validation_data=(
            X_test,
            {
                "n_i": yte_ni,
                "l_i": yte_li,
                "n_k": yte_nk,
                "l_k": yte_lk,
            },
        ),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    # ----------------------------
    # predictions
    # ----------------------------
    pred_ni, pred_li, pred_nk, pred_lk = model.predict(X_test, verbose=0)

    pred_ni = le_ni.inverse_transform(np.argmax(pred_ni, axis=1))
    pred_li = le_li.inverse_transform(np.argmax(pred_li, axis=1))
    pred_nk = le_nk.inverse_transform(np.argmax(pred_nk, axis=1))
    pred_lk = le_lk.inverse_transform(np.argmax(pred_lk, axis=1))

    true_ni = np.asarray(y_test["n_i"])
    true_li = np.asarray(y_test["l_i"])
    true_nk = np.asarray(y_test["n_k"])
    true_lk = np.asarray(y_test["l_k"])

    # ----------------------------
    # metrics (unmasked)
    # ----------------------------
    metrics = {
        "n_i": fn.compute_metrics(true_ni, pred_ni),
        "l_i": fn.compute_metrics(true_li, pred_li),
        "n_k": fn.compute_metrics(true_nk, pred_nk),
        "l_k": fn.compute_metrics(true_lk, pred_lk),
    }

    for k, v in metrics.items():
        print(
            f"[combined] {k} | "
            f"Acc: {v['accuracy']:.3f} | "
            f"BalAcc: {v['balanced_accuracy']:.3f}"
        )

    # ----------------------------
    # physics-aware masking
    # ----------------------------
    dl_mask = fn.delta_l_mask(true_li, pred_lk)
    nk_lt_ni_mask = pred_nk < true_ni
    combined_mask = dl_mask & nk_lt_ni_mask

    metrics_masked = {
        "dl_only_nk": fn.masked_metrics(true_nk, pred_nk, dl_mask),
        "dl_only_lk": fn.masked_metrics(true_lk, pred_lk, dl_mask),
        "dl_nk_lt_ni": fn.masked_metrics(true_nk, pred_nk, combined_mask),
    }

    print(f"Mask retention (Δℓ): {dl_mask.mean():.3f}")
    print(f"Mask retention (Δℓ & n_k<n_i): {combined_mask.mean():.3f}")

    # ----------------------------
    # plots
    # ----------------------------
    fig_base = os.path.join(fig_dir, f"combined_{element}")
    vis._plot_loss(
        history,
        f"{fig_base}_loss.png",
        f"Training convergence (combined, {element})",
        show_plots,
    )

    vis._plot_confusions(
        {"n_i": true_ni, "l_i": true_li, "n_k": true_nk, "l_k": true_lk},
        {"n_i": pred_ni, "l_i": pred_li, "n_k": pred_nk, "l_k": pred_lk},
        f"{fig_base}_confusion.png",
        f"Confusion matrices (combined, {element})",
        show_plots,
    )

    # ----------------------------
    # summary JSON
    # ----------------------------
    summary = {
        "element": element,
        "mode": "combined",
        "use_density": bool(use_density),
        "n_samples": int(len(df)),
        "feature_cols": FEATURE_COLS,

        "metrics": metrics,
        "metrics_masked": metrics_masked,

        "class_counts": {
            "n_i": ni_classes,
            "l_i": li_classes,
            "n_k": nk_classes,
            "l_k": lk_classes,
        },

        "mask_retention": {
            "delta_l": float(dl_mask.mean()),
            "delta_l_and_nk_lt_ni": float(combined_mask.mean()),
        },
    }

    out_json = os.path.join(results_dir, f"combined_{element}.json")
    fn.save_json(summary, out_json)

    return summary

# ============================================================
# Final refactored model runner (multi-head safe)
# ============================================================

def run_canon_model_refactored(
    element: str,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    random_state: int = config.SEED,
    use_density: bool = config.USE_DENSITY,
):
    """
    Canonical multi-head model with balanced accuracy reporting.

    @param     element : string

                epochs : KWARG, int

            batch_size : KWARG, int

          random_state : KWARG, int

           use_density : KWARG, bool

    @return    summary : keyword dictionary

    @exception      na : na

    @note              : Saves: loss + confusion plots + JSON summary.
                         Controls are found in config.py
    """

    # ------------------------------------------------------------
    # 1) Load data
    # ------------------------------------------------------------
    df = fn.load_element(
        element,
        data_dir="data",
        density_dir="data/density_features",
        require_density=use_density,
    )

    FEATURE_COLS = ["wl_use", "maximum_wl", "minimum_wl"]
    TARGET_COLS  = ["n_i_canon", "l_i_canon", "n_k_canon", "l_k_canon"]
    keep_cols = FEATURE_COLS + TARGET_COLS

    df = df[keep_cols].copy().dropna(subset=keep_cols)
    for c in TARGET_COLS:
        df[c] = df[c].astype(int)

    if df.empty:
        print(f"[!] No valid rows for element {element}")
        return None

    # ------------------------------------------------------------
    # 2) Train/test split
    # ------------------------------------------------------------
    X_train, X_test, y_train, y_test, scaler = fn.build_train_test_split_canon(
        df,
        feature_cols=FEATURE_COLS,
        target_cols=TARGET_COLS,
        random_state=random_state,
    )

    # ------------------------------------------------------------
    # 3) Remap labels (keep test aligned; unseen -> -1)
    # ------------------------------------------------------------
    inv_maps = {}
    test_masks = []

    for key in TARGET_COLS:
        ytr_idx, yte_idx, mask, fwd, inv = fn.remap_to_contiguous_keep_shape(
            y_train[key],
            y_test[key],
        )
        y_train[key] = ytr_idx
        y_test[key]  = yte_idx
        inv_maps[key] = inv
        test_masks.append(mask)

    final_test_mask = np.logical_and.reduce(test_masks)

    X_test = X_test[final_test_mask]
    for key in TARGET_COLS:
        y_test[key] = y_test[key][final_test_mask]

    retention = float(final_test_mask.mean()) if len(final_test_mask) else 0.0
    print(f"\n[{element}] Test retention after unseen-label drop: {retention:.3f}")

    # ------------------------------------------------------------
    # 4) Class counts (from TRAIN)
    # ------------------------------------------------------------
    ni_classes = int(np.max(y_train["n_i_canon"])) + 1
    li_classes = int(np.max(y_train["l_i_canon"])) + 1
    nk_classes = int(np.max(y_train["n_k_canon"])) + 1
    lk_classes = int(np.max(y_train["l_k_canon"])) + 1

    # ------------------------------------------------------------
    # 5) Model
    # ------------------------------------------------------------
    inputs = Input(shape=(X_train.shape[1],), name="inputs")
    x = Dense(32, activation="relu")(inputs)
    x = Dense(32, activation="relu")(x)

    out_ni = Dense(ni_classes, activation="sigmoid", name="n_i")(x)
    out_li = Dense(li_classes, activation="sigmoid", name="l_i")(x)
    out_nk = Dense(nk_classes, activation="sigmoid", name="n_k")(x)
    out_lk = Dense(lk_classes, activation="sigmoid", name="l_k")(x)

    model = Model(inputs=inputs, outputs=[out_ni, out_li, out_nk, out_lk])

    model.compile(
        optimizer=Adam(1e-3),
        loss={
            "n_i": "sparse_categorical_crossentropy",
            "l_i": "sparse_categorical_crossentropy",
            "n_k": "sparse_categorical_crossentropy",
            "l_k": "sparse_categorical_crossentropy",
        },
        metrics={k: "accuracy" for k in ["n_i", "l_i", "n_k", "l_k"]},
    )

    history = model.fit(
        X_train,
        {
            "n_i": y_train["n_i_canon"],
            "l_i": y_train["l_i_canon"],
            "n_k": y_train["n_k_canon"],
            "l_k": y_train["l_k_canon"],
        },
        validation_data=(
            X_test,
            {
                "n_i": y_test["n_i_canon"],
                "l_i": y_test["l_i_canon"],
                "n_k": y_test["n_k_canon"],
                "l_k": y_test["l_k_canon"],
            },
        ),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    # ------------------------------------------------------------
    # 6) Predict (class indices)
    # ------------------------------------------------------------
    pred_ni, pred_li, pred_nk, pred_lk = model.predict(X_test, verbose=0)

    pred_ni = np.argmax(pred_ni, axis=1)
    pred_li = np.argmax(pred_li, axis=1)
    pred_nk = np.argmax(pred_nk, axis=1)
    pred_lk = np.argmax(pred_lk, axis=1)

    # ------------------------------------------------------------
    # 7) Decode back to physical labels
    # ------------------------------------------------------------

    true_ni = fn.decode(y_test["n_i_canon"], inv_maps["n_i_canon"])
    true_li = fn.decode(y_test["l_i_canon"], inv_maps["l_i_canon"])
    true_nk = fn.decode(y_test["n_k_canon"], inv_maps["n_k_canon"])
    true_lk = fn.decode(y_test["l_k_canon"], inv_maps["l_k_canon"])

    pred_ni = fn.decode(pred_ni, inv_maps["n_i_canon"])
    pred_li = fn.decode(pred_li, inv_maps["l_i_canon"])
    pred_nk = fn.decode(pred_nk, inv_maps["n_k_canon"])
    pred_lk = fn.decode(pred_lk, inv_maps["l_k_canon"])

    # ------------------------------------------------------------
    # 8) Metrics (unmasked)
    # ------------------------------------------------------------
    metrics = {
        "n_i": fn.compute_metrics(true_ni, pred_ni),
        "l_i": fn.compute_metrics(true_li, pred_li),
        "n_k": fn.compute_metrics(true_nk, pred_nk),
        "l_k": fn.compute_metrics(true_lk, pred_lk),
    }

    for k, v in metrics.items():
        print(
            f"[{element}] {k} | "
            f"Acc: {v['accuracy']:.3f} | "
            f"BalAcc: {v['balanced_accuracy']:.3f}"
        )

    # ------------------------------------------------------------
    # 9) Physics masks
    # ------------------------------------------------------------
    dl_mask = fn.delta_l_mask(true_li, pred_lk)
    nk_lt_ni_mask = pred_nk < true_ni
    combined_mask = dl_mask & nk_lt_ni_mask

    print(f"[{element}] Mask retention (Δℓ): {dl_mask.mean():.3f}")
    print(f"[{element}] Mask retention (Δℓ & n_k<n_i): {combined_mask.mean():.3f}")

    # ------------------------------------------------------------
    # 10) Optional masked metrics
    # ------------------------------------------------------------

    metrics_masked = {
        "dl_only_nk": fn.masked_metrics(true_nk, pred_nk, dl_mask),
        "dl_only_lk": fn.masked_metrics(true_lk, pred_lk, dl_mask),
        "dl_and_nk_lt_ni": fn.masked_metrics(true_nk, pred_nk, combined_mask),
    }
    if config.PRINT_INDIVIDUAL_SUMMARY == True:
        # ------------------------------------------------------------
        # 11) Classification reports (unchanged)
        # ------------------------------------------------------------
        print(f"\n[{element}] n_i")
        print(classification_report(true_ni, pred_ni, digits=3, zero_division=0))

        print(f"\n[{element}] l_i")
        print(classification_report(true_li, pred_li, digits=3, zero_division=0))

        print(f"\n[{element}] n_k")
        print(classification_report(true_nk, pred_nk, digits=3, zero_division=0))

        print(f"\n[{element}] l_k")
        print(classification_report(true_lk, pred_lk, digits=3, zero_division=0))

    # ------------------------------------------------------------
    # 12) Summary (JSON-ready)
    # ------------------------------------------------------------
    summary = {
        "element": element,
        "mode": "canon",
        "rows": int(len(df)),
        "test_retention_seen_labels": retention,
        "use_density": bool(use_density),

        "metrics": metrics,
        "metrics_masked": metrics_masked,

        "class_counts": {
            "n_i": ni_classes,
            "l_i": li_classes,
            "n_k": nk_classes,
            "l_k": lk_classes,
        },

        "mask_retention": {
            "delta_l": float(dl_mask.mean()),
            "delta_l_and_nk_lt_ni": float(combined_mask.mean()),
        },
    }

    return summary
