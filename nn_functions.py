# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Functions container used in neural network models.
# ######################################################################

import csv
import json
import numpy as np
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import balanced_accuracy_score
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical

import config

Z_DATA = {}
M_DATA = {}

with open('isotope_data.csv', 'r',encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        Z_DATA[row['Element_Symbol'].strip()] = int(row['Z'])
        try:
            M_DATA[row['Symbol2'].strip()] = float(row['Mass'])
        except:
            pass

def delta_l_mask(l_i_true, l_k_pred):
    """
    Enforce electric dipole selection rule: Δℓ = ±1

    @param    l_i_true : np.ndarray    # True initial ℓ values

              l_k_pred : np.ndarray    # Predicted final ℓ values

    @return       mask : np.ndarray[bool]   # True where |ℓ_k - ℓ_i| == 1

    @exception      na : na

    @note              : na
    """

    return np.abs(l_k_pred - l_i_true) == 1

def load_element(
    element: str,
    data_dir: str = config.DATA_DIR,
    density_dir: str = config.DENSITY_DIR,
    require_density: bool = config.USE_DENSITY,
) -> pd.DataFrame:
    """
    Loads element CSV, applies automated_uncertainty_drops, and attaches density features
    from data/density_features/density_{element}.csv (must be generated after same cleaning).

    @param        element : string

                 data_dir : KWARG, str

              density_dir : KWARG, str

          require_density : KWARG, boolean

    @return            df : pandas.DataFrame

    @exception  Assertion : Returned on generation of empty frame.

             FileNotFound : Raised when a specified file does not exist

    @note                 : SControls are found in config.py
    """

    df = pd.read_csv(os.path.join(data_dir, f"{element}.csv"))
    df = automated_uncertainty_drops(df)

    # Stable row_id for alignment
    df = df.reset_index(drop=True)
    df["row_id"] = np.arange(len(df), dtype=np.int64)
    df = df.set_index("row_id")
    density_path = os.path.join(density_dir, f"density_{element}.csv")
    if not os.path.exists(density_path):
        if require_density:
            raise FileNotFoundError(
                f"Missing density file for {element}. Expected: {density_path}. "
                f"Run preprocess_density.py first."
            )
        return df

    dfd = pd.read_csv(density_path)

    # If you ever change columns, handle both cases:
    # - old: line_index
    # - new: row_id
    if "row_id" in dfd.columns:
        dfd = dfd.set_index("row_id")
    elif "line_index" in dfd.columns:
        dfd = dfd.set_index("line_index")
    else:
        # fallback: assume order-aligned
        dfd = dfd.reset_index(drop=True)
        dfd.index = df.index

    # Join preserves df index and aligns by row_id
    df = df.join(dfd[["local_density", "density_regime"]], how="left")

    if require_density:
        # Strong check: after join, ensure density exists for all rows
        if df["local_density"].isna().any():
            raise AssertionError(
                f"Density join produced NaNs for {element}. "
                f"Regenerate density_{element}.csv using preprocess_density.py AFTER cleaning."
            )

    # Enforce types
    df["density_regime"] = df["density_regime"].astype("Int64")

    return df

def automated_uncertainty_drops(df):
    """
    Existence-proof: recover (n_i, n_k).

    @param        df : pandas.DataFrame

    @return       df : pandas.DataFrame

    @exception    na : na

    @note            : Controls are found in config.py
    """

    print(f'Initial shape: {df.shape}')
    df = df.drop(config.INITIAL_DROP, axis='columns')
    df = df[df[config.MEASUREMENT_TARGET] != '']
    #print(f'Initial shape: {df.shape}')
    if config.MEASUREMENT_TARGET == 'obs_wl_air(nm)':
        uncertainty_type = 'unc_obs_wl'
    else:
        uncertainty_type = 'wl_ritz_unc'
    df['maximum_wl'] = df[config.MEASUREMENT_TARGET] + df[uncertainty_type]
    df['minimum_wl'] = df[config.MEASUREMENT_TARGET] - df[uncertainty_type]
    df = df[df['maximum_wl'] > 0]
    df['n_delta'] = df['n_k'] - df['n_i']
    df['l_delta'] = df['l_k'] - df['l_i']

    df["is_transition"] = (df["n_delta"] != 0) & (df["l_delta"] != 0)
    df_geom = df[df["is_transition"]].copy()

    wl_min = df_geom["minimum_wl"].to_numpy()
    wl_max = df_geom["maximum_wl"].to_numpy()
    wl_ctr = df_geom[config.MEASUREMENT_TARGET].to_numpy()

    order = wl_ctr.argsort()

    wl_min = wl_min[order]
    wl_max = wl_max[order]
    df_geom = df_geom.iloc[order].reset_index(drop=True)

    groups = []
    current_group = [0]
    current_max = wl_max[0]

    for i in range(1, len(wl_min)):
        if wl_min[i] <= current_max:
            current_group.append(i)
            current_max = max(current_max, wl_max[i])
        else:
            groups.append(current_group)
            current_group = [i]
            current_max = wl_max[i]

    groups.append(current_group)

    df_geom["overlap_group"] = -1
    df_geom["ambiguous"] = False
    df_geom["quantum_conflict"] = False

    for gid, group in enumerate(groups):
        df_geom.loc[group, "overlap_group"] = gid

    for group in groups:
        sub = df_geom.loc[group]

        # multiple isotopes inside one uncertainty envelope
        if sub["element"].nunique() > 1:
            df_geom.loc[group, "ambiguous"] = True

        # different quantum structure inside same envelope
        if (
            sub["n_i"].nunique() > 1 or
            sub["l_i"].nunique() > 1 or
            sub["n_k"].nunique() > 1 or
            sub["l_k"].nunique() > 1
        ):
            df_geom.loc[group, "quantum_conflict"] = True

    df = df.merge(
        df_geom[["overlap_group", "ambiguous", "quantum_conflict"]],
        left_index=True,
        right_index=True,
        how="left"
    )
    return df

def build_train_test_split(
    df,
    feature_cols,
    target_cols,
    test_size=config.TEST_RATIO,
    random_state=config.SEED,
    scale_X=True
):
    """
    Builds physics-safe train/test splits.

    @param           df : pandas.DataFrame    # Fully annotated DataFrame (after uncertainty grouping)

           feature_cols : list[str]     # Columns used as NN inputs

            target_cols : list[str] or str    # Target column(s). Can be single or multiple

              test_size : KWARG, float

           random_state : KWARG, int

                scale_X : bool    # Whether to standardize inputs.

    @return     X_train : np.ndarray

                 X_test : np.ndarray

                y_train : dict[str, np.ndarray] or np.ndarray

                 y_test : dict[str, np.ndarray] or np.ndarray

                 scaler : StandardScaler or None

    @exception    Value : na

    @note               : Controls are found in config.py
    """

    # --- 1. enforce ML-safe subset ---
    ml_df = df[
        (df["is_transition"] == True) &
        (df["ambiguous"].infer_objects(copy=False).fillna(False) == False) &
        (df["quantum_conflict"].infer_objects(copy=False).fillna(False) == False)
        ].copy()

    if ml_df.empty:
        raise ValueError("No ML-safe rows available after filtering.")

    # --- 2. build X ---
    X = ml_df[feature_cols].to_numpy(dtype=float)

    # --- 3. build y ---
    if isinstance(target_cols, str):
        y = ml_df[target_cols].to_numpy()
    else:
        y = {
            col: ml_df[col].to_numpy()
            for col in target_cols
        }

    # --- 4. train/test split ---
    # --- 4. train/test split (index-safe) ---
    pos_idx = np.arange(len(ml_df))
    df_idx = ml_df.index.to_numpy()

    train_pos, test_pos = train_test_split(
        pos_idx,
        test_size=test_size,
        random_state=random_state,
        shuffle=True
    )

    X_train = X[train_pos]
    X_test = X[test_pos]

    if isinstance(y, dict):
        y_train = {k: v[train_pos] for k, v in y.items()}
        y_test = {k: v[test_pos] for k, v in y.items()}
    else:
        y_train = y[train_pos]
        y_test = y[test_pos]

    # --- 5. scale inputs ---
    scaler = None
    if scale_X:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    test_df_idx = df_idx[test_pos]

    return X_train, X_test, y_train, y_test, scaler, test_df_idx

def decode(arr_idx, inv_map):
    """
    Inverts numpy array mapping.

    @param     arr_idx : size

              inv_map : numpy array

    @return   np.array : numpy array

    @exception      na : na

    @note           na : na
    """

    return np.array([inv_map[int(i)] for i in arr_idx], dtype=int)

def compute_metrics(y_true, y_pred):
    """
    Returns accuracy and balanced accuracy.

    @param      y_true : numpy array

                y_pred : numpy array

    @return         na : keyword dictionary

    @exception      na : na

    @note           na : na
    """

    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
    }

def masked_metrics(y_true, y_pred, mask):
    """
    Existence-proof: recover (n_i, n_k).

    @param     y_true : numpy array

                y_pred : numpy array

           mask : KWARG, str

    @return         na : keyword dictionary

    @exception      na : na

    @note           na : na
    """

    if mask.sum() == 0:
        return None
    return compute_metrics(y_true[mask], y_pred[mask])

def categorical_focal_loss(gamma=2.0, alpha=0.25, eps=1e-7):
    """
    Existence-proof: recover (n_i, n_k).

    @param       gamma : KWARG, float

                 alpha : KWARG, float

                   eps : KWARG, float

    @return       loss : keyword dictionary

    @exception      na : na

    @note           na : na
    """

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)

        # p_t = probability assigned to the true class
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1)

        # focal factor
        focal_factor = tf.pow(1.0 - p_t, gamma)

        # alpha weighting (scalar alpha; class-wise alpha requires a vector)
        alpha_factor = alpha

        return -alpha_factor * focal_factor * tf.math.log(p_t)
    return loss

def ensure_dir(path: str):
    """
    Validates path, creates path if it does not exist.

    @param     path : string

    @return      na : na

    @exception   na : na

    @note        na : na
    """

    os.makedirs(path, exist_ok=True)

def save_json(obj: dict, path: str):
    """
    Outputs data into a json file

    @param     obj : dictionary

              path : string

    @return     na : na

    @exception  na : na

    @note       na : na
    """

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def encode_target_np(y_train, y_test, col: str):
    """
    Robust encoding for targets that might be Series, ndarray, list.

    @param     y_train : pandas dataframe

                y_test : pandas dataframe

                   col : string

    @return ytr_onehot : array

            yte_onehot : array

         label_encoder : arraylike shape

             n_classes : int

               ytr_raw : numpy array

               yte_raw : numpy array

    @exception      na : na

    @note           na : na
    """

    ytr_raw = np.asarray(y_train[col]).ravel()
    yte_raw = np.asarray(y_test[col]).ravel()

    # Merge safely (fixes your pd.concat crash)
    all_vals = np.concatenate([ytr_raw, yte_raw], axis=0)

    le = LabelEncoder()
    le.fit(all_vals)

    ytr = le.transform(ytr_raw)
    yte = le.transform(yte_raw)

    n_classes = len(le.classes_)
    return (
        to_categorical(ytr, n_classes),
        to_categorical(yte, n_classes),
        le,
        n_classes,
        ytr_raw,
        yte_raw,
    )

def base_feature_cols(use_density: bool):
    """
    Creates array of target columns.

    @param use_density : KWARG, bool

    @return       cols : array

    @exception      na : na

    @note           na : na
    """
    cols = [config.MEASUREMENT_TARGET, "wl_ritz_unc"]
    if use_density:
        cols += ["local_density", "density_regime"]
    return cols

def remap_to_contiguous_keep_shape(y_train_arr, y_test_arr):
    """
    Same as remap_to_contiguous, except y_test is not shrunk.
    Instead, unseen labels become -1 and are masked out later.

    @param     y_train_arr : string

              y_test_arr : KWARG, str

    @return  y_train_idx : numpy array

              y_test_idx : numpy array

               test_mask : result

             inverse_map : numpy array

                 ytr_raw : numpy array

    @exception        na : na

    @note             na : na
    """

    train_labels = np.unique(y_train_arr)

    forward_map = {val: i for i, val in enumerate(sorted(train_labels))}
    inverse_map = {i: val for val, i in forward_map.items()}

    y_train_idx = np.array([forward_map[v] for v in y_train_arr], dtype=int)

    # For test:
    # - map known labels
    # - set unknown labels to -1 (sentinel)
    y_test_idx = np.array([forward_map[v] if v in forward_map else -1 for v in y_test_arr], dtype=int)

    # Mask says which test samples are valid for this head
    test_mask = (y_test_idx != -1)

    return y_train_idx, y_test_idx, test_mask, forward_map, inverse_map

def delta_l_mask(l_i_true, l_k_pred):
    """
    Enforce electric dipole selection rule: delta l = ±1

    @param     l_i_true : numpy array

              l_k_pred : numpy array

    @return         na : boolean

    @exception      na : na

    @note              : Saves: loss + confusion plots + JSON summary.
                         Controls are found in config.py
    """

    return np.abs(l_k_pred - l_i_true) == 1

def build_train_test_split_canon(
    df,
    feature_cols,
    target_cols,
    test_size=config.TEST_RATIO,
    random_state=config.SEED,
    scale_X=True,
):
    """
    Builds physics-safe train/test splits without index data.

    @param           df : pandas.DataFrame    # Fully annotated DataFrame (after uncertainty grouping)

           feature_cols : list[str]     # Columns used as NN inputs

            target_cols : list[str] or str    # Target column(s). Can be single or multiple

              test_size : KWARG, float

           random_state : KWARG, int

                scale_X : bool    # Whether to standardize inputs.

    @return     X_train : np.ndarray

                 X_test : np.ndarray

                y_train : dict[str, np.ndarray] or np.ndarray

                 y_test : dict[str, np.ndarray] or np.ndarray

                 scaler : StandardScaler or None

    @exception    Value : na

    @note               : Controls are found in config.py
    """

    # ------------------------------------------------------------------
    # 1. Make a defensive copy
    # ------------------------------------------------------------------
    # We do this so nothing upstream is mutated accidentally.
    ml_df = df.copy()

    if ml_df.empty:
        raise ValueError("No ML-safe rows available after filtering.")

    # ------------------------------------------------------------------
    # 2. Build feature matrix X
    # ------------------------------------------------------------------
    # X is a plain NumPy array:
    #   shape = (N_samples, N_features)
    #
    # After this point, we stop thinking in terms of DataFrame indices.
    X = ml_df[feature_cols].to_numpy(dtype=float)

    # ------------------------------------------------------------------
    # 3. Build target(s) y
    # ------------------------------------------------------------------
    # Case A: single target → y is a 1D NumPy array
    # Case B: multiple targets → y is a dict of 1D NumPy arrays
    #
    # IMPORTANT:
    #   Every y-array MUST have the same length as X.
    if isinstance(target_cols, str):
        # Single-output case
        y = ml_df[target_cols].to_numpy()
    else:
        # Multi-output case (your canonical n/l heads)
        y = {
            col: ml_df[col].to_numpy()
            for col in target_cols
        }

    # ------------------------------------------------------------------
    # 4. Train / test split (NO indices)
    # ------------------------------------------------------------------
    # Key idea:
    #   We split *data*, not *row numbers*.
    #
    # train_test_split guarantees:
    #   - the SAME random permutation is applied to all inputs
    #   - row alignment between X and y is preserved
    #
    # This is the canonical ML pattern.

    if not isinstance(y, dict):
        # --------------------------------------------------------------
        # Case A: single-output target
        # --------------------------------------------------------------
        #
        # This is the textbook supervised-learning split.
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            shuffle=True,
        )

    else:
        # --------------------------------------------------------------
        # Case B: multi-output target (dict of arrays)
        # --------------------------------------------------------------
        #
        # train_test_split cannot accept a dict directly.
        # So we:
        #
        #   1) Pick ONE representative target array
        #   2) Split X together with that array
        #   3) Rebuild y_train / y_test by splitting ALL targets
        #
        # This works because ALL target arrays are row-aligned.

        # Pick a deterministic representative target
        first_key = next(iter(y))

        # Split X and the representative target
        X_train, X_test, y_ref_train, y_ref_test = train_test_split(
            X,
            y[first_key],
            test_size=test_size,
            random_state=random_state,
            shuffle=True,
        )

        # Now rebuild the full target dicts
        #
        # IMPORTANT:
        #   We do NOT recompute indices.
        #   We simply re-run train_test_split on each target
        #   using the SAME parameters.
        #
        # This preserves row alignment because:
        #   - shuffle=True
        #   - random_state is fixed
        #   - input arrays all had identical ordering
        y_train = {}
        y_test = {}

        for key, arr in y.items():
            y_train[key], y_test[key] = train_test_split(
                arr,
                test_size=test_size,
                random_state=random_state,
                shuffle=True,
            )

    # ------------------------------------------------------------------
    # 5. Optional feature scaling
    # ------------------------------------------------------------------
    # Scaling is fit ONLY on the training set.
    # The test set is transformed using the same scaler.
    #
    # This avoids data leakage.
    scaler = None
    if scale_X:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    # ------------------------------------------------------------------
    # 6. Return everything needed downstream
    # ------------------------------------------------------------------
    return X_train, X_test, y_train, y_test, scaler
