# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Functions container used in data preprocessing.
# ######################################################################

import csv
import numpy as np
import pandas as pd
import os
import re
from sklearn.neighbors import KernelDensity

import config
from config import DATA_DIR, RESULTS_DIR, FIGURES_DIR

HC_EV_NM = 1239.841984  # CODATA hc in eV·nm
L_MAP = {'s':0, 'p':1, 'd':2, 'f':3, 'g':4}
TERM_L_MAP = {'S':0,'P':1,'D':2,'F':3,'G':4,'H':5,'I':6}

ACTIVE_ORB_RE = re.compile(r'(\d+)([spdfg])$')
TERM_RE = re.compile(r'(\d+)([SPDFGHI])(\*)?')

# load once at module level
ELEMENTS = pd.read_csv("periodic_table.csv")
# columns: Z, symbol, name

def assign_regime(x):
    """
    Returns quantile of x.

    @param           x : float

    @return         na : int

    @exception      na : na

    @note           na : na
    """
    if x < q1:
        return 0
    elif x < q2:
        return 1
    else:
        return 2

def ensure_directories():
    """
    Ensures directories exist, creates directories if they do not exist.

    @param        na : na

    @return       na : na

    @exception    na : na

    @note         na : na
    """
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
    if not os.path.exists(FIGURES_DIR):
        os.makedirs(FIGURES_DIR)

def resolve_element(elem):
    """
    Looks up reference data with external periodic table csv.

    @param        elem : int or string

    @return         na : dictionary

    @exception    Type : flags invalid input type

    @note           na : na
    """

    if elem == "all":
        return pd.read_csv("data/all.csv")

    if isinstance(elem, int):
        row = ELEMENTS.loc[ELEMENTS["Z"] == elem].iloc[0]

    elif isinstance(elem, str):
        e = elem.strip().lower()
        row = ELEMENTS.loc[
            (ELEMENTS["symbol"].str.lower() == e) |
            (ELEMENTS["name"].str.lower() == e)
        ].iloc[0]

    else:
        raise TypeError(f"Unsupported element identifier: {elem}")

    return {
        "Z": int(row["Z"]),
        "symbol": row["symbol"],
        "name": row["name"],
        "key": row[config.ANNOTATION_TYPE],  # or row["symbol"] depending on filenames
    }

def no_preprocess_list():
    """
    Returns an array of strings.

    @param                  na : na

    @return  array_of_elements : array

    @exception              na : na

    @note                      : Controls are found in config.py
    """
    array_of_elements = []
    for element in config.ELEMENTS:
        element_data = resolve_element(element)
        key = element_data['key']
        array_of_elements.append(f'{key}')
    array_of_elements.append('all')
    return array_of_elements

def extract_active_orbital(conf):
    """
    Determines orbital n and l quantum numbers from input.

    @param      conf : string

    @return        n : int

                   l : int

              parity : int

    @exception    na : na

    @note         na : na
    """

    if not conf:
        return None, None, None
    m = ACTIVE_ORB_RE.search(conf.replace('.', ''))
    if not m:
        return None, None, None
    n = int(m.group(1))
    l = L_MAP[m.group(2)]
    parity = l % 2
    return n, l, parity

def extract_term_quantities(term):
    """
    Extract S, L, parity from a term symbol.

    @param         term : string

    @return            S : int

                      L : int

                 parity : int

    @exception    Value : na

    @note               : na
    """

    # --- CRITICAL GUARD ---
    if not term or not isinstance(term, str):
        return None, None, None

    m = TERM_RE.match(term)
    if not m:
        return None, None, None

    mult = int(m.group(1))
    S = (mult - 1) / 2
    L = TERM_L_MAP[m.group(2)]
    parity = 1 if m.group(3) else 0

    return S, L, parity

def raw_strip(x):
    """
    Removes characters from input string.

    @param       x : string

    @return     na : string

    @exception  na : na

    @note          : na
    """

    if x is None:
        return None
    return str(x).replace('="', '').replace('"', '').strip()

def clean_numeric(x):
    """
    Converts input to float.

    @param       x : string

    @return      na : float

    @exception  na : na

    @note          : na
    """

    x = raw_strip(x)
    try:
        return float(x)
    except (TypeError, ValueError):
        return None

def clean_text(x):
    """
    Removes characters from input string.

    @param       x : string

    @retur       s : string

    @exception  na : na

    @note          : na
    """

    if x is None:
        return None
    s = raw_strip(x)
    return s if s else None

def air_to_vacuum(lambda_air_nm):
    """
    Converts air wavelength to vacuum wavelength.

    @param  lambda_air_nm : float

    @return            na : float

    @exception         na : na

    @note                 : na
    """
    λ = lambda_air_nm
    σ2 = (1 / (λ / 1000)**2)  # convert nm → microns for formula

    n = 1 + 1e-8 * (
        8342.13 +
        2406030 / (130 - σ2) +
        15997 / (38.9 - σ2)
    )

    return λ * n

def clean_J(x):
    """
    Normalize J-values from NIST-ish formats into float or NaNs.

    @param      x : np.ndarray

    @return     s : np.ndarray

    @exception  na : na

    @note          : na
    """

    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan

    s = str(x).strip()

    if s == "" or s.lower() in {"nan", "none", "null", "-", "—"}:
        return np.nan

    # remove common wrappers
    s = s.replace("J=", "").replace("j=", "").strip()
    s = s.replace(" ", "")

    # handle fractions like 3/2
    if "/" in s:
        parts = s.split("/")
        if len(parts) == 2:
            try:
                num = float(parts[0])
                den = float(parts[1])
                if den == 0:
                    return np.nan
                return num / den
            except ValueError:
                return np.nan
        return np.nan

    # plain float
    try:
        return float(s)
    except ValueError:
        return np.nan

def clean_term(term):
    """
    Standardizes spectroscopic term symbols. Returns NaN for invalid/non-term entries.
    Valid examples: 3P, 4D*, 2F, 5G*, 1S

    @param      term : pandas.DataFrame

    @return        t : string

    @exception    na : na

    @note            : na
    """

    if pd.isna(term):
        return np.nan

    t = str(term).strip().replace('"','').replace("=","")

    if t == "":
        return np.nan

    # Remove leading multiplet labels: a 4G → 4G
    parts = t.split()
    if len(parts) == 2:
        t = parts[1]

    # Remove stray characters
    t = re.sub(r'[^0-9A-Za-z\*]', '', t)

    # VALID TERM PATTERN:
    # (2S+1)(L)(optional parity *)
    pattern = r'^[1-9][0-9]*[SPDFGHIKLMNQ][\*]?$'

    if re.match(pattern, t):
        return t

    # Invalid term → NaN
    return np.nan

def parse_orbital(token):
    """
    Parses tokens like '3p4' or '5d'

    @param   token : string

    @return     na : dictionary

    @exception  na : na

    @note          : na
    """

    m = re.fullmatch(r'(\d+)([spdfg])(\d*)', token)
    if not m:
        return None

    n = int(m.group(1))
    l_letter = m.group(2)
    count = int(m.group(3)) if m.group(3) else 1

    return {
        "type": "orbital",
        "n": n,
        "l": L_MAP[l_letter],
        "l_letter": l_letter,
        "count": count,
        "parity": "odd" if L_MAP[l_letter] % 2 else "even"
    }



def clean_raw_nist_csv(
    input_file=config.FILENAME,
    output_file=f"{DATA_DIR}/all.csv"
):
    """
    Data cleaning for program readability and consistently.

    @param  input_file: KWARG, string

       =  output_file : KWARG, string

    @return        na : na

    @exception     na : na

    @note             : Controls are found in config.py
    """

    cleaned_rows = []

    with open(input_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            clean = {}

            # -------------------------------
            # Element / isotope
            # -------------------------------
            element = row.get("element", "").strip()
            clean["element"] = element

            m = re.match(r"(\d+)", element)
            clean["A"] = int(m.group(1)) if m else None

            symbol = re.sub(r"\d+", "", element)
            clean["symbol"] = "H" if symbol in {"D", "T"} else symbol

            # -------------------------------
            # Wavelengths
            # -------------------------------
            for col in ["obs_wl_air(nm)", "unc_obs_wl",
                        "ritz_wl_air(nm)", "unc_ritz_wl"]:
                clean[col] = clean_numeric(row.get(col))

            # -------------------------------
            # Energies
            # -------------------------------
            clean["Ei_eV"] = clean_numeric(row.get("Ei(eV)"))
            clean["Ek_eV"] = clean_numeric(row.get("Ek(eV)"))

            # -------------------------------
            # Intensity & A
            # -------------------------------
            clean["intens"] = clean_numeric(row.get("intens"))
            clean["Aki_s"]  = clean_numeric(row.get("Aki(s^-1)"))

            # -------------------------------
            # Config + term (raw)
            # -------------------------------
            clean["conf_i"] = clean_text(row.get("conf_i"))
            clean["conf_k"] = clean_text(row.get("conf_k"))
            clean["term_i"] = clean_term(row.get("term_i"))
            clean["term_k"] = clean_term(row.get("term_k"))

            # -------------------------------
            # J values
            # -------------------------------
            Ji = clean_J(raw_strip(row.get("J_i")))
            Jk = clean_J(raw_strip(row.get("J_k")))
            clean["J_i"] = Ji
            clean["J_k"] = Jk

            # -------------------------------
            # ACTIVE ORBITAL EXTRACTION
            # -------------------------------
            ni, li, pi = extract_active_orbital(clean["conf_i"])
            nk, lk, pk = extract_active_orbital(clean["conf_k"])

            clean["n_i"] = ni
            clean["l_i"] = li
            clean["parity_i"] = pi

            clean["n_k"] = nk
            clean["l_k"] = lk
            clean["parity_k"] = pk

            clean["delta_l"] = None if li is None or lk is None else abs(lk - li)

            # -------------------------------
            # TERM QUANTITIES
            # -------------------------------
            Si, Li, term_pi = extract_term_quantities(clean["term_i"])
            Sk, Lk, term_pk = extract_term_quantities(clean["term_k"])

            clean["S_i"] = Si
            clean["S_k"] = Sk
            clean["delta_S"] = None if Si is None or Sk is None else (Si != Sk)

            # -------------------------------
            # SELECTION RULE FLAGS
            # -------------------------------
            clean["E1_orbital_allowed"] = (
                clean["delta_l"] == 1 and
                pi is not None and
                pk is not None and
                pi != pk
            )

            clean["E1_J_allowed"] = (
                Ji is not None and
                Jk is not None and
                abs(Jk - Ji) in (0, 1) and
                not (Ji == 0 and Jk == 0)
            )

            clean["spin_forbidden"] = (
                Si is not None and
                Sk is not None and
                Si != Sk
            )

            cleaned_rows.append(clean)

    # -------------------------------
    # Write output
    # -------------------------------
    fieldnames = cleaned_rows[0].keys()

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned_rows)

    print(f"[✓] Cleaned + enriched CSV → {output_file}")

def generate_density_features(
    cleaned_csv=f"{DATA_DIR}/all.csv",
    output_csv=f"{DATA_DIR}/density_features.csv",
    bandwidth=0.02,
    min_points=100
):
    """
    Generates density-based spectral features from all.csv.

    @param  cleaned_csv: KWARG, string

            output_csv : KWARG, string

             bandwidth : KWARG, float

            min_points : KWARG, int

    @return         na : na

    @exception     Key : Raised lack of wavelength data

                 Value : Raised on insufficient data

    @note              : Controls are found in config.py
    """

    # -------------------------------
    # Load cleaned data
    # -------------------------------
    df = pd.read_csv(cleaned_csv)

    # -------------------------------
    # Choose wavelength source
    # -------------------------------
    # -------------------------------
    # Choose wavelength source (cleaned schema)
    # -------------------------------
    if "wl_use" in df.columns:
        wl = df["wl_use"].copy()
    elif "wl_ritz" in df.columns and "wl_obs" in df.columns:
        wl = df["wl_ritz"].fillna(df["wl_obs"])
    else:
        raise KeyError(
            "No usable wavelength columns found. "
            "Expected wl_use or (wl_ritz, wl_obs)."
        )

    # Drop rows without wavelength
    mask = wl.notna()
    df = df.loc[mask].reset_index(drop=True)
    wl = wl.loc[mask].values

    # -------------------------------
    # Photon energy (eV)
    # -------------------------------
    E = HC_EV_NM / wl
    df["E_photon_eV"] = E

    # -------------------------------
    # Guard: too little data
    # -------------------------------
    if len(E) < min_points:
        raise ValueError(
            f"Not enough lines for density estimation ({len(E)} < {min_points})"
        )

    # -------------------------------
    # KDE density estimation
    # -------------------------------
    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth)
    kde.fit(E.reshape(-1, 1))

    log_density = kde.score_samples(E.reshape(-1, 1))
    density = np.exp(log_density)

    df["local_density"] = density

    # -------------------------------
    # Density regimes (quantile-based)
    # -------------------------------
    # 0 = low density, 1 = mid, 2 = high
    q1, q2 = np.quantile(density, [0.33, 0.66])

    df["density_regime"] = df["local_density"].apply(assign_regime)

    # -------------------------------
    # Output minimal, clean feature set
    # -------------------------------
    out = pd.DataFrame({
        "line_index": df.index,
        "E_photon_eV": df["E_photon_eV"],
        "local_density": df["local_density"],
        "density_regime": df["density_regime"]
    })

    out.to_csv(output_csv, index=False)
    print(f"[✓] Density features written → {output_csv}")

def extract_canonical_nl(conf):
    """
    Extracts a single canonical (n, l) pair for ML use.

    @param      conf : string

    @return        n : int

                   l : int

          valid_flag : boolean

    @exception    na : na

    @note            : na
    """

    if not conf or not isinstance(conf, str):
        return None, None, False

    tokens = conf.replace('.', ' ').split()
    orbitals = []

    for tok in tokens:
        parsed = parse_orbital(tok)
        if parsed:
            orbitals.append(parsed)

    candidates = [o for o in orbitals if o["count"] == 1]

    if not candidates:
        return None, None, False

    active = max(candidates, key=lambda o: o["n"])
    return active["n"], active["l"], True

def append_canonical_nl_columns(
    input_csv,
    output_csv=None
):
    """
    Appends canonical (n, l) columns to an existing CSV, existing columns are preserved.

    @param input_csv : string

          output_csv : KWARG, string

    @return       na : na

    @exception    na : na

    @note            : na
    """

    df = pd.read_csv(input_csv)

    # Guard: already present
    if "n_i_canon" in df.columns:
        print(f"[i] Canonical n,l already present in {input_csv}")
        return

    ni, li, vi = [], [], []
    nk, lk, vk = [], [], []

    for _, row in df.iterrows():
        n_i, l_i, v_i = extract_canonical_nl(row.get("conf_i"))
        n_k, l_k, v_k = extract_canonical_nl(row.get("conf_k"))

        ni.append(n_i)
        li.append(l_i)
        vi.append(v_i)

        nk.append(n_k)
        lk.append(l_k)
        vk.append(v_k)

    df["n_i_canon"] = ni
    df["l_i_canon"] = li
    df["nl_i_canon_valid"] = vi

    df["n_k_canon"] = nk
    df["l_k_canon"] = lk
    df["nl_k_canon_valid"] = vk

    if output_csv is None:
        output_csv = input_csv

    df.to_csv(output_csv, index=False)
    print(f"[✓] Canonical n,l columns appended → {output_csv}")
