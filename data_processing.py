# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Sub-driver specific to data processing. Acts as the main
#          driver for data preprocessing requirements.
# ######################################################################

import pandas as pd
import data_functions
import config
from config import DATA_DIR

def process_data():
    """
    This function is the sub-application driver.

    @param     na : na

    @return    na : na

    @exception na : na

    @note         : Controls are found in config.py
    """
    data_functions.ensure_directories()
    # 1.     Initial Dataloading
    # 1.1    Initial Dataloading
    data_functions.clean_raw_nist_csv()

    # 1.2    Load Data frames
    df = pd.read_csv(f'{DATA_DIR}/all.csv')

    array_of_dataframes = []
    array_of_elements = []
    array_of_filenames = []

    for element in config.ELEMENTS:
        element_data = data_functions.resolve_element(element)
        key = element_data['key']
        if config.ANNOTATION_TYPE == 'name':
            symbol = element_data['symbol']
            individual_df = df[df['symbol'] == symbol]
        else:
            individual_df = df[df['symbol'] == key]
        individual_df.to_csv(f'{DATA_DIR}/{key}.csv')
        array_of_dataframes.append(individual_df)
        array_of_filenames.append(f'{DATA_DIR}/{key}.csv')
        array_of_elements.append(f'{key}')

    array_of_dataframes.append(df)
    array_of_elements.append('all')
    array_of_filenames.append(f'{DATA_DIR}/all.csv')

    # 2.     Data cleaning
    # 2.1    Wavelengths
    for i in range(len(array_of_dataframes)):
        df = array_of_dataframes[i]

    # 2.1.1  Wavelength cleaning
        df = df.rename(columns={
            'obs_wl_air(nm)': 'wl_obs',
            'unc_obs_wl': 'wl_obs_unc',
            'ritz_wl_air(nm)': 'wl_ritz',
            'unc_ritz_wl': 'wl_ritz_unc'
        })

    # 2.1.2  Convert to numeric
        for col in ['wl_obs', 'wl_obs_unc', 'wl_ritz', 'wl_ritz_unc']:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace('="','').str.replace('"',''),
                                    errors='coerce')

    # 2.1.3  Remove impossible wavelengths
        df = df[df['wl_obs'] > 0]
        df = df[df['wl_ritz'] > 0]

    # 2.1.4  Drop rows with no usable wavelength
        df = df.dropna(subset=['wl_obs', 'wl_ritz'], how='all')

    # 2.1.5  Vacuum conversions
        df['wl_obs_vac']  = data_functions.air_to_vacuum(df['wl_obs'])
        df['wl_ritz_vac'] = data_functions.air_to_vacuum(df['wl_ritz'])

    # 2.1.6  Choose Ritz → Obs fallback
        df['wl_use'] = df['wl_ritz_vac'].fillna(df['wl_obs_vac'])
        df['wl_m'] = df['wl_use'] * 1e-9

    # 2.1.7  Physics constants
        c = 299792458
        h = 6.62607015e-34

    # 2.1.8  Derived values
        df['nu'] = c / df['wl_m']
        df['E_J'] = h * df['nu']
        df['E_eV'] = df['E_J'] / 1.602176634e-19
        df['delta_m_kg'] = df['E_J'] / (c ** 2)
        df['delta_m_eV'] = df['E_eV'] / (c ** 2 / 1.602176634e-19)

    # 2.1.9  Write back to list
        array_of_dataframes[i] = df

    # 2.2    Terms and J values
    for i in range(len(array_of_dataframes)):
        df = array_of_dataframes[i]

        # Clean term labels
        df['term_i'] = df['term_i'].apply(data_functions.clean_term)
        df['term_k'] = df['term_k'].apply(data_functions.clean_term)

        # Clean J-values (USE clean_J, not clean_term)
        df["J_i"] = df["J_i"].apply(data_functions.clean_J)
        df["J_k"] = df["J_k"].apply(data_functions.clean_J)

        # Write back
        array_of_dataframes[i] = df

    # 2.3 Persist cleaned frames back to disk (CRITICAL)
    for i, fname in enumerate(array_of_filenames):
        array_of_dataframes[i].to_csv(fname, index=False)

    for df in array_of_dataframes:
        if config.VERBOSE_FRAMES == True:
            print("J head:")
            print(df[["J_i","J_k"]].head(10))
            print("\nterm head:")
            print(df[["term_i","term_k"]].head(10))

        print("\nJ_i unique (sample):", pd.Series(df["J_i"].dropna().unique()).head(25).tolist())
        print("J_k unique (sample):", pd.Series(df["J_k"].dropna().unique()).head(25).tolist())
        print("\nterm_i unique (sample):", pd.Series(df["term_i"].dropna().unique()).head(25).tolist())
        print("term_k unique (sample):", pd.Series(df["term_k"].dropna().unique()).head(25).tolist())
        print("\n" + "="*80 + "\n")

        print("Columns:", df.columns.tolist())

    for df in array_of_dataframes:
        nonnull_i = df["J_i"].notna().sum() if "J_i" in df.columns else 0
        nonnull_k = df["J_k"].notna().sum() if "J_k" in df.columns else 0
        print(df, "rows:", len(df), "J_i non-null:", nonnull_i, "J_k non-null:", nonnull_k)

    data_functions.generate_density_features()


    for fname in array_of_filenames:
        data_functions.append_canonical_nl_columns(fname)

    return array_of_elements
