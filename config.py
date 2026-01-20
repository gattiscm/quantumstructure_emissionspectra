# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Configuration script to be used throughout the
#          spectral analysis pipeline.
# ######################################################################


######################################
# SECTIONS TO BE RUN
######################################

DATA_PREPROCESSING = True
PLANCK = True
MOSLEY = True
NIST_NN = True
CANON_QUANTUM_NN = True

######################################
# EXPERIMENT SETTINGS
######################################

SETTING = 'element'  # 'element' or 'full'
MINIMUM_WAVELENGTH_UNCERTAINTY = 0.001
SIGNIFICANCE_LEVEL = 3
MAXIMUM_NM_UNCERTAINTY = 0.025
GOAL_NM_UNCERTAINTY = 0.001

PERIODIC_TABLE = ['H','He','Li','Be','B','C','N','O','F','Ne','Na','Mg','Al','Si','P',
                  'S','Cl','Ar','K','Ca','Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu',
                  'Zn','Ga','Ge','As','Se','Br','Kr','Rb','Sr','Y','Zr','Nb','Mo','Tc',
                  'Ru','Rh','Pd','Ag','Cd','In','Sn','Sb','Te','I','Xe','Cs','Ba','La',
                  'Ce','Pr','Nd','Pm','Sm','Eu','Gd','Tb','Dy','Ho','Er','Tm','Yb','Lu',
                  'Hf','Ta','W','Re','Os','Ir','Pt','Au','Hg','Tl','Pb','Bi','Po','At',
                  'Rn','Fr','Ra','Ac','Th','Pa','U']
#ELEMENTS = PERIODIC_TABLE
ELEMENTS = ['H']
#ELEMENTS = ['H','He','Li','Be','B','C','Ne','Sc','Ti','V','Cr','Mn','Fe','Co','Cu','W','Hg','Th']                    # Use elemental symbols, name, or atomic number

######################################
# GENERAL SETTINGS
######################################

ANNOTATION_TYPE = 'name'  # 'name' or 'symbol'
SHOW_PLOTS = False # True or False
VERBOSE = True
PRINT_INDIVIDUAL_SUMMARY = True
FILENAME = 'elemental_data.csv'
DATA_DIR = 'data'
RESULTS_DIR = 'results'
FIGURES_DIR = 'figures'
DENSITY_DIR = 'data/density_features'

######################################
# DATA PROCESSING SETTINGS
######################################

MEASUREMENT_TARGET = 'wl_use'
INITIAL_DROP = ['A','intens','Aki_s','E1_orbital_allowed','E1_J_allowed','spin_forbidden']

FIELDS = ['element','A','symbol','obs_wl_air(nm)','unc_obs_wl','ritz_wl_air(nm)',
                   'unc_ritz_wl','Ei_eV','Ek_eV','intens','Aki_s','conf_i','conf_k','term_i',
                   'term_k','J_i','J_k','n_i','l_i','parity_i','n_k','l_k','parity_k','delta_l',
                   'S_i','S_k','delta_S','E1_orbital_allowed','E1_J_allowed','spin_forbidden']

MANDITORY_DROP = ['element','A','symbol','obs_wl_air(nm)','unc_obs_wl','ritz_wl_air(nm)',
                   'unc_ritz_wl','Ei_eV','Ek_eV','intens','Aki_s','conf_i','conf_k','term_i',
                   'term_k','J_i','J_k','n_i','l_i','parity_i','n_k','l_k','parity_k','delta_l',
                   'S_i','S_k','delta_S','E1_orbital_allowed','E1_J_allowed','spin_forbidden']

######################################
# DATA PROCESSING SETTINGS
######################################

VERBOSE_DATA = True
VERBOSE_SHAPE = True
VERBOSE_FRAMES = True
USE_DENSITY = True

######################################
# PLANCK RECONSTRUCTION SETTINGS
######################################

COMPARE_TO_h = True

######################################
# MOSLEY RECONSTRUCTION SETTINGS
######################################

CLASSIC_MOSELEY = True
SCALING_MOSELEY = True
NEGATIVE_RESULT = True
H_ONLY = True

######################################
# NN SETTINGS
######################################

N_ONLY_MODEL = True
L_ONLY_MODEL = True
COMBINED_MODEL = True
TEST_RATIO = 0.2
EPOCHS = 30
BATCH_SIZE = 32
SEED = 42
DENSITY_BINS = 5          # for density_regime
DENSITY_KNN_K = 15        # if using kNN density
DENSITY_WINDOW = None     # optional spectral windowing

######################################
# Warning Silences
######################################

SILENCE_ALL = False
SILENCE_TENSORFLOW = True
SILENCE_PANDAS = True
SILENCE_SKLEARN = True


# -----------------------------
# Physical Constants (SI Units)
# -----------------------------
VACUUM_PERMITTIVITY = 8.8541878128e-12      # F/m
PLANCK_CONSTANT = 6.62607015e-34            # J·s
ELECTRON_MASS_KG = 9.1093837015e-31
PROTON_MASS_KG  = 1.67262192369e-27
NEUTRON_MASS_KG = 1.67492749804e-27
ELEMENTARY_CHARGE = 1.602176634e-19         # Coulombs
SPEED_OF_LIGHT = 299792458                  # m/s

# ----------------------------------------
# High-energy equivalents (electron volts)
# ----------------------------------------
ELECTRON_MASS_EV = 510998.95                # eV/c²
PROTON_MASS_EV  = 938272088.16              # eV/c²
NEUTRON_MASS_EV = 939565420.52              # eV/c²
PLANCK_CONSTANT_EV = PLANCK_CONSTANT / ELEMENTARY_CHARGE   # eV·s
RYDBERG_CONSTANT = 1.0973731568e7  # m^-1
MAXIMUM_PRINCIPAL_QUANTUM_NUMBER = 24 # Recommended for Atomic number : number :: 1:2, 2:3, 10:5, 78:7 , 92:9 , 118+:10
