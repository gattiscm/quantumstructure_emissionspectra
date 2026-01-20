# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Main driver script to be used throughout the spectral
#          analysis pipeline.
# ######################################################################

import config
import data_processing
from data_functions import no_preprocess_list
import planck_reconstruction
import mosleys_reconstruction
import run_all_models

if config.DATA_PREPROCESSING == True:
    array_of_elements = data_processing.process_data()

else:
    array_of_elements = no_preprocess_list()

if config.PLANCK == True:
    planck_reconstruction.reconstruction()

if config.MOSLEY == True:
    mosleys_reconstruction.reconstruction()

if config.NIST_NN == True:
    run_all_models.main(array_of_elements)
