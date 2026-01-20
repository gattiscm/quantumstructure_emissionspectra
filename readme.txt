README.txt
==========

Information Retention and Loss in Atomic Emission Spectra
Empirical Assessment of Quantum-State Recoverability

Author: Cameron Gattis (Independent Researcher)


----------------------------------------------------------------
PROJECT OVERVIEW
----------------------------------------------------------------

This repository contains the full analysis and modeling code used in the study:

“Information Retention and Loss in Atomic Emission Spectra:
An Empirical Assessment of Quantum-State Recoverability”

The project investigates which atomic quantum state variables are recoverable
from emission spectra alone, using a combination of analytic regression tests
and constrained neural network diagnostics applied to the NIST Atomic Spectra Database.

The goals of this work are:

- Test the invertibility of canonical relations (Planck–Einstein, Rydberg, Moseley scaling)
- Quantify degeneracy and information compression under radiative projection
- Use neural networks as diagnostic probes of latent recoverable structure
- Identify which quantum numbers (n, l, etc.) remain partially inferable from spectra

This repository supports all figures, tables, and numerical results reported in the manuscript.


----------------------------------------------------------------
REPOSITORY STRUCTURE
----------------------------------------------------------------

Core drivers and configuration:

  main.py                      - Entry point for running analyses
  run_all_models.py            - Batch execution across elements and model modes
  config.py                    - Global configuration and experiment flags


Physics reconstruction modules:

  planck_reconstruction.py    - Planck–Einstein linear reconstruction tests
  mosleys_reconstruction.py   - Moseley scaling and collapse diagnostics


Data preprocessing and feature generation:

  data_processing.py          - Spectral table cleaning and filtering
  data_functions.py           - Shared data utilities and helpers
  preprocess_density.py       - Local spectral density feature generation
  build_density_features.py   - Batch density feature construction


Neural modeling:

  models.py                   - Neural network architectures
  nn_functions.py             - Training, evaluation, and diagnostics


Visualization:

  visualization_functions.py - Plotting and figure generation


Reference data:

  periodic_table.csv          - Atomic reference table (small, versioned)
  isotope_data.csv            - Atomic reference table (small, versioned)


NIST datasets (not versioned):

  elemental_data.csv          - Raw NIST spectral table (download separately)


Project metadata:

  requirements.txt            - Python dependency list
  readme.txt                  - Project documentation
  .gitignore                  - Version control exclusions

elemental_data.csv is omitted from version control due to size and can be
downloaded from the NIST Atomic Spectra Database or regenerated using the
preprocessing scripts in this repository.

----------------------------------------------------------------
INSTALLATION
----------------------------------------------------------------

It is recommended to run this project in a dedicated virtual environment.

Create environment:

  python -m venv venv

Activate:

  Windows:
      venv\Scripts\activate

  Linux / macOS:
      source venv/bin/activate

Install dependencies:

  pip install -r requirements.txt


----------------------------------------------------------------
RUNNING THE ANALYSIS
----------------------------------------------------------------

Run the full pipeline:

  python main.py

Element selection, model modes, and feature flags can be configured in:

  config.py
  run_all_models.py

Density features are regenerated automatically when enabled.


----------------------------------------------------------------
DATA SOURCES
----------------------------------------------------------------

Primary dataset:

  NIST Atomic Spectra Database (ASD)
  https://physics.nist.gov/asd

All photon energies, wavelengths, and quantum labels originate from NIST ASD.

No proprietary or restricted datasets are used.


----------------------------------------------------------------
REPRODUCIBILITY
----------------------------------------------------------------

- Random seeds are fixed where applicable
- Preprocessing steps are deterministic
- Generated artifacts (density features, trained models, logs) are excluded
  from version control and can be regenerated

To freeze the exact environment:

  pip freeze > requirements.txt


----------------------------------------------------------------
CITATION
----------------------------------------------------------------

If you use or adapt this code, please cite:

Gattis, C. (2026).
Information Retention and Loss in Atomic Emission Spectra:
An Empirical Assessment of Quantum-State Recoverability.

Preprint / journal link to be added.


----------------------------------------------------------------
LICENSE
----------------------------------------------------------------

This repository is released for academic and research use.
Contact the author for commercial licensing or collaboration.


----------------------------------------------------------------
CONTACT
----------------------------------------------------------------

Cameron Gattis
Independent Researcher
Email: gattiscm@gmail.com
ORCID: 0009-0007-5950-9468
