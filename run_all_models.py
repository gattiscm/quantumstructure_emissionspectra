# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Sub-driver specific to models. Acts as the main driver for
#          nerual network models.
# ######################################################################


import os
import warnings

# Silence TensorFlow info logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Silence Pandas FutureWarnings
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module="pandas"
)

# Optional: silence sklearn user warnings
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="sklearn"
)
warnings.filterwarnings("ignore", category=FutureWarning)


import config
from preprocess_density import run_density_all
from models import run_n_model, run_l_model, run_combined_model, run_canon_model_refactored


def main(array_of_elements):
    """
    This function is the sub-application driver.

    @param array_of_elements : array

    @return               na : na

    @exception             e : flags via output window and continues

    @note                    : Controls are found in config.py
    """
    if config.USE_DENSITY:
        run_density_all(elements=config.ELEMENTS, window=5)

    summaries = []

    for element in array_of_elements:
        try:
            density = config.USE_DENSITY
            if element == 'all':
                density = False
            print(f"\n=== Running element: {element} ===")

            if config.N_ONLY_MODEL == True:
                try:
                    print(f" → Mode: n_only")
                    summaries.append(
                        run_n_model(
                            element,
                            epochs=config.EPOCHS,
                            batch_size=config.BATCH_SIZE,
                            random_state=config.SEED,
                            show_plots=False,
                            use_density=density,
                        )
                    )
                except Exception as e:
                    print(f"[SKIPPED] {element}: {e}")

                if config.L_ONLY_MODEL == True:
                    print(f" → Mode: l_only")
                    try:
                        summaries.append(
                            run_l_model(
                                element,
                                epochs=config.EPOCHS,
                                batch_size=config.BATCH_SIZE,
                                random_state=config.SEED,
                                show_plots=False,
                                use_density=density,
                            )
                        )
                    except Exception as e:
                        print(f"[SKIPPED] {element}: {e}")

                if config.COMBINED_MODEL == True:
                    print(f" → Mode: combined")
                    try:
                        summaries.append(
                            run_combined_model(
                                element,
                                epochs=config.EPOCHS,
                                batch_size=config.BATCH_SIZE,
                                random_state=config.SEED,
                                show_plots=False,
                                use_density=density,
                            )
                        )
                    except Exception as e:
                        print(f"[SKIPPED] combined {element}: {e}")

                if config.CANON_QUANTUM_NN == True:
                    print(f" → Mode: canon")
                    try:
                        summaries.append(
                            run_canon_model_refactored(
                                element,
                                epochs=config.EPOCHS,
                                batch_size=config.BATCH_SIZE,
                                random_state=config.SEED,
                                use_density=density,
                            )
                        )
                    except Exception as e:
                        print(f"[SKIPPED] canon {element}: {e}")
        except Exception as e:
            print(f"[SKIPPED] {element}: {e}")
    try:
        print("\nDone. Summaries:", len(summaries))
    except:
        pass

if __name__ == "__main__":
    main()
