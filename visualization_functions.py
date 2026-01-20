# ######################################################################
# Author: Cameron M. Gattis
# Created: 2026-01-18
# Updated: New.
# Purpose: Functions container used in generating nerual network
#          statistical visualizations.
# ######################################################################

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

def _plot_loss(history, outpath, title, show_plots=False):
    """
    Plot training (and validation, if present) loss vs epoch.

    @param    history : keras.callbacks.History

              outpath : str

                title : str

            show_plots : KWARG, bool

    @return       dens : float

    @exception      na : na

    @note              : na
    """

    plt.figure()

    plt.plot(history.history["loss"], label="Training loss")

    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="Validation loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath, dpi=300)

    if show_plots:
        plt.show()

    plt.close()

def _plot_confusions(true_dict, pred_dict, outpath, title, show_plots=False):
    """
    Plot confusion matrices for multiple prediction targets.

    @param    true_dict : dict[str, array]

              pred_dict : dict[str, array]

                outpath : str

                 title : str

            show_plots : KWARG, bool

    @return       dens : float

    @exception      na : na

    @note              : na
    """

    keys = list(true_dict.keys())
    n = len(keys)

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, key in zip(axes, keys):
        y_true = true_dict[key]
        y_pred = pred_dict[key]

        cm = confusion_matrix(y_true, y_pred)

        im = ax.imshow(cm, interpolation="nearest")
        ax.set_title(key)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath, dpi=300)

    if show_plots:
        plt.show()

    plt.close()
