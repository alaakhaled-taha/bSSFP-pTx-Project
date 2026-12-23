"""Phantom, field maps, sequence parameters and output folders."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "phantom_fieldmaps.mat"   # made by make_phantom_fieldmaps.m


@lru_cache(maxsize=1)
def load_phantom(path=DATA_FILE):
    """Return maps (images), ROI vectors (one value per pixel) and parameters.

    All maps are cast to float: the file stores FA_map_pTx as uint8, and
    np.deg2rad(uint8) would silently work in float16.
    """
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    p = m["params"]
    mask = m["mask"].astype(bool)
    n = mask.shape[0]
    pitch = float(p.FOV) / (n - 1)          # the grid includes both edges of the FOV
    ph = SimpleNamespace(
        mask=mask, n=n, pitch=pitch,
        TR=float(p.TR), TE=float(p.TE), T1=float(p.T1), T2=float(p.T2), FA=float(p.FA_nom),
        b0={"uniform": m["dB0_uniform"].astype(float), "linear": m["dB0_linear"].astype(float)},
        fa_cp=m["FA_map_CP"].astype(float), fa_ptx=m["FA_map_pTx"].astype(float),
        b1_rel=m["b1_rel"].astype(float),
        x=m["X"].astype(float) * p.FOV / 2, y=m["Y"].astype(float) * p.FOV / 2,   # metres
    )
    ph.xy = np.column_stack((ph.x[mask], ph.y[mask]))
    return ph


def to_image(values, mask):
    """Put ROI values (last axis = pixel) back on the 2D grid; zero outside."""
    values = np.asarray(values)
    image = np.zeros(values.shape[:-1] + mask.shape, dtype=values.dtype)
    image[..., mask] = values
    return image


def results_folder(name):
    folder = ROOT / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder
