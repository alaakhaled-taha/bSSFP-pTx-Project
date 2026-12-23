"""S2: CP-mode against conventional pTx, and their two-scan combinations.

The pTx excitation is not assumed: a 13-point kT-points pulse is designed for
the 8-channel coil and its RF and gradient waveforms are played through the
Bloch equations. The CP-mode pulse goes through the same simulation.
Paper: Section 3.2, Figure 4 (separate images) and Figure 7, left and middle.
"""
from collections import namedtuple
from functools import lru_cache

import numpy as np

from bssfp import ptx
from bssfp.bloch import CYCLES, bssfp, ideal_signal
from bssfp.phantom import load_phantom, results_folder
from bssfp.report import (cov, measure, panel, plt, print_table, save_figure, save_table,
                          sum_of_squares)

# design: waveforms; event: the pulse in the sequence; flip, phase: excitation alone
Pulse = namedtuple("Pulse", "design event flip phase")
MODES = ("CP-mode", "kT-points pTx")
FIELDS = ("uniform", "linear")


def simulate(design, maps, ph, freq):
    """Play a designed pulse, with relaxation (sequence) and without (flip angle)."""
    flip, phase = ptx.excitation(ptx.simulate_pulse(design, maps, ph, freq, relaxation=False))
    return Pulse(design, ptx.simulate_pulse(design, maps, ph, freq), flip, phase)


@lru_cache(maxsize=None)
def excite(mode, field):
    """The CP-mode pulse, or a kT-points pulse designed for this B0 field."""
    ph = load_phantom()
    maps, cp_weights = ptx.transmit_maps(ph)
    freq = ph.b0[field][ph.mask]
    if mode == "CP-mode":
        design = ptx.cp_pulse(cp_weights, ph.FA)
    else:
        design = ptx.design(maps, cp_weights, ph.xy, freq, ph.FA)[0]
    return simulate(design, maps, ph, freq)


def pulse_row(name, pulse):
    flip = pulse.flip
    return {"pulse": name, "duration_ms": pulse.design.duration * 1e3,
            "peak_B1_uT": pulse.design.peak_b1 * 1e6, "flip_mean": float(flip.mean()),
            "flip_min": float(flip.min()), "flip_max": float(flip.max()), "flip_CoV": cov(flip)}


def draw_maps(ph, out):
    maps = ptx.transmit_maps(ph)[0]
    fig, ax = plt.subplots(2, 8, figsize=(17, 4.6), layout="constrained")
    for c in range(ptx.N_CHANNELS):
        h1 = panel(ax[0, c], np.abs(maps[c]), ph.mask, f"Channel {c + 1}", "viridis", 0, np.abs(maps).max())
        h2 = panel(ax[1, c], np.degrees(np.angle(maps[c])), ph.mask, "", "twilight", -180, 180)
    fig.colorbar(h1, ax=ax[0], label="Relative B1+")
    fig.colorbar(h2, ax=ax[1], label="Phase (deg)")
    fig.suptitle("S2 | Synthetic transmit maps of the 8 channels", weight="bold")
    save_figure(fig, out / "S2_transmit_maps.png")


def main():
    ph, out = load_phantom(), results_folder("S2")
    ideal = ideal_signal(ph)
    draw_maps(ph, out)

    pulses = [pulse_row(f"{mode}, {field} B0", excite(mode, field)) for mode in MODES for field in FIELDS]
    save_table(out / "S2_pulses.csv", pulses)
    print("S2 excitation (flip angles in deg)")
    print_table(pulses)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for a, mode in zip(ax, MODES):
        flip = excite(mode, "linear").flip
        panel(a, flip, ph.mask, f"{mode}, CoV {cov(flip):.3f}", "inferno", 0, 20, "deg")
    fig.suptitle("S2 | Simulated flip angle (target 15 deg, linear B0)", weight="bold")
    save_figure(fig, out / "S2_flip_angle.png")

    rows, images = [], {}
    fig, ax = plt.subplots(2, 6, figsize=(17, 6.2), layout="constrained")
    for i, mode in enumerate(MODES):
        for j, field in enumerate(FIELDS):
            freq, event = ph.b0[field][ph.mask], excite(mode, field).event
            mags = {name: bssfp(freq, [event], cycle, ph).magnitude for name, cycle in CYCLES.items()}
            mags["SoS"] = sum_of_squares(mags["0:180"], mags["0:0"])
            images[mode, field] = mags
            for k, (name, mag) in enumerate(mags.items()):
                m = measure(mag, ideal)
                rows.append({"excitation": mode, "B0": field, "image": name, **m})
                handle = panel(ax[i, 3 * j + k], mag / ideal, ph.mask,
                               f"{mode}, {field} B0\n{name}, CoV {m['CoV']:.3f}")
    fig.colorbar(handle, ax=ax, shrink=0.7, label="|S| / ideal")
    fig.suptitle("S2 | CP-mode and conventional kT-points pTx", weight="bold")
    save_figure(fig, out / "S2_CP_vs_pTx.png")
    save_table(out / "S2_metrics.csv", rows)
    print("S2 images")
    print_table(rows)
    return {"pulses": pulses, "rows": rows, "images": images}


if __name__ == "__main__":
    main()
