"""S6: real kT-points pulses. Nothing about the excitation is assumed here.

1. Design a conventional pulse and the P1/P2 pair for an 8-channel coil.
2. Play their RF and gradient waveforms through the Bloch equations.
3. Run bSSFP with the simulated pulses, acquire k-space with explicit
   gradients, separate the images with SENSE and compare with the ideal case.
Paper: Section 3.2, Figures 3, 5, 7 and 9.
"""
from functools import lru_cache

import numpy as np

from bssfp import ptx
from bssfp.acquisition import add_noise, coil_images, receive_maps, scan, sense
from bssfp.bloch import ideal_signal, tailored_phases
from bssfp.phantom import load_phantom, results_folder
from bssfp.report import (cov, measure, panel, plt, print_table, rms, save_figure, save_table,
                          sum_of_squares, wrap)
from s2_cp_vs_ptx import two_scans
from s3_tailored_pulses import ideal_pair, separate_runs
from s4_alternating import alternate
from s5_sense import NOISE


@lru_cache(maxsize=1)
def build():
    """Design the pulses and simulate them (shared with S7 and the paper check)."""
    ph = load_phantom()
    freq = ph.b0["linear"][ph.mask]
    maps, cp_weights = ptx.transmit_maps(ph)
    single = ptx.design(maps, cp_weights, ph.xy, freq, ph.FA)
    pair = ptx.design(maps, cp_weights, ph.xy, freq, ph.FA, tailored_phases(freq, ph.TR))
    designs = dict(zip(("Conventional", "P1", "P2"), single + pair))
    events = {name: ptx.simulate_pulse(d, maps, ph, freq) for name, d in designs.items()}
    flips, phases = {}, {}
    for name, d in designs.items():      # excitation alone: relaxation switched off
        flips[name], phases[name] = ptx.excitation(ptx.simulate_pulse(d, maps, ph, freq, False))
    half = tailored_phases(freq, ph.TR)
    phase_error = np.degrees(wrap(phases["P2"] - phases["P1"] - (half[1] - half[0])))
    return ph, freq, maps, designs, events, flips, phases, phase_error


def point_sweep(ph, freq, maps):
    """Pair quality against the number of kT-points (1 point = RF shimming)."""
    cp_weights = ptx.transmit_maps(ph)[1]
    half, rows = tailored_phases(freq, ph.TR), []
    for count in (1, 3, 5, 9, 13):
        skip = (13 - count) // 2
        k = ptx.KT_POINTS[skip:13 - skip]
        pair = ptx.design(maps, cp_weights, ph.xy, freq, ph.FA, half, k)
        result = [ptx.excitation(ptx.simulate_pulse(d, maps, ph, freq, False)) for d in pair]
        error = wrap(result[1][1] - result[0][1] - (half[1] - half[0]))
        rows.append({"kT_points": count, "duration_ms": pair[0].duration * 1e3,
                     "flip_CoV_P1": cov(result[0][0]), "flip_CoV_P2": cov(result[1][0]),
                     "phase_RMSE_deg": float(np.degrees(rms(error)))})
    return rows


def main():
    out = results_folder("S6")
    ph, freq, maps, designs, events, flips, phases, phase_error = build()
    ideal, n = ideal_signal(ph), freq.size

    # --- excitation
    pulses = [{"pulse": "CP-mode (hard pulse)", "duration_ms": 0.0, "peak_B1_uT": float("nan"),
               "flip_mean": float(ph.fa_cp[ph.mask].mean()), "flip_min": float(ph.fa_cp[ph.mask].min()),
               "flip_max": float(ph.fa_cp[ph.mask].max()), "flip_CoV": cov(ph.fa_cp[ph.mask])}]
    for name, d in designs.items():
        f = flips[name]
        pulses.append({"pulse": f"kT-points {name}", "duration_ms": d.duration * 1e3,
                       "peak_B1_uT": d.peak_b1 * 1e6, "flip_mean": float(f.mean()),
                       "flip_min": float(f.min()), "flip_max": float(f.max()), "flip_CoV": cov(f)})
    save_table(out / "S6_pulses.csv", pulses)
    print("S6 excitation (flip angles in deg)")
    print_table(pulses)
    print(f"  P2 - P1 excitation phase error: RMSE {rms(phase_error):.2f} deg, "
          f"largest {np.abs(phase_error).max():.2f} deg")
    sweep = point_sweep(ph, freq, maps)
    save_table(out / "S6_number_of_kT_points.csv", sweep)
    print_table(sweep)

    # --- bSSFP with the simulated pulses
    pair = [events["P1"], events["P2"]]
    separate, _, _, scan_error = separate_runs(ph, freq, pair)
    conventional = two_scans(freq, events["Conventional"], ph)
    states = alternate(ph, freq, pair)
    kspace, drift = scan(ph, freq, pair, receive_maps(ph.n))
    clean = sense(coil_images(kspace, ph), receive_maps(ph.n))
    noisy = sense(coil_images(add_noise(kspace, NOISE, ideal), ph), receive_maps(ph.n))
    ideal_states = alternate(ph, freq, ideal_pair(ph, freq))
    images = {
        "kT conventional 0:180 (1 scan)": conventional["0:180"],
        "kT P1:P1 (1 scan)": separate[0].magnitude,
        "kT P2:P2 (1 scan)": separate[1].magnitude,
        "kT conventional SoS (2 scans)": conventional["SoS"],
        "Ideal P1:P2 SoS (1 scan)": ideal_states["SoS"],
        "kT P1:P2 SoS, signal level (1 scan)": states["SoS"],
        "kT P1:P2, k-space + SENSE (1 scan)": sum_of_squares(*clean)[ph.mask],
        f"kT P1:P2, SENSE + {NOISE:.0%} noise (1 scan)": sum_of_squares(*noisy)[ph.mask],
    }
    rows = [{"image": name, **measure(mag, ideal)} for name, mag in images.items()]
    save_table(out / "S6_bssfp_metrics.csv", rows)
    print("S6 bSSFP")
    print_table(rows)
    print(f"  P2:P2 - P1:P1 signal phase error: RMSE {np.degrees(rms(scan_error)):.2f} deg")
    print(f"  steady state after 64 TRs with explicit gradients changed by {drift:.1e}")

    # --- figures
    fig, ax = plt.subplots(2, 8, figsize=(17, 4.6), layout="constrained")
    for c in range(ptx.N_CHANNELS):
        h1 = panel(ax[0, c], np.abs(maps[c]), ph.mask, f"Channel {c + 1}", "viridis", 0, np.abs(maps).max())
        h2 = panel(ax[1, c], np.degrees(np.angle(maps[c])), ph.mask, "", "twilight", -180, 180)
    fig.colorbar(h1, ax=ax[0], label="Relative B1+")
    fig.colorbar(h2, ax=ax[1], label="Phase (deg)")
    fig.suptitle("S6 | Synthetic transmit maps; their CP-mode sum equals the S2 map", weight="bold")
    save_figure(fig, out / "S6_transmit_maps.png")

    fig, ax = plt.subplots(2, 4, figsize=(15, 7.2), layout="constrained")
    flip = dict(cmap="inferno", vmin=0, vmax=20, label="deg")
    phase = dict(cmap="twilight", vmin=-180, vmax=180, label="deg")
    panel(ax[0, 0], ph.fa_cp[ph.mask], ph.mask, f"CP-mode flip angle, CoV {pulses[0]['flip_CoV']:.3f}", **flip)
    for a, name in zip(ax[0, 1:], designs):
        panel(a, flips[name], ph.mask, f"kT {name} flip angle, CoV {cov(flips[name]):.3f}", **flip)
    half = tailored_phases(freq, ph.TR)
    panel(ax[1, 0], np.degrees(wrap(half[1] - half[0])), ph.mask, "Target phase P2 - P1", **phase)
    panel(ax[1, 1], np.degrees(wrap(phases["P2"] - phases["P1"])), ph.mask, "Achieved phase P2 - P1", **phase)
    panel(ax[1, 2], phase_error, ph.mask, f"Phase error, RMSE {rms(phase_error):.2f} deg", "RdBu_r", -5, 5, "deg")
    a = ax[1, 3]
    a.plot([r["kT_points"] for r in sweep], [100 * r["flip_CoV_P1"] for r in sweep], "o-", label="P1")
    a.plot([r["kT_points"] for r in sweep], [100 * r["flip_CoV_P2"] for r in sweep], "s--", label="P2")
    a.set(xlabel="Number of kT-points", ylabel="Flip-angle CoV (%)", xticks=[1, 3, 5, 9, 13],
          ylim=(0, None), title="1 point = RF shimming")
    a.grid(alpha=0.3)
    a.legend()
    fig.suptitle("S6 | Bloch simulation of the designed kT-points pulses", weight="bold")
    save_figure(fig, out / "S6_excitation.png")

    fig, ax = plt.subplots(2, 4, figsize=(14, 7.4), layout="constrained")
    for a, (name, mag), row in zip(ax.flat, images.items(), rows):
        handle = panel(a, mag / ideal, ph.mask, f"{name}\nCoV {row['CoV']:.3f}")
    fig.colorbar(handle, ax=ax, shrink=0.7, label="|S| / ideal")
    fig.suptitle("S6 | bSSFP images with the designed pulses", weight="bold")
    save_figure(fig, out / "S6_bssfp_images.png")
    return {"pulses": pulses, "rows": rows, "sweep": sweep, "phase_rmse": rms(phase_error), "drift": drift}


if __name__ == "__main__":
    main()
