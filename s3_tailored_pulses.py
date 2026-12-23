"""S3: the tailored kT-points pulses P1 and P2, each repeated every TR.

P1 and P2 are designed together: 15 deg everywhere, and a phase difference of
-2*pi*dB0*TR. Paper: Section 3.2 and Figure 5. Each pulse alone must still
show banding.
"""
from collections import namedtuple
from functools import lru_cache

import numpy as np

from bssfp import ptx
from bssfp.bloch import C0180, bssfp, ideal_signal, tailored_phases
from bssfp.phantom import load_phantom, results_folder
from bssfp.report import (cov, measure, panel, plt, print_table, rms, save_figure, save_table,
                          wrap)
from s2_cp_vs_ptx import pulse_row, simulate

Pair = namedtuple("Pair", "designs events pulses phase_error")     # phase_error in deg


@lru_cache(maxsize=None)
def tailored_pair(n_points=len(ptx.KT_POINTS)):
    """Design P1 and P2 for the linear B0 field and simulate both."""
    ph = load_phantom()
    freq = ph.b0["linear"][ph.mask]
    maps, cp_weights = ptx.transmit_maps(ph)
    skip = (len(ptx.KT_POINTS) - n_points) // 2                    # keep the central points
    k = ptx.KT_POINTS[skip:skip + n_points]
    phases = tailored_phases(freq, ph.TR)
    pulses = [simulate(d, maps, ph, freq) for d in
              ptx.design(maps, cp_weights, ph.xy, freq, ph.FA, phases, k)]
    error = wrap(pulses[1].phase - pulses[0].phase - (phases[1] - phases[0]))
    named = dict(zip(("P1", "P2"), pulses))
    return Pair({n: p.design for n, p in named.items()}, [p.event for p in pulses],
                named, np.degrees(error))


def main():
    ph, out = load_phantom(), results_folder("S3")
    freq, ideal, pair = ph.b0["linear"][ph.mask], ideal_signal(ph), tailored_pair()
    pulses = [pulse_row(name, pulse) for name, pulse in pair.pulses.items()]
    save_table(out / "S3_pulses.csv", pulses)
    print("S3 excitation (flip angles in deg)")
    print_table(pulses)
    print(f"  P2 - P1 excitation phase error: RMSE {rms(pair.phase_error):.2f} deg, "
          f"largest {np.abs(pair.phase_error).max():.2f} deg")
    sweep = []
    for count in (1, 3, 5, 9, 13):
        p = tailored_pair(count)
        sweep.append({"kT_points": count, "duration_ms": p.designs["P1"].duration * 1e3,
                      "flip_CoV_P1": cov(p.pulses["P1"].flip), "flip_CoV_P2": cov(p.pulses["P2"].flip),
                      "phase_RMSE_deg": rms(p.phase_error)})
    save_table(out / "S3_number_of_kT_points.csv", sweep)
    print_table(sweep)

    runs = [bssfp(freq, [event], C0180, ph) for event in pair.events]
    signals = [r.signal.mean(axis=0) for r in runs]
    difference = np.angle(signals[1] * np.conj(signals[0]))
    error = np.degrees(wrap(difference + 2 * np.pi * freq * ph.TR))
    rows = [{"scan": name, **measure(r.magnitude, ideal)} for name, r in zip(("P1:P1", "P2:P2"), runs)]
    save_table(out / "S3_metrics.csv", rows)
    print("S3 images")
    print_table(rows)
    print(f"  P2:P2 - P1:P1 signal phase against target: RMSE {rms(error):.2f} deg")

    fig, ax = plt.subplots(2, 5, figsize=(18, 7), layout="constrained")
    phase = dict(cmap="twilight", vmin=-180, vmax=180, label="deg")
    for i, (name, pulse) in enumerate(pair.pulses.items()):
        panel(ax[i, 0], pulse.flip, ph.mask, f"{name} flip angle, CoV {cov(pulse.flip):.3f}",
              "inferno", 0, 20, "deg")
        panel(ax[i, 1], runs[i].magnitude / ideal, ph.mask,
              f"{name}:{name} magnitude, CoV {rows[i]['CoV']:.3f}", label="|S| / ideal")
        panel(ax[i, 2], np.degrees(np.angle(signals[i])), ph.mask, f"{name}:{name} phase", **phase)
    panel(ax[0, 3], np.degrees(wrap(-2 * np.pi * freq * ph.TR)), ph.mask, "Target P2 - P1", **phase)
    panel(ax[1, 3], np.degrees(difference), ph.mask, "Simulated P2:P2 - P1:P1", **phase)
    panel(ax[0, 4], error, ph.mask, f"Phase error, RMSE {rms(error):.2f} deg", "RdBu_r", -5, 5, "deg")
    a = ax[1, 4]
    for name, style in (("P1", "o-"), ("P2", "s--")):
        a.plot([r["kT_points"] for r in sweep], [100 * r[f"flip_CoV_{name}"] for r in sweep], style, label=name)
    a.set(xlabel="Number of kT-points (1 = RF shimming)", ylabel="Flip-angle CoV (%)",
          xticks=[1, 3, 5, 9, 13], ylim=(0, None))
    a.grid(alpha=0.3)
    a.legend()
    fig.suptitle("S3 | Tailored kT-points pulses, played separately", weight="bold")
    save_figure(fig, out / "S3_tailored_pulses.png")
    return {"pulses": pulses, "rows": rows, "sweep": sweep, "phase_rmse": rms(pair.phase_error)}


if __name__ == "__main__":
    main()
