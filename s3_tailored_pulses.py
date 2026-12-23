"""S3: ideal tailored pulses P1 and P2, each repeated every TR.

Paper: Figure 5. The measured phase difference P2:P2 - P1:P1 must equal the
target -2*pi*dB0*TR, and each pulse alone must still show banding.
"""
import numpy as np

from bssfp.bloch import C0180, bssfp, hard_pulse, ideal_signal, tailored_phases
from bssfp.phantom import load_phantom, results_folder
from bssfp.report import measure, panel, plt, print_table, rms, save_figure, save_table, wrap


def ideal_pair(ph, freq):
    """P1 and P2 with exactly 15 deg and exactly the target phase."""
    return [hard_pulse(ph.FA, phase, freq.size) for phase in tailored_phases(freq, ph.TR)]


def separate_runs(ph, freq, pair):
    """P1:P1 and P2:P2, plus the error of their phase difference (rad)."""
    runs = [bssfp(freq, [pulse], C0180, ph) for pulse in pair]
    s1, s2 = (r.signal.mean(axis=0) for r in runs)
    difference = np.angle(s2 * np.conj(s1))
    return runs, (s1, s2), difference, wrap(difference + 2 * np.pi * freq * ph.TR)


def main():
    ph, out = load_phantom(), results_folder("S3")
    freq, ideal = ph.b0["linear"][ph.mask], ideal_signal(ph)
    pair = ideal_pair(ph, freq)
    runs, signals, difference, error = separate_runs(ph, freq, pair)
    rows = [{"scan": name, **measure(r.magnitude, ideal)} for name, r in zip(("P1:P1", "P2:P2"), runs)]
    save_table(out / "S3_metrics.csv", rows)
    print("S3")
    print_table(rows)
    print(f"  phase difference against target: RMSE = {np.degrees(rms(error)):.1e} deg")

    fig, ax = plt.subplots(2, 4, figsize=(15, 7), layout="constrained")
    phase = dict(cmap="twilight", vmin=-180, vmax=180, label="deg")
    for i, name in enumerate(("P1", "P2")):
        target = np.degrees(wrap(tailored_phases(freq, ph.TR)[i]))
        panel(ax[i, 0], target, ph.mask, f"{name} excitation phase", **phase)
        panel(ax[i, 1], runs[i].magnitude / ideal, ph.mask,
              f"{name}:{name} magnitude, CoV {rows[i]['CoV']:.3f}", label="|S| / ideal")
        panel(ax[i, 2], np.degrees(np.angle(signals[i])), ph.mask, f"{name}:{name} phase", **phase)
    panel(ax[0, 3], np.degrees(wrap(-2 * np.pi * freq * ph.TR)), ph.mask, "Target P2 - P1", **phase)
    panel(ax[1, 3], np.degrees(difference), ph.mask, "Simulated P2:P2 - P1:P1", **phase)
    fig.suptitle("S3 | Ideal tailored pulses, played separately", weight="bold")
    save_figure(fig, out / "S3_tailored_pulses.png")
    return {"rows": rows, "phase_rmse_deg": np.degrees(rms(error))}


if __name__ == "__main__":
    main()
