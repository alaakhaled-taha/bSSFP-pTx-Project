"""S4: P1 and P2 in alternating TRs; State 1/2 and the complementary Images 1/2.

The images use the kT-points pulses of S3. The signal profile is the theory
curve of a perfect 15 deg pulse, as in Figure 1D of the paper.
Paper: Figure 1D (right) and Figure 2.
"""
import numpy as np

from bssfp.bloch import C0180, bssfp, hard_pulse, ideal_pair, ideal_signal, images_from_states
from bssfp.phantom import load_phantom, results_folder
from bssfp.report import (measure, panel, plt, print_table, save_figure, save_table,
                          sum_of_squares)
from s2_cp_vs_ptx import excite
from s3_tailored_pulses import tailored_pair


def alternate(ph, freq, pair, iterate=False):
    """Run P1:P2 and return the two states, the two images and their SoS."""
    run = bssfp(freq, pair, C0180, ph, iterate=iterate)
    image1, image2 = images_from_states(*run.signal)
    return {"run": run, "State 1": run.signal[0], "State 2": run.signal[1],
            "Image 1": image1, "Image 2": image2, "SoS": sum_of_squares(image1, image2)}


def main():
    ph, out = load_phantom(), results_folder("S4")
    freq, ideal = ph.b0["linear"][ph.mask], ideal_signal(ph)
    result = alternate(ph, freq, tailored_pair().events, iterate=True)
    ordinary = bssfp(freq, [excite("kT-points pTx", "linear").event], C0180, ph).magnitude
    shown = {"Conventional 0:180": ordinary, **{k: np.abs(v) for k, v in result.items() if k != "run"}}
    rows = [{"image": name, **measure(mag, ideal)} for name, mag in shown.items()]
    save_table(out / "S4_metrics.csv", rows)
    print(f"S4 two-TR steady state after {result['run'].n_TR} TRs")
    print_table(rows)

    fig, ax = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for a, (name, mag), row in zip(ax.flat, shown.items(), rows):
        handle = panel(a, mag / ideal, ph.mask, f"{name}, CoV {row['CoV']:.3f}")
    fig.colorbar(handle, ax=ax, shrink=0.6, label="|S| / ideal")
    fig.suptitle("S4 | Alternating P1:P2 with the kT-points pulses", weight="bold")
    save_figure(fig, out / "S4_images.png")

    theta = np.linspace(-360, 360, 721)
    f = theta / 360 / ph.TR
    sweep = alternate(ph, f, ideal_pair(f, ph, ph.FA))
    normal = bssfp(f, [hard_pulse(ph.FA, 0.0, f.size)], C0180, ph).magnitude
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained", sharey=True)
    for a, names in zip(ax, (("State 1", "State 2"), ("Image 1", "Image 2", "SoS"))):
        a.plot(theta, normal, color="gray", ls=":", label="Ordinary 0:180")
        for name in names:
            a.plot(theta, np.abs(sweep[name]), lw=2, label=name)
        a.set(xlabel="Phase accumulated per TR (deg)", xticks=np.arange(-360, 361, 90), ylim=(0, 0.12))
        a.grid(alpha=0.3)
        a.legend(loc="upper center", ncol=4)
    ax[0].set_ylabel("|S| at TE (M0 = 1)")
    fig.suptitle("S4 | Theory: signal against off-resonance, perfect 15 deg pulse", weight="bold")
    save_figure(fig, out / "S4_profiles.png")
    return {"rows": rows, "result": result}


if __name__ == "__main__":
    main()
