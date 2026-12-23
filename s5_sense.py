"""S5: k-space acquisition, SENSE separation and the final comparison.

All three methods are acquired in the same way: real pulses, explicit Gx and
Gy, ADC samples line by line, 8 receive coils and 1% noise. CP-mode and
conventional pTx need two scans (0:180 and 0:0); P1:P2 needs one, and SENSE
separates its two overlapping images. The paper uses slice-GRAPPA instead.
Paper: Figures 2, 6 and 7.
"""
import numpy as np

from bssfp.acquisition import add_noise, coil_images, combine, receive_maps, scan, sense
from bssfp.bloch import C0180, CYCLES, ideal_signal
from bssfp.phantom import load_phantom, results_folder, to_image
from bssfp.report import (measure, plt, print_table, rms, save_figure, save_table, sum_of_squares)
from s2_cp_vs_ptx import MODES, excite
from s3_tailored_pulses import tailored_pair
from s4_alternating import alternate

NOISE = 0.01


def main():
    ph, out = load_phantom(), results_folder("S5")
    ideal, maps, freq = ideal_signal(ph), receive_maps(ph.n), ph.b0["linear"][ph.mask]
    pair, final, drifts = tailored_pair().events, {}, []

    for mode in MODES:                                   # two fully sampled scans each
        scans = []
        for seed, cycle in enumerate(CYCLES.values(), 42):
            kspace, drift = scan(ph, freq, [excite(mode, "linear").event], cycle, maps)
            scans.append([combine(coil_images(k, ph), maps)
                          for k in (kspace, add_noise(kspace, NOISE, ideal, seed))])
            drifts.append(drift)
        for label, a, b in zip(("no noise", f"{NOISE:.0%} noise"), *scans):
            final[f"{mode}, 2 scans, {label}"] = sum_of_squares(a, b)

    kspace, drift = scan(ph, freq, pair, C0180, maps)    # one scan, two images
    drifts.append(drift)
    aliased = coil_images(kspace, ph)
    clean = sense(aliased, maps)
    noisy = sense(coil_images(add_noise(kspace, NOISE, ideal), ph), maps)
    final["P1:P2, 1 scan, no noise"] = sum_of_squares(*clean)
    final[f"P1:P2, 1 scan, {NOISE:.0%} noise"] = sum_of_squares(*noisy)

    rows = [{"image": name, **measure(img[ph.mask], ideal)} for name, img in final.items()]
    save_table(out / "S5_metrics.csv", rows)
    truth = to_image(alternate(ph, freq, pair)["SoS"], ph.mask)
    error = rms((final["P1:P2, 1 scan, no noise"] - truth)[ph.mask]) / ideal
    print("S5")
    print_table(rows)
    print(f"  P1:P2 after SENSE against the S4 signal: RMS difference {error:.2%} of the ideal signal")
    print(f"  steady state after {ph.n} TRs with gradients changed by at most {max(drifts):.1e}")

    fig, ax = plt.subplots(2, 5, figsize=(16, 6.6), layout="constrained")
    panels = {"P1:P2, coil 1, aliased": np.abs(aliased[0]),
              "P1:P2, all coils, aliased": np.sqrt(np.sum(np.abs(aliased) ** 2, axis=0)),
              "Image 1 after SENSE": np.abs(clean[0]), "Image 2 after SENSE": np.abs(clean[1]), **final}
    for a in ax.flat:
        a.axis("off")
    for a, (name, img) in zip(ax.flat, panels.items()):
        title = f"{name}\nCoV {measure(img[ph.mask], ideal)['CoV']:.3f}" if name in final else name
        handle = a.imshow(img / ideal, cmap="gray", vmin=0, vmax=1.4)
        a.set_title(title, fontsize=10)
    fig.colorbar(handle, ax=ax, shrink=0.8, label="|S| / ideal")
    fig.suptitle("S5 | Images reconstructed from k-space", weight="bold")
    save_figure(fig, out / "S5_reconstruction.png")
    return {"rows": rows, "error": error, "drift": max(drifts)}


if __name__ == "__main__":
    main()
