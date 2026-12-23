"""S2: CP-mode against conventional pTx, and their two-scan combinations.

Paper: Figure 4 (separate images) and Figure 7, left and middle (combined).
Here conventional pTx is IDEAL (exactly 15 deg everywhere); S6 designs a real one.
"""
from bssfp.bloch import CYCLES, bssfp, hard_pulse, ideal_signal
from bssfp.phantom import load_phantom, results_folder
from bssfp.report import (measure, panel, plt, print_table, save_figure, save_table,
                          sum_of_squares)


def two_scans(freq, pulse, ph):
    """Magnitudes of the 0:180 and 0:0 scans and their sum of squares."""
    mags = {name: bssfp(freq, [pulse], cycle, ph).magnitude for name, cycle in CYCLES.items()}
    mags["SoS"] = sum_of_squares(mags["0:180"], mags["0:0"])
    return mags


def main():
    ph, out = load_phantom(), results_folder("S2")
    ideal, n = ideal_signal(ph), int(ph.mask.sum())
    modes = {"CP-mode": ph.fa_cp, "Ideal pTx": ph.fa_ptx}
    rows, images = [], {}
    fig, ax = plt.subplots(2, 6, figsize=(17, 6.2), layout="constrained")
    for i, (mode, flip) in enumerate(modes.items()):
        pulse = hard_pulse(flip[ph.mask], 0.0, n)
        for j, field in enumerate(("uniform", "linear")):
            images[mode, field] = two_scans(ph.b0[field][ph.mask], pulse, ph)
            for k, (name, mag) in enumerate(images[mode, field].items()):
                m = measure(mag, ideal)
                rows.append({"excitation": mode, "B0": field, "image": name, **m})
                handle = panel(ax[i, 3 * j + k], mag / ideal, ph.mask,
                               f"{mode}, {field} B0\n{name}, CoV {m['CoV']:.3f}")
    fig.colorbar(handle, ax=ax, shrink=0.7, label="|S| / ideal")
    fig.suptitle("S2 | CP-mode and ideal pTx", weight="bold")
    save_figure(fig, out / "S2_CP_vs_pTx.png")
    save_table(out / "S2_metrics.csv", rows)
    print("S2")
    print_table(rows)
    return {"rows": rows, "images": images}


if __name__ == "__main__":
    main()
