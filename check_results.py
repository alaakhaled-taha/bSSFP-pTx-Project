"""Final check of the numbers: against our first results and against the paper.

Part 1 repeats our first model (perfect hard pulses) with the present code and
must agree; next to it stand the final values with the simulated pulses.
Part 2 separates what the simulation can reproduce (settings, theory curves)
from what it cannot (scanner images).
Paper: Wu et al., Magn Reson Med 2026;95:1017-1029, doi:10.1002/mrm.70106.
"""
import numpy as np

import s1_signal_profile, s2_cp_vs_ptx, s3_tailored_pulses, s4_alternating, s5_sense
from bssfp import ptx
from bssfp.bloch import C0180, CYCLES, bssfp, hard_pulse, ideal_pair, ideal_signal
from bssfp.phantom import load_phantom, results_folder
from bssfp.report import cov, print_table, save_table, sum_of_squares

# Read off the curves of Figure 1D (about +/-0.001; the state curves by eye, +/-0.002).
FIG_1D = {"0:180, on resonance": 0.0640, "0:180, largest": 0.0713, "0:180, band": 0.0324,
          "State 1, smallest": 0.015, "State 2, largest": 0.099}
# The caption of Figure 1 gives no flip angle. A fit of its 0:180 curve with
# T1 = 2.5 s and T2 = 50 ms gives 10.2 deg, so 10 deg is our inference.
FIG_1D_FLIP = 10.0


def pick(rows, column="CoV", **conditions):
    return next(r[column] for r in rows if all(r[k] == v for k, v in conditions.items()))


def perfect_pulses(ph):
    """CoV of our first model: hard pulses, pTx exactly 15 deg everywhere."""
    values, n = {}, int(ph.mask.sum())
    for mode, flip in (("CP", ph.fa_cp), ("pTx", ph.fa_ptx)):
        for field in ("uniform", "linear"):
            pulse = hard_pulse(flip[ph.mask], 0.0, n)
            mags = {c: bssfp(ph.b0[field][ph.mask], [pulse], cycle, ph).magnitude for c, cycle in CYCLES.items()}
            mags["SoS"] = sum_of_squares(mags["0:180"], mags["0:0"])
            values.update({f"{mode} {field} {name}": cov(mag) for name, mag in mags.items()})
    freq = ph.b0["linear"][ph.mask]
    pair = ideal_pair(freq, ph, ph.FA)
    values["P1:P1"] = cov(bssfp(freq, pair[:1], C0180, ph).magnitude)
    states = s4_alternating.alternate(ph, freq, pair)
    values.update({name: cov(np.abs(v)) for name, v in states.items() if name != "run"})
    return values


def against_first_results(r):
    ph = load_phantom()
    now, s2, s4 = perfect_pulses(ph), r["s2"]["rows"], r["s4"]["rows"]
    rows = []

    def add(name, first, tolerance, repeated, final):
        rows.append({"quantity": name, "first": float(first), "repeated": float(repeated),
                     "agrees": "yes" if abs(repeated - first) <= tolerance else "NO", "final": float(final)})

    runs = r["s1"]["runs"]
    add("S1 ideal |S|", 0.0699852560, 1e-8, ideal_signal(ph), ideal_signal(ph))
    for name, first in (("0:180", 1678), ("0:0", 1614)):
        add(f"S1 TRs to steady state {name}", first, 0, runs[name].n_TR, runs[name].n_TR)
    # * The first conventional-pTx file had a float16 rounding error.
    for mode, field, image, first, tolerance in (
            ("CP", "uniform", "0:180", 0.11161, 1e-4), ("CP", "uniform", "0:0", 0.28475, 1e-4),
            ("CP", "linear", "0:180", 0.20377, 1e-4), ("CP", "linear", "0:0", 0.19520, 1e-4),
            ("CP", "linear", "SoS", 0.09796, 1e-4),
            ("pTx", "uniform", "0:180", 0.00059, 3e-4), ("pTx", "uniform", "0:0", 0.17664, 3e-3),
            ("pTx", "linear", "0:180", 0.27346, 3e-3), ("pTx", "linear", "0:0", 0.21818, 3e-3),
            ("pTx", "linear", "SoS", 0.09184, 1e-4)):
        excitation = "CP-mode" if mode == "CP" else "kT-points pTx"
        star = " *" if tolerance > 1e-4 else ""
        add(f"S2 CoV {mode} {field} {image}{star}", first, tolerance, now[f"{mode} {field} {image}"],
            pick(s2, excitation=excitation, B0=field, image=image))
    add("S3 CoV P1:P1", 0.2756, 1e-4, now["P1:P1"], pick(r["s3"]["rows"], scan="P1:P1"))
    for name, first, tolerance in (("State 1", 0.602, 1e-3), ("State 2", 0.066, 1e-3), ("Image 1", 0.2029, 1e-4),
                                   ("Image 2", 0.1699, 1e-4), ("SoS", 0.01166, 1e-4)):
        add(f"S4 CoV {name}", first, tolerance, now[name], pick(s4, image=name))
    return rows


def figure_1d(ph, flip):
    """The five levels of FIG_1D, simulated with the given flip angle."""
    f = np.linspace(-360, 360, 721) / 360 / ph.TR
    normal = bssfp(f, [hard_pulse(flip, 0.0, f.size)], C0180, ph).magnitude
    states = s4_alternating.alternate(ph, f, ideal_pair(f, ph, flip))
    return dict(zip(FIG_1D, (normal[f.size // 2], normal.max(), normal.min(),
                             np.abs(states["State 1"]).min(), np.abs(states["State 2"]).max())))


def against_paper(r):
    ph = load_phantom()
    rows = []

    def add(group, quantity, paper, ours, verdict):
        rows.append({"group": group, "quantity": quantity, "paper": paper, "ours": ours, "verdict": verdict})

    def same(a, b):
        return "same" if np.isclose(a, b) else "DIFFERENT"

    for name, paper, ours, unit in (
            ("Flip angle", 15, ph.FA, "deg"), ("TR", 15, ph.TR * 1e3, "ms"), ("TE", 7.5, ph.TE * 1e3, "ms"),
            ("Phantom T1", 2.5, ph.T1, "s"), ("Phantom T2", 50, ph.T2 * 1e3, "ms"),
            ("Transmit channels", 8, ptx.N_CHANNELS, ""), ("kT-points", 13, len(ptx.KT_POINTS), "")):
        add("Settings", name, f"{paper:g} {unit}".strip(), f"{ours:g} {unit}".strip(), same(paper, ours))
    pulses = {p["pulse"]: p for p in r["s2"]["pulses"] + r["s3"]["pulses"]}
    peak = max(p["peak_B1_uT"] for p in pulses.values())
    add("Settings", "Peak RF per channel", "7.5 uT limit", f"{peak:.2f} uT",
        "within limit" if peak <= ptx.B1_LIMIT * 1e6 + 1e-9 else "ABOVE LIMIT")

    profile = r["s1"]["runs"]["0:180"].magnitude
    band = abs(r["s1"]["theta"][np.argmin(profile)])
    add("Theory", "Band position, 0:180", "180 deg", f"{band:g} deg", same(180, band))
    band = abs(r["s1"]["theta"][360 + np.argmin(r["s1"]["runs"]["0:0"].magnitude[360:600])])
    add("Theory", "Band position, 0:0", "0 deg", f"{band:g} deg", same(0, band))
    fitted, nominal = figure_1d(ph, FIG_1D_FLIP), figure_1d(ph, ph.FA)
    for name, paper in FIG_1D.items():
        error = fitted[name] / paper - 1
        add("Theory", f"Fig 1D {name}", f"{paper:.4f}", f"{fitted[name]:.4f} at 10 deg; {nominal[name]:.4f} at 15 deg",
            f"{error:+.1%} at 10 deg (inferred)")

    add("Pulse design", "P2 - P1 phase error", "map only, no number", f"{r['s3']['phase_rmse']:.2f} deg RMSE",
        "ours only")
    single = "kT-points pTx, linear B0"
    for name, paper, keys in (("CP", "44%", ["CP-mode, linear B0"]), ("single pulse", "9%", [single]),
                              ("P1 and P2", "10%", ["P1", "P2"])):
        ours = " and ".join(f"{100 * pulses[k]['flip_CoV']:.1f}%" for k in keys)
        add("Pulse design", f"B1+ non-uniformity, {name}", f"{paper} (in vivo)", ours, "same trend only")
    add("Pulse design", "Length of the single pulse", "2.13 ms (in vivo)", f"{pulses[single]['duration_ms']:.2f} ms",
        "same order")
    add("Pulse design", "Length of P1 and P2", "3.62 and 3.93 ms (in vivo)",
        f"{pulses['P1']['duration_ms']:.2f} and {pulses['P2']['duration_ms']:.2f} ms", "same order")

    ours = [pick(r["s5"]["rows"], image=f"{name}, {s5_sense.NOISE:.0%} noise")
            for name in ("CP-mode, 2 scans", "kT-points pTx, 2 scans", "P1:P2, 1 scan")]
    for name, paper, value in zip(("CP, 2 scans", "conventional pTx, 2 scans", "P1:P2, 1 scan"), (0.33, 0.21, 0.19), ours):
        add("Measured images", f"Fig 7 CoV, {name}", f"{paper:.2f}", f"{value:.3f}", "not the same value")
    add("Measured images", "Fig 7 ranking", "CP > pTx > P1:P2", "CP > pTx > P1:P2" if ours[0] > ours[1] > ours[2] else "different",
        "same" if ours[0] > ours[1] > ours[2] else "DIFFERENT")
    return rows


def main(results=None):
    if results is None:
        results = {f"s{i}": m.main() for i, m in enumerate(
            (s1_signal_profile, s2_cp_vs_ptx, s3_tailored_pulses, s4_alternating, s5_sense), 1)}
    out = results_folder("check")
    first, paper = against_first_results(results), against_paper(results)
    save_table(out / "against_first_results.csv", first)
    save_table(out / "against_paper.csv", paper)
    print("\nCHECK 1: first results (perfect pulses), repeated now, and the final values (simulated pulses)")
    print_table(first)
    print("\nCHECK 2: the paper")
    print_table(paper)
    failed = [r["quantity"] for r in first if r["agrees"] == "NO"]
    failed += [r["quantity"] for r in paper if r["verdict"].split()[0].isupper()]
    if failed:
        raise SystemExit(f"Failed checks: {failed}")
    print("\nAll checks that must agree do agree.")


if __name__ == "__main__":
    main()
