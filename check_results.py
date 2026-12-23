"""Final check of the numbers: against our earlier results and against the paper.

Part 1 must agree: same model, new code. Part 2 separates what the simulation
can reproduce (settings, theory curves) from what it cannot (scanner images).
Paper: Wu et al., Magn Reson Med 2026;95:1017-1029, doi:10.1002/mrm.70106.
"""
import numpy as np

import s1_signal_profile, s2_cp_vs_ptx, s3_tailored_pulses, s4_alternating, s5_sense, s6_kt_points
from bssfp.bloch import C0180, bssfp, hard_pulse
from bssfp.phantom import load_phantom, results_folder
from bssfp.ptx import B1_LIMIT
from bssfp.report import print_table, save_table

# Read off the curves of Figure 1D (about +/-0.001; the state curves by eye, +/-0.002).
FIG_1D = {"0:180, on resonance": 0.0640, "0:180, largest": 0.0713, "0:180, band": 0.0324,
          "State 1, smallest": 0.015, "State 2, largest": 0.099}
# The caption of Figure 1 gives no flip angle. A fit of its 0:180 curve with
# T1 = 2.5 s and T2 = 50 ms gives 10.2 deg, so 10 deg is our inference.
FIG_1D_FLIP = 10.0


def pick(rows, column="CoV", **conditions):
    return next(r[column] for r in rows if all(r[k] == v for k, v in conditions.items()))


def against_earlier(r):
    """(name, earlier value, tolerance, value now)"""
    s2, s4, s5 = r["s2"]["rows"], r["s4"]["rows"], r["s5"]["rows"]
    cp, ptx = "CP-mode", "Ideal pTx"
    table = [
        ("S1 ideal |S|", 0.0699852560, 1e-8, r["s1"]["ideal"]),
        ("S1 TRs to steady state, 0:180", 1678, 0, r["s1"]["runs"]["0:180"].n_TR),
        ("S1 TRs to steady state, 0:0", 1614, 0, r["s1"]["runs"]["0:0"].n_TR),
        ("S2 CoV CP uniform 0:180", 0.11161, 1e-4, pick(s2, excitation=cp, B0="uniform", image="0:180")),
        ("S2 CoV CP uniform 0:0", 0.28475, 1e-4, pick(s2, excitation=cp, B0="uniform", image="0:0")),
        ("S2 CoV CP linear 0:180", 0.20377, 1e-4, pick(s2, excitation=cp, B0="linear", image="0:180")),
        ("S2 CoV CP linear 0:0", 0.19520, 1e-4, pick(s2, excitation=cp, B0="linear", image="0:0")),
        ("S2 CoV pTx uniform 0:180 *", 0.00059, 3e-4, pick(s2, excitation=ptx, B0="uniform", image="0:180")),
        ("S2 CoV pTx uniform 0:0 *", 0.17664, 3e-3, pick(s2, excitation=ptx, B0="uniform", image="0:0")),
        ("S2 CoV pTx linear 0:180 *", 0.27346, 3e-3, pick(s2, excitation=ptx, B0="linear", image="0:180")),
        ("S2 CoV pTx linear 0:0 *", 0.21818, 3e-3, pick(s2, excitation=ptx, B0="linear", image="0:0")),
        ("S2 CoV CP SoS", 0.09796, 1e-4, pick(s2, excitation=cp, B0="linear", image="SoS")),
        ("S2 CoV pTx SoS", 0.09184, 1e-4, pick(s2, excitation=ptx, B0="linear", image="SoS")),
        ("S3 CoV P1:P1", 0.2756, 1e-4, pick(r["s3"]["rows"], scan="P1:P1")),
        ("S4 TRs to steady state", 1660, 0, r["s4"]["result"]["run"].n_TR),
        ("S4 CoV State 1", 0.602, 1e-3, pick(s4, image="State 1")),
        ("S4 CoV State 2", 0.066, 1e-3, pick(s4, image="State 2")),
        ("S4 CoV Image 1", 0.2029, 1e-4, pick(s4, image="Image 1")),
        ("S4 CoV Image 2", 0.1699, 1e-4, pick(s4, image="Image 2")),
        ("S4 CoV P1:P2 SoS", 0.01166, 1e-4, pick(s4, image="SoS")),
        ("S5 CoV SENSE, no noise", 0.01166, 1e-4, pick(s5, image="SoS, no noise")),
        ("S5 CoV SENSE, 1% noise", 0.01423, 1e-4, pick(s5, image="SoS, 1% noise")),
    ]
    return [{"quantity": n, "earlier": float(old), "now": float(new),
             "agrees": "yes" if abs(new - old) <= tol else "NO"} for n, old, tol, new in table]


def figure_1d(ph, flip):
    """The five levels of FIG_1D, simulated with the given flip angle."""
    f = np.linspace(-360, 360, 721) / 360 / ph.TR
    nominal, ph.FA = ph.FA, flip
    normal = bssfp(f, [hard_pulse(flip, 0.0, f.size)], C0180, ph).magnitude
    states = s4_alternating.alternate(ph, f, s3_tailored_pulses.ideal_pair(ph, f))
    ph.FA = nominal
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
            ("Transmit channels", 8, s6_kt_points.ptx.N_CHANNELS, ""), ("kT-points", 13, len(s6_kt_points.ptx.KT_POINTS), "")):
        add("Settings", name, f"{paper:g} {unit}".strip(), f"{ours:g} {unit}".strip(), same(paper, ours))
    peak = max(p["peak_B1_uT"] for p in r["s6"]["pulses"][1:])
    add("Settings", "Peak RF per channel", "7.5 uT limit", f"{peak:.2f} uT",
        "within limit" if peak <= B1_LIMIT * 1e6 + 1e-9 else "ABOVE LIMIT")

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

    add("Pulse design", "P2 - P1 phase error", "map only, no number", f"{r['s6']['phase_rmse']:.2f} deg RMSE",
        "ours only")
    flips = {p["pulse"]: 100 * p["flip_CoV"] for p in r["s6"]["pulses"]}
    add("Pulse design", "B1+ non-uniformity, CP", "44% (in vivo)", f"{flips['CP-mode (hard pulse)']:.0f}%", "same trend only")
    add("Pulse design", "B1+ non-uniformity, single pulse", "9% (in vivo)", f"{flips['kT-points Conventional']:.1f}%", "same trend only")
    add("Pulse design", "B1+ non-uniformity, P1 and P2", "10% (in vivo)",
        f"{flips['kT-points P1']:.1f}% and {flips['kT-points P2']:.1f}%", "same trend only")
    length = r["s6"]["pulses"]
    add("Pulse design", "Length of P1 and P2", "3.62 and 3.93 ms (in vivo)",
        f"{length[2]['duration_ms']:.2f} and {length[3]['duration_ms']:.2f} ms", "same order")

    ours = (pick(r["s2"]["rows"], excitation="CP-mode", B0="linear", image="SoS"),
            pick(r["s6"]["rows"], image="kT conventional SoS (2 scans)"),
            pick(r["s6"]["rows"], image="kT P1:P2, SENSE + 1% noise (1 scan)"))
    for name, paper, value in zip(("CP, 2 scans", "conventional pTx, 2 scans", "P1:P2, 1 scan"), (0.33, 0.21, 0.19), ours):
        add("Measured images", f"Fig 7 CoV, {name}", f"{paper:.2f}", f"{value:.3f}", "not the same value")
    add("Measured images", "Fig 7 ranking", "CP > pTx > P1:P2", "CP > pTx > P1:P2" if ours[0] > ours[1] > ours[2] else "different",
        "same" if ours[0] > ours[1] > ours[2] else "DIFFERENT")
    return rows


def main(results=None):
    if results is None:
        results = {f"s{i}": m.main() for i, m in enumerate(
            (s1_signal_profile, s2_cp_vs_ptx, s3_tailored_pulses, s4_alternating, s5_sense, s6_kt_points), 1)}
    out = results_folder("check")
    earlier, paper = against_earlier(results), against_paper(results)
    save_table(out / "against_earlier_results.csv", earlier)
    save_table(out / "against_paper.csv", paper)
    print("\nCHECK 1: earlier team results (* = the old file had a float16 rounding error)")
    print_table(earlier)
    print("\nCHECK 2: the paper")
    print_table(paper)
    failed = [r["quantity"] for r in earlier if r["agrees"] == "NO"]
    failed += [r["quantity"] for r in paper if r["verdict"].split()[0].isupper()]
    if failed:
        raise SystemExit(f"Failed checks: {failed}")
    print("\nAll checks that must agree do agree.")


if __name__ == "__main__":
    main()
