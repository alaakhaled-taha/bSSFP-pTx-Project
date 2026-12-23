"""S1: bSSFP signal against off-resonance for 0:180 and 0:0 phase cycling.

Paper: Figure 1D (left and middle).
"""
import numpy as np

from bssfp.bloch import CYCLES, bssfp, hard_pulse, ideal_signal
from bssfp.phantom import load_phantom, results_folder
from bssfp.report import plt, save_figure, save_table


def simulate(ph, theta_deg):
    """Iterate both phase-cycling schemes to steady state for each theta."""
    freq = theta_deg / 360 / ph.TR
    pulse = hard_pulse(ph.FA, 0.0, freq.size)
    return {name: bssfp(freq, [pulse], cycle, ph, iterate=True) for name, cycle in CYCLES.items()}


def main():
    ph, out = load_phantom(), results_folder("S1")
    theta = np.linspace(-360, 360, 721)
    runs, ideal = simulate(ph, theta), ideal_signal(ph)
    save_table(out / "S1_signal_profiles.csv", [
        {"phase_deg": t, "off_resonance_Hz": t / 360 / ph.TR, "magnitude_0_180": a, "magnitude_0_0": b}
        for t, a, b in zip(theta, runs["0:180"].magnitude, runs["0:0"].magnitude)])

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    for name, r in runs.items():
        ax[0].plot(theta, r.magnitude, lw=2, label=name)
        ax[1].semilogy(np.arange(1, r.errors.size + 1) * (r.n_TR // r.errors.size), r.errors,
                       label=f"{name}: {r.n_TR} TRs")
        print(f"S1 {name}: steady state after {r.n_TR} TRs, minimum |S| = {r.magnitude.min():.5f}")
    ax[0].set(xlabel="Phase accumulated per TR (deg)", ylabel="|S| at TE (M0 = 1)", ylim=(0, None),
              xticks=np.arange(-360, 361, 90), title="Signal profile")
    ax[1].set(xlabel="Completed TRs", ylabel="Largest change per cycle", title="Convergence")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.suptitle("S1 | bSSFP signal profile", weight="bold")
    save_figure(fig, out / "S1_signal_profile.png")
    print(f"S1 ideal reference |S| = {ideal:.10f}")
    return {"runs": runs, "theta": theta, "ideal": ideal}


if __name__ == "__main__":
    main()
