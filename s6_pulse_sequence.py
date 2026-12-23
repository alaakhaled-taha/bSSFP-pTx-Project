"""S6: the pulse sequence, drawn from the same waveforms that S3 to S5 simulate.

Nothing here is a sketch: RF, Gx, Gy and the ADC samples are the arrays that
are played through the Bloch equations. The phantom is 2D and the pulse is
non-selective, so there is no Gz. Paper: Figure 1A and Figure S2.
"""
import numpy as np

from bssfp.acquisition import DWELL, readout
from bssfp.bloch import C0180
from bssfp.phantom import load_phantom, results_folder
from bssfp.ptx import DT, GAMMA, N_CHANNELS, waveforms
from bssfp.report import plt, save_figure, save_table
from s3_tailored_pulses import tailored_pair

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
FIRST_LINE = 20             # phase-encoding line of the first TR drawn
N_TR = 2


def sequence(ph, designs):
    """Waveforms of N_TR repetitions plus the next pulse; t = 0 is the first pulse centre."""
    rf, grad, adc = [], [], []
    for i in range(N_TR + 1):
        w = waveforms(designs[("P1", "P2")[i % 2]])
        rf.append(w.rf * np.exp(1j * C0180[i % 2]))
        grad.append(w.grad)
        adc.append(np.zeros(w.rf.shape[1], bool))
        if i < N_TR:
            ro = readout(ph, FIRST_LINE + i, w.rf.shape[1] * DT)
            window = np.zeros(ro.grad.shape[1], bool)
            window[ro.samples[0]:ro.samples[-1] + round(DWELL / DT)] = True
            rf.append(np.zeros((N_CHANNELS, window.size), complex))
            grad.append(ro.grad)
            adc.append(window)
    rf, grad, adc = np.hstack(rf), np.hstack(grad), np.concatenate(adc)
    t = (np.arange(adc.size) + 0.5) * DT - designs["P1"].duration / 2
    return t, rf, grad, adc


def tidy(ax, label):
    ax.set_ylabel(label, rotation=0, ha="right", va="center", color=INK)
    ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0)


def draw_sequence(ph, designs, out):
    t, rf, grad, adc = sequence(ph, designs)
    ms = t * 1e3
    fig, ax = plt.subplots(4, 1, figsize=(14, 8), sharex=True, layout="constrained",
                           height_ratios=(1.5, 1, 1, 0.6))
    for channel in rf:
        ax[0].plot(ms, np.abs(channel) * 1e6, color=BLUE, lw=0.9, alpha=0.6)
    top = np.abs(rf).max() * 1e6
    for i in range(N_TR + 1):
        ax[0].text(i * ph.TR * 1e3, top * 1.12, f"{('P1', 'P2')[i % 2]}\n+{(0, 180)[i % 2]}°",
                   ha="center", va="bottom", color=INK, weight="bold")
    ax[0].set_ylim(0, top * 1.6)
    ax[1].plot(ms, grad[0] * 1e3, color=INK, lw=1.2)
    ax[2].plot(ms, grad[1] * 1e3, color=INK, lw=1.2)
    ax[3].fill_between(ms, 0, adc, step="mid", color=ORANGE, lw=0)
    ax[3].set(ylim=(0, 1.7), yticks=[], xlabel="Time from the centre of the first pulse (ms)")
    for i in range(N_TR):
        echo = (i * ph.TR + ph.TE) * 1e3
        ax[3].text(echo, 1.1, f"State {i + 1}, ky line {FIRST_LINE + i}, ADC phase {(0, 180)[i]}°",
                   ha="center", va="bottom", color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1))
        for a in ax:
            a.axvline(echo, color=MUTED, ls=":", lw=1)
    for a, label in zip(ax, ("|RF|, 8 channels\n(µT)", "Gx (mT/m)\nblips + readout", "Gy (mT/m)\nblips + phase enc.", "ADC")):
        tidy(a, label)
    y = top * 0.72
    for x0, x1, name in ((0, ph.TE, "TE = 7.5 ms"), (0, ph.TR, "TR = 15 ms")):
        ax[0].annotate("", (x1 * 1e3, y), (x0 * 1e3 + 1.3, y), arrowprops=dict(arrowstyle="->", color=MUTED))
        ax[0].text(3.0 if x1 == ph.TE else 11, y * 1.04, name, color=INK, va="bottom")
        y *= 0.55
    fig.suptitle("Pulse sequence: single-scan P1:P2 bSSFP, two repetitions (2D phantom, no Gz)", weight="bold")
    save_figure(fig, out / "S6_pulse_sequence.png")
    save_table(out / "S6_sequence_waveforms.csv", [
        {"time_ms": f"{a:.3f}", **{f"RF{c + 1}_uT": f"{abs(r) * 1e6:.4f}" for c, r in enumerate(column)},
         **{f"RF{c + 1}_deg": f"{np.degrees(np.angle(r)) if r else 0:.2f}" for c, r in enumerate(column)},
         "Gx_mT_m": f"{g[0] * 1e3:.4f}", "Gy_mT_m": f"{g[1] * 1e3:.4f}", "ADC": int(s)}
        for a, column, g, s in zip(ms, rf.T, grad.T, adc)])
    return t, rf, grad, adc


def draw_pulses(designs, out):
    fig, ax = plt.subplots(4, 2, figsize=(14, 10), sharex=True, sharey="row", layout="constrained",
                           height_ratios=(2.4, 1.6, 1, 1))
    step = 8.0                          # vertical offset between channels, uT
    for j, name in enumerate(("P1", "P2")):
        w = waveforms(designs[name])
        ms, edge = w.t * 1e3, w.t[-1] * 1e3 + DT * 500
        for c, channel in enumerate(w.rf):
            base = (N_CHANNELS - 1 - c) * step
            ax[0, j].fill_between(ms, base, base + np.abs(channel) * 1e6, step="mid", color=BLUE, lw=0)
        ax[0, j].set_yticks(np.arange(N_CHANNELS) * step, [f"Ch {N_CHANNELS - c}" for c in range(N_CHANNELS)])
        ax[0, j].plot([edge * 1.012] * 2, [0, 5], color=INK, lw=2, clip_on=False)
        ax[0, j].text(edge * 1.02, 2.5, "5 µT", va="center")
        ax[0, j].set_title(f"{name}: {designs[name].duration * 1e3:.2f} ms, peak {designs[name].peak_b1 * 1e6:.1f} µT")
        phase = np.where(np.abs(w.rf) > 0, np.degrees(np.angle(w.rf)), np.nan)
        shown = ax[1, j].imshow(phase, cmap="twilight", vmin=-180, vmax=180, aspect="auto",
                                interpolation="nearest", extent=(0, edge, 8.5, 0.5))
        ax[1, j].set_yticks(range(1, N_CHANNELS + 1))
        for row, g in zip((2, 3), w.grad):
            ax[row, j].plot(ms, g * 1e3, color=INK, lw=1.3)
            ax[row, j].axhline(0, color="#cccccc", lw=0.8, zorder=0)
        ax[3, j].set_xlabel("Time (ms)")
        for a in ax[:, j]:
            a.spines[["top", "right"]].set_visible(False)
    for a, label in zip(ax[:, 0], ("|RF| per channel", "RF phase, by channel", "Gx blips (mT/m)", "Gy blips (mT/m)")):
        a.set_ylabel(label)
    fig.colorbar(shown, ax=ax[1], label="deg")
    fig.suptitle("The two designed kT-points pulses: 13 sub-pulses with gradient blips between them", weight="bold")
    save_figure(fig, out / "S6_kt_pulses.png")

    k = designs["P1"].k
    fig, a = plt.subplots(figsize=(5.6, 5.2), layout="constrained")
    a.plot(*k.T, color=MUTED, lw=1.2, zorder=1)
    a.scatter(*k.T, s=60, color=BLUE, zorder=2)
    for i, (x, y) in enumerate(k):
        a.annotate(str(i + 1), (x, y), (6, 6), textcoords="offset points", color=INK)
    a.set(xlabel="kx (1/m)", ylabel="ky (1/m)", aspect="equal", title="Order of the 13 kT-points")
    a.margins(0.15)
    a.grid(alpha=0.3)
    save_figure(fig, out / "S6_kt_trajectory.png")


def main():
    ph, out = load_phantom(), results_folder("S6")
    designs = tailored_pair().designs
    t, _, grad, _ = draw_sequence(ph, designs, out)
    draw_pulses(designs, out)
    one_tr = (t > -designs["P1"].duration / 2) & (t < ph.TR - designs["P1"].duration / 2)
    net = np.abs(GAMMA * DT * grad[:, one_tr].sum(axis=1)).max()
    blips = np.max([np.abs(waveforms(d).grad).max() for d in designs.values()]) * 1e3
    slew = max(np.abs(np.diff(grad, axis=1)).max(), np.abs(np.diff(waveforms(designs["P1"]).grad)).max()) / DT
    print(f"S6 net gradient moment of one TR: {net:.1e} 1/m (balanced)")
    print(f"S6 largest blip {blips:.2f} mT/m, largest gradient {np.abs(grad).max() * 1e3:.2f} mT/m, "
          f"largest slew rate {slew:.0f} T/m/s")
    return {"net_moment": float(net), "max_gradient_mT_m": float(np.abs(grad).max() * 1e3), "max_slew": float(slew)}


if __name__ == "__main__":
    main()
