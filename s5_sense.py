"""S5: interleaved k-space of the ideal P1:P2 states and SENSE separation.

Paper: Figure 2 and Figure 6. The paper separates the images with
slice-GRAPPA; SENSE solves the same half-FOV overlap with known coil maps.
"""
import numpy as np

from bssfp.acquisition import add_noise, interleave, receive_maps, sense
from bssfp.bloch import ideal_signal
from bssfp.phantom import load_phantom, results_folder, to_image
from bssfp.report import (measure, plt, print_table, save_figure, save_table, sum_of_squares)
from s3_tailored_pulses import ideal_pair
from s4_alternating import alternate

NOISE = 0.01


def main():
    ph, out = load_phantom(), results_folder("S5")
    ideal, maps = ideal_signal(ph), receive_maps(ph.n)
    truth = alternate(ph, ph.b0["linear"][ph.mask], ideal_pair(ph, ph.b0["linear"][ph.mask]))
    kspace = interleave(to_image(truth["State 1"], ph.mask), to_image(truth["State 2"], ph.mask), maps)
    aliased = np.fft.ifft2(kspace)
    clean = sense(aliased, maps)
    noisy = sense(np.fft.ifft2(add_noise(kspace, NOISE, ideal)), maps)
    error = max(np.max(np.abs(img[ph.mask] - truth[f"Image {i + 1}"])) for i, img in enumerate(clean))
    images = {"Image 1": np.abs(clean[0]), "Image 2": np.abs(clean[1]),
              "SoS, no noise": sum_of_squares(*clean), f"SoS, {NOISE:.0%} noise": sum_of_squares(*noisy)}
    rows = [{"image": name, **measure(img[ph.mask], ideal)} for name, img in images.items()]
    save_table(out / "S5_metrics.csv", rows)
    print(f"S5 largest error of the separated images: {error / ideal:.1e} of the ideal signal")
    print_table(rows)

    fig, ax = plt.subplots(1, 6, figsize=(17, 3.4), layout="constrained")
    panels = {"Coil 1, aliased": np.abs(aliased[0]),
              "All coils, aliased": np.sqrt(np.sum(np.abs(aliased) ** 2, axis=0)), **images}
    for a, (name, img) in zip(ax, panels.items()):
        handle = a.imshow(img / ideal, cmap="gray", vmin=0, vmax=1.4)
        a.set_title(name, fontsize=10)
        a.axis("off")
    fig.colorbar(handle, ax=ax, shrink=0.8, label="|S| / ideal")
    fig.suptitle("S5 | Half-FOV overlap and SENSE separation (ideal pulses)", weight="bold")
    save_figure(fig, out / "S5_sense.png")
    return {"rows": rows, "error": error / ideal}


if __name__ == "__main__":
    main()
