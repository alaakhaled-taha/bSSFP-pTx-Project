# bSSFP banding mitigation with parallel transmission (pTx)

Simulation of Wu et al., Magn Reson Med 2026;95:1017-1029 (doi:10.1002/mrm.70106).

## Run

```
pip install -r requirements.txt
python run_all.py
```

This runs everything in about half a minute and writes figures and tables to `results/`.
Each script also runs alone, for example `python s4_alternating.py`.

## Files

| File | What it does |
|---|---|
| `s1_signal_profile.py` | Signal against off-resonance, 0:180 and 0:0 |
| `s2_cp_vs_ptx.py` | CP-mode and ideal pTx, two scans and their SoS (includes the S4 baselines) |
| `s3_tailored_pulses.py` | Ideal P1 and P2, played separately |
| `s4_alternating.py` | Ideal P1:P2, State 1/2, Image 1/2, SoS |
| `s5_sense.py` | Interleaved k-space, SENSE, 1% noise |
| `s6_kt_points.py` | **New:** real 8-channel kT-points pulses, full Bloch simulation |
| `s7_pulse_sequence.py` | **New:** pulse-sequence figures and waveforms (CSV) |
| `check_results.py` | Compares the numbers with our earlier results and with the paper |
| `bssfp/` | Shared code, each function written once: `phantom`, `bloch`, `report`, `acquisition`, `ptx` |
| `data/` | The final phantom and the MATLAB script that makes it |

## What changed from the original codes

**Not changed:** phantom, parameters, Bloch equations, P1/P2 phases, Image 1/2, SENSE, noise
seed, metrics (void threshold 10%). The original files were not edited.

**Changed**

1. The Bloch, metric and plotting functions that were copied in several scripts are now in `bssfp/`.
2. S2, S3 and S5 solve the steady state directly instead of repeating TRs. S1 and S4 still repeat them.
3. The flip-angle map is read as float. The old conventional-pTx script computed in float16, which
   moved its signals by up to 1% of the ideal signal (CoV 0.2735 is now 0.2756).

Compared pixel by pixel with the saved S1 to S4 results, the largest difference is 2e-8 of the ideal
signal, except for the conventional-pTx case in point 3.

**Added:** S6, S7, `check_results.py` and `run_all.py`. Some extra figures of the original scripts
(for example convergence plots of S3 and S4) were not repeated here.

## What S6 simulates, and what it assumes

Simulated: 13 sub-pulses on 8 channels with Gx and Gy blips, off-resonance and relaxation during the
pulse, the P1:P2 steady state, readout and phase-encoding gradients, ADC, k-space and SENSE.

Assumed:

- The 8 transmit maps are synthetic. Their CP-mode sum equals the S2 map. They are not measured maps.
- The phantom is 2D, so the 13 kT-points lie in the kx-ky plane and there is no Gz. The paper is 3D.
- Coil maps and B0 are known exactly, both in the design and in SENSE. This is why our CoV is far
  lower than on the scanner.
- The ADC dwell time (40 us) and gradient lobe times are our choice; the paper does not give them.

## Comparison with the paper

Full table: `results/check/against_paper.csv`.

- Settings and band positions are the same.
- Figure 1D: the levels agree within 4% if the flip angle is 10 deg. At 15 deg they differ (the band
  is 0.022, the paper shows 0.032). The caption gives no flip angle, so 10 deg is our inference.
- Figure 7: the order CP > pTx > P1:P2 is the same, but the values are not
  (paper 0.33, 0.21, 0.19; ours 0.098, 0.090, 0.018). The paper measured a real phantom.
- Flip-angle non-uniformity: paper 44% to about 10% (in vivo); ours 27% to about 2%.
