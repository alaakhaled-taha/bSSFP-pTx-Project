"""Run the whole project in order (about half a minute): python run_all.py"""
import time

import check_results
import s1_signal_profile
import s2_cp_vs_ptx
import s3_tailored_pulses
import s4_alternating
import s5_sense
import s6_kt_points
import s7_pulse_sequence

STAGES = (s1_signal_profile, s2_cp_vs_ptx, s3_tailored_pulses, s4_alternating,
          s5_sense, s6_kt_points, s7_pulse_sequence)

if __name__ == "__main__":
    start = time.time()
    results = {f"s{i}": stage.main() for i, stage in enumerate(STAGES, 1)}
    check_results.main(results)
    print(f"Finished in {time.time() - start:.0f} s. Figures and tables are in results/.")
