# 17: Experimental data as raw field sweeps

**When:** the experimentalists sent the measured signal against field (torque, magnetisation or resistance sweeps), one file or column per angle.

```
The raw sweeps are in <paths> (<instrument, quantity, units>; one sweep per angle: <how the angle is encoded>;
temperature <T>; field range <B_min-B_max> T). Read the playbook, Stage 3 (raw field sweeps). The library has no reader
for these files: write the reader and the spectra in projects/<system>/ (inputs as Python arguments) and record every
choice in the header of the canonical CSV.
1. Characterise each sweep: points, field step, gaps pruned inside the window and the fraction of the 1/B window they
   cover, the low-pass limit F ~ B^2/(2 dB) of the sampling at the lowest field. If the experimentalists also sent a
   processed signal, reproduce it from the raw one and report the difference.
2. Background: subtract a smooth polynomial in B inside <window> (state the degree); interpolate on a uniform 1/B grid;
   Hann window; FFT. Where gaps cover more than a few % of the window, also analyse the longest gap-free stretch.
3. Peaks: local contrast and amplitude thresholds (state them), rel_mag (say how it is normalised), tiers
   (strong / medium / weak). Write data/exp_sweep_peaks.csv in the canonical schema (angle_deg, freq_T, rel_mag).
4. Repeat the FFT in field windows <e.g. 5-10, 10-20, 20-B_max T>; give each peak its amplitude per window.
5. Harmonics: peaks within ~1.5 % of twice another peak of the same sweep, the count against chance, and which grow
   faster with field than their parent. Flag them in the CSV.
Report the tables and a diagnostic figure (spectra vs angle); do not compare with the calculation yet.
```

**Check:** every processing choice is in the CSV header; the processed signal (if any) is reproduced; harmonics are flagged before any matching; the raw files were only read.
