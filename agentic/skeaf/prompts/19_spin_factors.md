# 19: Spin factors (g*, R_s, spin zeros)

**When:** the calculation has spin-orbit coupling and you want the spin reduction factor of the orbits, or the measured amplitudes or spin zeros are in question.

```
Spin factors of the orbits of <pyskeaf run with orbit outlines (verbose=True)>.
1. If the tables do not exist, propose paoflow.orbit_spin_splitting(outline_file, band, g_s=...) for one band per
   Kramers pair (PAO Hamiltonian of <run>; estimate the time) and WAIT for my go-ahead. Run it for g_s = 2 and for
   <exchange-enhanced values, if known>.
2. qo.spin_splitting(tables=<folder>): g*, |R_s| adiabatic and with the Berry transport, per orbit; the matched peaks;
   the rank test of the measured strength against |R_s| with its permutation baseline; the LK branches.
3. List the predicted spin zeros (|R_s| -> 0) along the rotation, by orbit, and whether the measured branch fades
   there.
Say what the amplitudes can and cannot test (R_T, R_D, curvature, dF/dtheta in torque, per-angle normalisation).
```

**Check:** both levels (adiabatic and Berry transport) are reported; a null rank test is not read as evidence against the calculation; spin zeros are checked against the measured branches.
