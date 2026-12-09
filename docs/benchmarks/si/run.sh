#!/bin/bash
# Si benchmark: bands of pw.x, PAOFLOW and BoltzTraP2 on one k path, and constant-tau Boltzmann
# transport of PAOFLOW and BoltzTraP2.
#
#   bash docs/benchmarks/si/run.sh <work folder>
#   python docs/benchmarks/si/collect.py <work folder>
#
# Copies the case si_bands_transport into the work folder and runs every program there, timed into
# <work folder>/cost.tsv. Set before running:
#   QE              bin folder of Quantum ESPRESSO 7.4.1 (pw.x)
#   MPIRUN          launcher of the MPI that pw.x and mpi4py were built with (default mpirun)
#   NP              MPI processes (default 16)
#   PAOFLOW_PYTHON  python of an environment with PAOFLOW (default python)
#   BTP2_PYTHON     python of an environment with BoltzTraP2 26.3.1 (default python)
set -e
: "${QE:?set QE to the bin folder of Quantum ESPRESSO 7.4.1}"
WORK=$(mkdir -p "${1:?usage: run.sh <work folder>}" && cd "$1" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
MPIRUN=${MPIRUN:-mpirun} NP=${NP:-16}
PAOFLOW_PYTHON=${PAOFLOW_PYTHON:-python} BTP2_PYTHON=${BTP2_PYTHON:-python}
source "$HERE/../timed.sh"
ulimit -s unlimited
export OMP_NUM_THREADS=1

cd "$WORK"
paoflow_gen --example si_bands_transport -d "$WORK"
cp "$HERE/paoflow_si_convergence.py" "$HERE/boltztrap2_si.py" .
: > cost.tsv

# 1. DFT: scf, then the nscf run on the 12x12x12 mesh of the case.
timed $NP "$QE/pw.x" -in scf.in > scf.out
mkdir -p qe_bands nscf24
cp -r silicon.save qe_bands/
cp -r silicon.save nscf24/
timed $NP "$QE/pw.x" -in nscf.in > nscf.out

# 2. PAOFLOW: the driver of the case, with one change: bands() also writes its k path for pw.x.
sed -i "s/fname='bands')/fname='bands', write_QE_path=True)/" main.py
timed $NP "$PAOFLOW_PYTHON" main.py > main.log

# 3. pw.x on that path: the reference bands.
sed "/K_POINTS/,\$d; s/'nscf'/'bands'/; s#pseudo_dir = './'#pseudo_dir = '../'#" nscf.in > qe_bands/bands.in
cat output/kpath.pwscf >> qe_bands/bands.in
(cd qe_bands && timed $NP "$QE/pw.x" -in bands.in > bands.out)

# 4. The nscf run on a 24x24x24 mesh, from which both codes start in the benchmark.
sed "s/12 12 12/24 24 24/; s#pseudo_dir = './'#pseudo_dir = '../'#" nscf.in > nscf24/nscf.in
(cd nscf24 && timed $NP "$QE/pw.x" -in nscf.in > nscf.out)

# 5. PAOFLOW: bands and transport from the 24x24x24 run, and the convergence runs.
timed $NP "$PAOFLOW_PYTHON" paoflow_si_convergence.py > paoflow_si_convergence.log

# 6. BoltzTraP2 from the 12x12x12 and the 24x24x24 runs, for several numbers of star functions
# per k point.
for multiplier in 5 60; do
    timed 1 "$BTP2_PYTHON" boltztrap2_si.py silicon.save output/kpath.pwscf 12_m$multiplier $multiplier
done
for multiplier in 5 20 60; do
    timed 1 "$BTP2_PYTHON" boltztrap2_si.py nscf24/silicon.save output/kpath.pwscf 24_m$multiplier $multiplier
done
