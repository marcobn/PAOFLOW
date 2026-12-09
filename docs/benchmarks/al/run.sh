#!/bin/bash
# Al benchmark: Landauer transmission of the perfect Al wire (case al_bulk_landauer) and of the
# Al-H-Al junction (case alh_junction_landauer) with PAOFLOW and with pwcond.x.
#
#   bash docs/benchmarks/al/run.sh <work folder>
#   bash docs/benchmarks/al/run_lead_blocks.sh <work folder>     (optional, after this script)
#   python docs/benchmarks/al/collect.py <work folder>
#
# Copies the two cases into <work folder>/al5 and <work folder>/alh and runs every program there,
# timed into <work folder>/cost.tsv. Set before running:
#   QE              bin folder of Quantum ESPRESSO 7.4.1 (pw.x)
#   QE65            bin folder of Quantum ESPRESSO 6.5 (pw.x, pwcond.x), serial build
#   MPIRUN          launcher of the MPI that pw.x and mpi4py were built with (default mpirun)
#   NP              MPI processes (default 16)
#   PAOFLOW_PYTHON  python of an environment with PAOFLOW (default python)
# pwcond.x is that of QE 6.5: the pwcond.x of QE 7.4.1 and 7.6 stops in hev_ab on the PWCOND
# example of the QE distribution, which 6.5 reproduces. Its scf runs are therefore repeated with
# pw.x 6.5 (the total energies agree with 7.4.1 to 1e-8 Ry).
set -e
: "${QE:?set QE to the bin folder of Quantum ESPRESSO 7.4.1}"
: "${QE65:?set QE65 to the bin folder of Quantum ESPRESSO 6.5}"
WORK=$(mkdir -p "${1:?usage: run.sh <work folder>}" && cd "$1" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
MPIRUN=${MPIRUN:-mpirun} NP=${NP:-16}
PAOFLOW_PYTHON=${PAOFLOW_PYTHON:-python}
source "$HERE/../timed.sh"
ulimit -s unlimited
export OMP_NUM_THREADS=1

cd "$WORK"
paoflow_gen --example al_bulk_landauer -d "$WORK/al5"
paoflow_gen --example alh_junction_landauer -d "$WORK/alh"
: > cost.tsv

# PAOFLOW: scf and nscf runs of each case, then its driver, unchanged
for prefix in al5 alh; do
    cd "$WORK/$prefix"
    timed $NP "$QE/pw.x" -in scf.in > scf.out
    timed $NP "$QE/pw.x" -in nscf.in > nscf.out
    timed $NP "$PAOFLOW_PYTHON" main.landauer.py > main.landauer.log
done

# PAOFLOW with longer blocks along the wire: the junction with lead blocks of four atoms instead
# of three, and the perfect wire with the cell doubled (a principal layer of ten atoms)
cd "$WORK"
sed "s/^LEAD_LAYERS = 3/LEAD_LAYERS = 4/; s/^OUTPUTDIR = 'output'/OUTPUTDIR = 'output_4_layers'/" \
    alh/main.landauer.py > alh/main.landauer_4_layers.py
sed "s/^DOUBLINGS = 0/DOUBLINGS = 1/; s/^OUTPUTDIR = 'output'/OUTPUTDIR = 'output_doubled'/" \
    al5/main.landauer.py > al5/main.landauer_doubled.py
(cd alh && timed $NP "$PAOFLOW_PYTHON" main.landauer_4_layers.py > main.landauer_4_layers.log)
(cd al5 && timed $NP "$PAOFLOW_PYTHON" main.landauer_doubled.py > main.landauer_doubled.log)

# pwcond.x, serial, in pwcond/: the production energy grid (901 points, that of the PAOFLOW runs)
# and a coarse grid with a larger two-dimensional basis (ewind, epsproj) that checks the
# convergence of pwcond.x itself, the four runs side by side
mkdir -p pwcond
cp al5/scf.in pwcond/al5.scf.in
cp alh/scf.in pwcond/alh.scf.in
cp alh/*.UPF "$HERE"/*.cond.in pwcond/
cd pwcond
for prefix in al5 alh; do
    timed 1 "$QE65/pw.x" -in $prefix.scf.in > $prefix.scf.out
done
for name in al5 alh al5_tight alh_tight; do
    timed 1 "$QE65/pwcond.x" -in $name.cond.in > $name.cond.out &
done
wait
