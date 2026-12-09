#!/bin/bash
# Lead-block test of the Al benchmark: longer Al-H-Al junctions and perfect wires, each with a
# range of lead-block lengths (PAOFLOW), and the junctions of 16 and 22 Al atoms with pwcond.x.
#
#   bash docs/benchmarks/al/run_lead_blocks.sh <work folder>
#
# Runs in <work folder>/lead_blocks, after run.sh in the same work folder (it takes the driver of
# alh/ and the five-atom lead of pwcond/), and needs the same variables as run.sh. Every block
# length is a new run of the driver: one PAOFLOW object holds one partition.
set -e
: "${QE:?set QE to the bin folder of Quantum ESPRESSO 7.4.1}"
: "${QE65:?set QE65 to the bin folder of Quantum ESPRESSO 6.5}"
WORK=$(cd "${1:?usage: run_lead_blocks.sh <work folder>}" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
MPIRUN=${MPIRUN:-mpirun} NP=${NP:-16}
PAOFLOW_PYTHON=${PAOFLOW_PYTHON:-python}
source "$HERE/../timed.sh"
ulimit -s unlimited
export OMP_NUM_THREADS=1

mkdir -p "$WORK/lead_blocks"
cd "$WORK/lead_blocks"
"$PAOFLOW_PYTHON" "$HERE/lead_blocks_inputs.py"
CELLS="alh16 alh22 al22 alh30 al30"
for prefix in $CELLS; do
    cp ../alh/*.UPF $prefix/
done

# block lengths (atoms) of each cell; a cell with M ideal atoms on each side allows up to M
layers() {
    case $1 in
    alh16) echo 3 4 5 6 7 ;;
    alh22 | al22) echo 3 4 5 6 7 8 9 10 ;;
    *) echo 6 8 9 10 11 12 14 ;;
    esac
}
# landauer <block length> <tag of the output folder> [extra sed expression for the driver]
landauer() {
    sed "s/^LEAD_LAYERS = 3/LEAD_LAYERS = $1/; s/^OUTPUTDIR = 'output'/OUTPUTDIR = 'output_$2'/; $3" \
        main.landauer.py > main.landauer_$2.py
    timed $NP "$PAOFLOW_PYTHON" main.landauer_$2.py > main.landauer_$2.log
}

# PAOFLOW
for prefix in $CELLS; do
    cd "$WORK/lead_blocks/$prefix"
    timed $NP "$QE/pw.x" -in scf.in > scf.out
    timed $NP "$QE/pw.x" -in nscf.in > nscf.out
    for n in $(layers $prefix); do
        landauer $n $n
    done
done
# the broadening of the Green's functions ten times smaller (0.05 meV)
cd "$WORK/lead_blocks"
(cd alh30 && landauer 8 8_delta "s/901, 0.0005/901, 0.00005/")
(cd al30 && landauer 10 10_delta "s/901, 0.0005/901, 0.00005/")

# pwcond.x (QE 6.5, serial) for the junctions of 16 and 22 Al atoms, with the five-atom wire of
# run.sh as the lead; the 901 energies in four runs side by side for each junction
for prefix in alh16 alh22; do
    mkdir -p pwcond/$prefix
    cp $prefix/scf.in $prefix/cond?.in $prefix/*.UPF pwcond/$prefix/
    cp -r ../pwcond/al5.save ../pwcond/al5.xml pwcond/$prefix/
    (cd pwcond/$prefix && timed 1 "$QE65/pw.x" -in scf.in > scf.out) &
done
wait
for prefix in alh16 alh22; do
    for i in 0 1 2 3; do
        (cd pwcond/$prefix && timed 1 "$QE65/pwcond.x" -in cond$i.in > cond$i.out) &
    done
done
wait
