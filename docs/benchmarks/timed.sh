# Sourced by the run scripts of the benchmarks. Needs WORK (the work folder), MPIRUN and
# PAOFLOW_PYTHON.
#
# timed <processes> <program> [arguments]: runs the program, under $MPIRUN when processes > 1, and
# appends a line to $WORK/cost.tsv: folder (relative to $WORK), command, processes, wall time (s).
timed() {
    local np=$1 start end
    shift
    start=$(date +%s.%N)
    if [ "$np" -gt 1 ]; then "$MPIRUN" -np "$np" "$@"; else "$@"; fi
    end=$(date +%s.%N)
    printf '%s\t%s\t%s\t%s\n' "$(realpath --relative-to="$WORK" .)" "$(basename "$1") ${*:2}" \
        "$np" "$(awk "BEGIN {print $end - $start}")" >> "$WORK/cost.tsv"
}

# paoflow-gen of the PAOFLOW in $PAOFLOW_PYTHON, which need not be on PATH
paoflow_gen() {
    "$PAOFLOW_PYTHON" -c 'import sys; from PAOFLOW.gen.paoflow_driver import main; sys.exit(main())' "$@"
}
