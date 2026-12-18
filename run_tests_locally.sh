#!/usr/bin/env bash
# Run locally the integration tests that CI (.github/workflows/ci.yaml) runs on a pull request,
# with the same release assets. Run from the repository root in an activated env, e.g.
#   conda activate paoflow && ./run_tests_locally.sh            # all suites
#   ./run_tests_locally.sh qe transport                          # only these suites
# Suites: projections qe transport elphon.
# Assets are downloaded once, checked against their sha256 and cached in ~/.cache/paoflow/.
# Keep TAG and the sha256 values in step with ci.yaml.
set -u
cd "$(dirname "$0")"

ALL='projections qe transport elphon'
SELECTED=" ${*:-$ALL} "
for s in $SELECTED; do
  case " $ALL " in *" $s "*) ;; *) echo "Unknown suite '$s'. Choose from: $ALL" >&2; exit 2 ;; esac
done
want() { [[ $SELECTED == *" $1 "* ]]; }

TAG=integration-assets-v1
R=https://github.com/marcobn/PAOFLOW/releases/download/$TAG

for kind in QE_TEST TRANSPORT PROJECTION ELPHON; do
  export "PAOFLOW_${kind}_ASSET_VERSION=$TAG"  # only names the cached tarball
done
export PAOFLOW_QE_TEST_ASSET_URL=$R/qe_test_assets.tar.gz
export PAOFLOW_QE_TEST_ASSET_SHA256=8df1eb33fbf48d3ec18fca15310f5539b94faa51a31504eec96c58513babcd83
export PAOFLOW_TRANSPORT_ASSET_URL=$R/transport_test_assets.tar.gz
export PAOFLOW_TRANSPORT_ASSET_SHA256=bccba698d0e39b44a61fc650bf2fee286d06068fc5a132baf5a1088a2f95cd4c
export PAOFLOW_PROJECTION_ASSET_URL=$R/projection_test_assets.tar.gz
export PAOFLOW_PROJECTION_ASSET_SHA256=fe191171084b90f1212b4daa3c5bde12fd39f1bcb0a591831bcab9e75a791270
export PAOFLOW_ELPHON_ASSET_URL=$R/elphon_test_assets.tar.gz
export PAOFLOW_ELPHON_ASSET_SHA256=2a09dbbcad7af08411d61381e608b922072ba464022fc989a69336260d6ff34b

# CI's matrix leaves out qe example12 and example13
QE=(01 02 03 04 05 06 07 08 09 10 11 14 15)
TRANSPORT=(01 02)
total=0
want projections && total=$((total + 1))
want qe && total=$((total + ${#QE[@]}))
want transport && total=$((total + ${#TRANSPORT[@]}))
want elphon && total=$((total + 3))  # the 3 elphon groups below
n=0
SECONDS=0
failed=()
run() {  # run <job name> <pytest args...>; keeps going after a failure, like CI's fail-fast: false
  local name=$1; shift
  n=$((n + 1))
  printf '=== [%d/%d] %s (elapsed %dm%02ds)\n' "$n" "$total" "$name" $((SECONDS / 60)) $((SECONDS % 60))
  python -m pytest "$@" || failed+=("$name")
}

want projections && run projection-tests tests/integration/projections -m integration -v --durations=10

want qe && for e in "${QE[@]}"; do
  run "qe example$e" "tests/integration/qe/test_qe_examples.py::test_qe_example[example$e]" -v
done

want transport && for e in "${TRANSPORT[@]}"; do
  run "transport example$e" \
    "tests/integration/transport/test_transport_examples.py::test_transport_example[example$e]" -v
done

if want elphon; then
  E=tests/integration/elphon
  run "elphon core" $E/test_dfpt_coupling_parity.py $E/test_irreducible_wedge.py \
    $E/test_long_range_sic.py $E/test_pao_electrons_integration.py \
    -m "integration and not slow" -v --durations=10
  run "elphon workflows" $E/test_example_workflows.py -m "integration and not slow" -v --durations=10
  run "elphon arpes" $E/test_arpes_self_energy.py -m "integration and not slow" -v --durations=10
fi

echo
printf 'Finished %d groups in %dm%02ds.\n' "$n" $((SECONDS / 60)) $((SECONDS % 60))
if [ ${#failed[@]} -eq 0 ]; then
  echo 'All selected CI integration jobs passed.'
else
  printf 'FAILED: %s\n' "${failed[@]}"
  exit 1
fi
