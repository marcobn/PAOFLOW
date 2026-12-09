# Benchmarks: how they are made

The [benchmark pages](../benchmarks/index.md) compare PAOFLOW with other codes for readers deciding how it performs. This note holds what a developer needs to rerun them or add one. The benchmarks are not part of the automatic tests; they are rerun for a release. The rules for writing the pages and laying out a benchmark are in `.agents/skills/benchmarks/SKILL.md`.

## Layout

Each benchmark is one folder of [`docs/benchmarks`](https://github.com/marcobn/PAOFLOW/tree/develop/docs/benchmarks), beside the pages it feeds:

| Folder | Pages | Cases it starts from |
| --- | --- | --- |
| `si/` | Band structure, Boltzmann transport | `si_bands_transport` |
| `al/` | Landauer transmission | `al_bulk_landauer`, `alh_junction_landauer` |

A benchmark folder holds:

| File | Content |
| --- | --- |
| `run.sh` | Every run of the benchmark, in order, in a work folder given as its argument. It copies the cases there with `paoflow-gen --example`, so the folder holds only the inputs the cases lack |
| other inputs | Drivers and inputs that are not in a case: `paoflow_si_convergence.py`, `boltztrap2_si.py`; the `pwcond.x` inputs `*.cond.in`, and `lead_blocks_inputs.py` with `run_lead_blocks.sh` for the longer junction cells |
| `collect.py` | Reduces the output of the work folder to `data/` |
| `figures.py` | Draws the figures of the pages from `data/` into `docs/_static/images/benchmarks/` and prints every number the pages quote |
| `data/` | Not in the repository (see below): the curves of the figures and `cost.tsv` |

`docs/benchmarks/timed.sh` holds the timing function of the run scripts, and `docs/benchmarks/common.py` the data download, the readers of Quantum ESPRESSO output and the figure style.

## Running a benchmark

The run scripts take every program from variables, so they run on any machine:

| Variable | Meaning | Default |
| --- | --- | --- |
| `QE` | bin folder of Quantum ESPRESSO 7.4.1 | required |
| `QE65` | bin folder of a serial Quantum ESPRESSO 6.5 (`al/` only) | required |
| `MPIRUN` | the MPI launcher that `pw.x` and `mpi4py` were built with | `mpirun` |
| `NP` | MPI processes | 16 |
| `PAOFLOW_PYTHON` | python of an environment with PAOFLOW | `python` |
| `BTP2_PYTHON` | python of an environment with BoltzTraP2 26.3.1 (`si/` only) | `python` |

```bash
bash docs/benchmarks/si/run.sh /scratch/bench_si           # in a job of one node
python docs/benchmarks/si/collect.py /scratch/bench_si
python docs/benchmarks/si/figures.py
```

`pwcond.x` is that of Quantum ESPRESSO 6.5 because the `pwcond.x` of 7.4.1 and 7.6 stops in `hev_ab` on the PWCOND example of the QE distribution, which 6.5 reproduces to all printed digits.

## Timing

`run.sh` times every program it runs (`timed` in `timed.sh`) and writes one line per run to `cost.tsv` in the work folder: folder, command, processes, wall time in s. Every program runs with `OMP_NUM_THREADS=1`. The "Cost of the runs" tables of the pages are read from this file.

The PAOFLOW transport run is one of ten in `paoflow_si_convergence.py`, so its time on the page comes from the PAOFLOW timing report of that run, not from `cost.tsv`. Its time on the band page is the sum of the report's steps up to the bands.

The data published now come from the scripts before they took their programs from variables, run once for the results and once more for the times. The two runs agreed: identically for `pwcond.x` and the PAOFLOW transmission, within $3\times10^{-6}$ eV for the bands and within $4\times10^{-5}$ relative for the BoltzTraP2 conductivity. The present scripts have not been run yet.

## Data

The `data/` folder of a benchmark is the archive `<benchmark>-vN.tar.gz` of the GitHub release `benchmarks`, pinned by its checksum in `docs/benchmarks/data.json`. `figures.py` downloads and extracts it when `data/` is missing. After a rerun:

```bash
python docs/benchmarks/common.py pack si 2      # writes si/si-v2.tar.gz, pins it in data.json
gh release upload benchmarks docs/benchmarks/si/si-v2.tar.gz --repo marcobn/PAOFLOW
```

Commit `data.json` together with the scripts and the pages that the new data belong to, so that the pin and the scripts that made the data stay in one commit. A published archive is never replaced: a rerun gets the next version.
