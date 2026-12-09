---
name: benchmarks
description: "Add, rerun or write up a benchmark of PAOFLOW against another code (docs/benchmarks/): the benchmark folder with its run script, the data archive of the release benchmarks, and the page that compares results and run times. Use when: adding a benchmark against any software, rerunning one, reporting new timings or results, or revising, reviewing or shortening a benchmark page or docs/internals/benchmarks.md."
user-invocable: true
---

# Benchmarks

A benchmark has two readers. The page is for a user, a prospective user, or someone curious how PAOFLOW performs next to other software. The benchmark folder is for the developer who reruns it at the next release, possibly on another machine and with the other code harder to install. `docs/internals/benchmarks.md` describes the layout, the variables of the run scripts and the data commands; read it before starting.

## Adding a benchmark

1. **Choose the case.** Start from a case of `examples/cases` and give every code the same DFT calculation. Choose the settings that make the comparison fair: converged for both codes, each code with its defaults unless a page explains why not.
2. **Write the folder** `docs/benchmarks/<benchmark>/` (see "What is kept where"):
   - `run.sh <work folder>` runs everything in order: it copies the case with `paoflow_gen --example <case> -d "$WORK"`, applies any change to a driver with `sed`, and runs every program through `timed` from `../timed.sh`. Programs come from variables (`QE`, `MPIRUN`, `NP`, `PAOFLOW_PYTHON`, one variable per other code); a missing required variable stops the script with a message. Copy the head of `si/run.sh`.
   - the inputs the case lacks: drivers of the other code, its input files, generators of extra cells.
   - `collect.py <work folder>` reduces the outputs to `data/` (curves on one energy scale, single precision where seven digits suffice) and copies `cost.tsv`.
   - `figures.py` draws the figures from `data_folder('<benchmark>')` with the style of `common.py` and prints every number the page quotes.
3. **Run, collect, draw.** The run is done when `figures.py` writes the PNGs and prints the numbers from the new `data/`.
4. **Publish the data.** `python docs/benchmarks/common.py pack <benchmark> <version>` writes the archive and pins it in `data.json`. Uploading it to the release `benchmarks` publishes it: ask the developer before running `gh release upload`. A published archive is never replaced; a rerun gets the next version.
5. **Write the page** `docs/benchmarks/<page>.md` by the rules below, and add it to the toctree and the table of `index.md`, its codes to the version table, and its folder to the layout table of the internals note.

The benchmark is done when `figures.py` runs from a fresh clone (with the archive uploaded), every number on the page is one it prints, and the page passes "Done" below.

## What is kept where

| What | Where | Why |
| --- | --- | --- |
| The page and its PNGs (`docs/_static/images/benchmarks/`) | repository | Read the Docs renders them and cannot run a benchmark |
| `run.sh`, the extra inputs, `collect.py`, `figures.py` | repository | Small text that is reviewed in pull requests, and the recipe for the next rerun |
| `data.json`, the pin of each archive | repository | Ties the data to the scripts that made them: change both in one commit |
| `data/`: the reduced curves and `cost.tsv` | archive `<benchmark>-vN.tar.gz` of the release `benchmarks` | Not cheap to remake (hours of a node, an old build of another code), needed for every figure fix, the baseline of the next rerun; kept out of the git history |
| Raw output: `.save` folders, wavefunctions, `*.out`, logs, `output/` | nowhere | Large, and `run.sh` remakes it |
| Builds or binaries of any code, scheduler headers (`#SBATCH`), host paths, environment names, separate timing wrappers | nowhere | Belong to one machine; versions are named on the page, programs come from variables, `timed` times the run itself |

`docs/benchmarks/*/data/` and the archives are git-ignored.

## The page

The reader wants three things: how close the results are, why they differ where they do, and how long each code takes. They will not rerun the benchmark. Every sentence answers one of those three questions; anything else goes to the internals note or is left out. Prose style, readability and jargon follow `.agents/skills/learn/SKILL.md`.

| Content | Place |
| --- | --- |
| The agreement, with numbers; why the codes differ; what it means for the reader's own calculation | the page |
| The settings that make the comparison fair or explain a difference (same DFT inputs, meshes, smearing, a cutoff inside the other code) | the page, in "What is compared" |
| Code versions | the version table of `index.md`, version numbers only |
| One wall time per code (see "Timing") | the page, last section "Cost of the runs" |
| The machine: CPU model, cores, one thread per process | one sentence in `index.md` |
| How the runs are made, the scripts and folders, how to rerun, checks that a rerun reproduces the page | `docs/internals/benchmarks.md` |

### Timing

Report the wall time of the whole run that produces the result shown, one row per code, with the number of processes. The run of a PAOFLOW driver is one number: its steps (projections, Hamiltonian, interpolation, ...) are part of how PAOFLOW computes that property, and the reader does not know them. When one script computes several results, give the time of the result on that page and say in a few words what it includes. The DFT runs that every code shares go in one row.

The benchmarks report run time only, and every code ran under the same conditions on one machine. The reader takes for granted that times change with the machine, the build and the settings.

### Co-location

A number that checks a result sits beside that result, in the sentence or table that states it. A check that cannot sit there (a rerun reproducing the page, a timing run agreeing with the result run) goes to the internals note.

### Left out

Facts that git, the job logs or the developers already hold stay out of both the page and the internals note: run dates, commit hashes, queue and node conditions, other users' jobs, and caveats that a number depends on its conditions.

### Done

The page is done when every sentence answers one of the reader's three questions, every timing row is one whole run of one code, and nothing in it names a run script, a job, a date or memory use.
