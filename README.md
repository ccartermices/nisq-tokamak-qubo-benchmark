# nisq-tokamak-qubo-benchmark

Code and data for the manuscript

> **Benchmarking variational quantum optimization for a linearized tokamak
> equilibrium inverse problem: basis conditioning, decision robustness, and a
> device-calibrated noise analysis**
> Chao Chen and Xinxin Li

The repository contains the complete, reproducible pipeline behind the paper:
the one-dimensional large-aspect-ratio Grad–Shafranov model, the QUBO/Ising
mapping for the two 4-qubit instances (`poly` and `box`), the VQE benchmarks with
classical baselines, the device-calibrated density-matrix noise projection for
the Tianyan-176 processor, and the scripts that generate every figure and table
in the manuscript.

## Repository layout

```
.
├── plasma_model.py              # Grad–Shafranov model, QUBO/Ising construction, classical solvers
├── vqe.py                       # Ry–CZ ansatz, simulator/hardware VQE, readout mitigation, ZNE
├── config.py                    # Tianyan-176 platform access, topology download, result I/O
├── figures.py                   # shared matplotlib style and figure helpers
├── export_instance_numbers.py   # instance data: A, d, Q, h, J, spectra, gaps  -> results/ppcf_instance_numbers.json
├── _path2_eval.py               # multi-seed VQE over ansatz depth             -> results/path2_eval.json
├── _choose_init.py              # initialization selection for the reported VQE -> results/ppcf_init.json
├── sa_baseline.py               # simulated-annealing baseline                -> results/sa_baseline.json
├── noise_model_projection.py    # device-calibrated readout/ZNE projection     -> results/noise_model_projection.json
├── revision_experiments.py      # corrected-Hamiltonian re-runs               -> results/ppcf_revision_experiments.json
├── supp_experiments2.py         # shot-noise and multi-instance supplements   -> results/suppB_shot_noise.json, results/suppC_instances.json
├── paper_figures.py             # journal/conference figures (fig1 is Fig. 1)  -> figures_journal/
├── paper_figures_ppcf.py        # conditioning and multi-seed figures          -> figures_ppcf/
├── _verify_mapping.py           # independent check of the QUBO -> Ising algebra
├── run_hardware_box.py          # device submission for the box instance (needs Tianyan access)
├── test_real_single.py          # single-circuit device test (needs Tianyan access)
├── find_chain.py, _get_*.py     # device topology/calibration/parameter probes (need Tianyan access)
├── results/                     # all JSON outputs quoted in the paper
├── figures_journal/             # vector (PDF) + PNG versions of the journal figures
├── figures_ppcf/                # Fig. 1 and Fig. 2 of the manuscript
├── paper_journal.tex            # manuscript source
└── paper_journal.pdf            # compiled manuscript
```

## Requirements

Python 3.9+ with

```
numpy
scipy
matplotlib
cqlib>=1.3.11
```

`cqlib` is the SDK of the Tianyan quantum cloud and provides the
`StatevectorSimulator` used by all simulator runs. It is only required at import
time; no credentials are needed for the simulator part.

Install with

```bash
pip install -r requirements.txt
```

## Reproducing the results

Run from the repository root (all paths are relative):

```bash
python export_instance_numbers.py    # instance matrices, spectra, condition numbers
python _path2_eval.py                # VQE over 10 seeds x 4 ansatz depths
python _choose_init.py               # per-instance initialization study
python sa_baseline.py                # simulated-annealing baseline
python noise_model_projection.py     # density-matrix projection (needs the two files above)
python revision_experiments.py       # corrected-Hamiltonian re-runs
python supp_experiments2.py          # shot-noise and multi-instance supplements
python paper_figures.py              # figures_journal/figJ*.pdf|png
python paper_figures_ppcf.py         # figures_ppcf/figP*.pdf|png
python _verify_mapping.py            # consistency check of the Ising mapping
```

The commits in `results/` and the figures in `figures_journal/` and
`figures_ppcf/` are the outputs of exactly these commands, so the pipeline can be
verified by diffing the regenerated JSON/PDF files.

## Hardware scripts

`run_hardware_box.py`, `test_real_single.py` and the `_get_*.py` probes submit
jobs to the Tianyan-176 superconducting processor and require

1. a Tianyan cloud account with a valid API key stored in `apikey.txt` in the
   repository root (one line, plain text), and
2. an allocation of machine time.

These scripts are included for completeness of the device part of the study. The
corrected `poly`/`box` instances were **not** executed on hardware (the machine
time allocation was exhausted); the device enters the paper only through the
calibrated density-matrix noise model in `noise_model_projection.py`, which uses
the downloaded device calibration in `results/tianyan176_full_config.json` and is
cross-checked against the measured earlier run in
`results/exp3_real_hardware.json`.

`apikey.txt` is deliberately absent from the repository; never commit credentials.

## License

No license file is included yet; if you plan to reuse this code, please contact
the corresponding author (2025010005@gdip.edu.cn).
