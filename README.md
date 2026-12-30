# The Scroll and the Dial: linear CCA vs kernel CCA vs DCCA vs DCCAE

Code for the Medium article *The Scroll and the Dial*. Two sets of variables (12 predictors, 8 targets) are two differently curved views of one hidden 2-D "sheet". Each view also carries private, unshared junk and noise. We ask four methods to find the shared relationship from the pairs alone:

- **linear CCA** (Hotelling 1936)
- **kernel CCA** (random Fourier features)
- **Deep CCA / DCCA** (Andrew et al. 2013)
- **DCCAE**, which is DCCA plus autoencoder reconstruction (Wang et al. 2015)

We then probe what each method's shared space contains.

All data is synthetic. Everything runs on a CPU, using PyTorch and NumPy.

## Main result (20 independent worlds per setting, 20 000 test pairs each)

| sum of 4 test canonical correlations (max 4) | n = 300 | n = 1000 | n = 5000 |
|---|---|---|---|
| linear CCA | 0.03 | 0.06 | 0.09 |
| kernel CCA (RFF) | 2.67 | 2.99 | 3.07 |
| DCCA | 3.19 | 3.69 | 3.80 |
| DCCAE (λ = 1) | 3.34 | 3.72 | 3.79 |

7 of 9 pre-registered predictions held. See [`experiment/PROTOCOL.md`](experiment/PROTOCOL.md) and [`experiment/results/summary.md`](experiment/results/summary.md).

## Run

```bash
cd experiment
pip install numpy scipy scikit-learn torch matplotlib psutil
python design_check.py     # linear CCA on the world before any deep model (design check)
python run_main.py         # main run; resumable; 1 process, 1 thread, below-normal priority
python analyze.py          # scores the pre-registered predictions -> results/summary.md
python fig_concept.py && python fig_cca_idea.py && python fig_results.py && python fig_extra.py   # figures -> ../diagrams
```

The full run (341 models plus the controls) takes several hours on one CPU core. To time a single job first:

```bash
python run_main.py --only "main|n1000|rep14"
```

`safety.py` caps every maths library at one thread and lowers the process priority, so the run can share a laptop.

## Files

- `experiment/gen.py`: the world. A hidden sheet (a, b) seen as a scroll (X) and as a dial (Y), plus private junk and noise. Also a straight-line control world.
- `experiment/core.py`:
  - methods: linear CCA, RFF kernel CCA, DCCA/DCCAE and a label-trained teacher (reference only)
  - metrics and the linear/kNN probes
- `experiment/run_main.py`: the job grid, which writes one record per model to `results/runs.jsonl`.
- `experiment/results/`:
  - raw records (`runs.jsonl`)
  - summary tables
  - saved test embeddings of world 1, used for the probing figures
- `diagrams/`: every figure in the article.

## Notes

- The run was interrupted once and resumed with optimised code. `check_equivalence.py` shows that the new code reproduces the stored results to six decimal places.
- The label-trained teacher ran on 20 worlds at n = 1000 and n = 5000, but only on 5 worlds at n = 300.

MIT licence.
