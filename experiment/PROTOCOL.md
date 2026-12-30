# Protocol: can a deep, autoencoder-regularised CCA (DCCAE) read a curved relationship that linear CCA cannot?
Pre-registered 2026-12-29, **before the main run**. Everything below was fixed first; results are reported whether or not they hold.

## Question
Two sets of variables (predictors X, targets Y) are two different curved "views" of one hidden quantity. Linear CCA looks for straight-line
agreement. Does (1) linear CCA miss the relationship, (2) does DCCAE find it, (3) does the autoencoder term help compared with plain DCCA,
and (4) what is inside the shared ("separation") space the network learns?

## The world (generator: `gen.py`)
- Hidden shared "sheet" coordinates `s = (a, b)`, uniform on [-1, 1]².
- **X (12 sensors):** a *scroll*: `a` rolled 1.5 turns into a spiral, `b` scales the radius (turns overlap in the x-y plane), a third axis carries `a`
  so that the map `s -> X` is one-to-one. Rotated into 12 dimensions by a random orthonormal matrix.
- **Y (8 sensors):** a *dial*: `b` is the pointer angle (0.95π · b, under one turn), `a` is the pointer length (1 + 0.6a). Rotated into 8 dimensions.
- **Private junk:** X has 2 private latents `u`, Y has 2 private latents `v` (non-linear features of them are mixed in, strength `priv = 0.8` of the core scale);
  they are unrelated to the other view. Plus Gaussian sensor noise 0.15.
- Both views are standardised on the training split. Each replicate has its own random rotations, so replicates are independent *worlds*.
- Design check (done **before** any deep model, on linear CCA only): linear CCA has top test correlation ≈ 0.09 on this world and ≈ 0.98/0.99 on the
  linear control world. The design was chosen so that linear CCA is nearly blind; this was not tuned for any deep method.

## Methods (all see only the paired (X, Y); none see `s`, `u`, `v`)
| name | what it is |
|---|---|
| CCA | closed-form linear CCA, ridge 1e-3, 4 components |
| KCCA-RFF | RBF kernel CCA through 1000 random Fourier features; bandwidth ×{0.5,1,2} of the median heuristic and ridge {1e-2,1e-1} chosen on the validation split |
| DCCA | two 3×128 SiLU MLPs → 4-d embeddings, loss = −(sum of 4 canonical correlations) (Andrew et al. 2013) |
| DCCAE(λ) | DCCA + λ·(MSE reconstruction of X + of Y from their own 4-d embedding, decoders 3×128), λ ∈ {0.1, 1, 10} (Wang et al. 2015) |
| DCCA-linear | DCCA with linear encoders (implementation check: must equal CCA) |
| Teacher | reference only: MLPs trained **with the hidden labels** `s`. Shows what the data permit; not a CCA method |
Same optimiser for every deep method: Adam, lr 1e-3, batch 1000 (or all data if n < 1000), 2000 steps, same init seed per replicate.
Checkpoint = best validation sum-of-correlations (checked every 100 steps) = the standard practitioner's recipe. A *fixed-budget* variant (last step, no early stopping)
is reported alongside. After training, a linear CCA is refit on the train embeddings (standard DCCA practice) and applied to validation/test.

## Data splits
Train n ∈ {300, 1000, 5000}; validation = n (same size, used for early stopping and for KCCA hyper-parameters only); **test = 20 000 fresh pairs** (never touched
during fitting). Replicates: 20 independent worlds for the main grid (replicate ids 1-20). Replicate 101 was used for a plumbing pilot and is excluded.

## Measures (all on the test set)
- **ρ-sum**: the sum of the 4 canonical correlations (max 4; primary). **ρ₁..ρ₄** individually. **top-2**: ρ₁+ρ₂.
- **Sheet probe**: R² of predicting `s` from the X-side embedding (linear probe, and a 10-nearest-neighbour probe fit on train). *Is the shared sheet in the space?*
- **Junk probe**: R² of predicting the private latent `u` from the same embedding (kNN probe). *Does private stuff leak into the shared space?*
- **Train–test gap** of ρ-sum.
- Uncertainty: mean and 95% bootstrap CI over replicates; method comparisons are **paired** by replicate.

## Controls
- **C-linear:** a world where X = A s, Y = B s (+ the same junk and noise). Deep methods must not lose to CCA, and DCCA-linear must match CCA.
- **C-null:** train and validate on pairs with Y rows shuffled (no relationship at all); evaluate on genuine test pairs. Test correlation must stay ≈ 0 while train correlation climbs.
- **C-junk sweep:** private junk strength priv ∈ {0, 0.8, 2.0} at n = 1000, 10 replicates.

## Predictions (thresholds fixed now)
| id | prediction |
|---|---|
| H1 | Linear CCA fails: mean ρ-sum < 0.25 and ρ₁ < 0.2 at every n |
| H2 | DCCA and DCCAE(λ=1) recover the sheet: kNN sheet-probe R² ≥ 0.85 at n = 5000 |
| H3 | The "AE helps generalise" claim: at n = 300 the paired gap DCCAE(λ=1) − DCCA in ρ-sum is > +0.05 with a 95% CI above 0; at n = 5000 the gap is within ±0.05. *(Written knowing a single pilot at n=1000 hinted at a tie.)* |
| H4 | The AE pulls private junk into the shared space: junk-probe R² of DCCAE(λ=10) exceeds DCCA's by > 0.05 at n = 1000, rising with λ |
| H5 | Kernel CCA wins at n = 300 (ρ-sum KCCA > DCCA), deep CCA wins at n = 5000 (DCCA > KCCA) |
| H6 | Linear world: DCCA and DCCAE(λ=1) are within 0.05 ρ-sum of CCA |
| H7 | Null: |test ρ₁| < 0.1 for every method, while deep train ρ₁ > 0.5 (overfitting is visible, honest test stays at zero) |
| H8 | The DCCAE − DCCA gap in sheet-probe R² decreases as junk strength grows (0 → 2.0) |
| H9 | DCCA-linear matches CCA within 0.02 ρ-sum in the linear world |

## Exploratory (not predictions, labelled as such in the article)
Looking inside the space of one replicate: which component carries `a`, which carries `b`, whether a walk across the sheet is a smooth path in the space,
whether the embedding is a one-to-one unrolling, and what the AE term changes.
