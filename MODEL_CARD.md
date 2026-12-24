# RANCH under exact inference — model card

*Written by Claude (Fable 5.2 and Opus 5.6) working with Michael C. Frank. The numbers have not been re-derived by a person.*

`ranch` v0.1.0 · branch `exact-inference-reboot` · **record of December 2026**: settings selected and scored by
cross-validation over participants (`granch_fast/phase1/cv_selection/`, `granch_fast/phase1/joint_scaling/`), from the
grids of jobs 45221411-13 (infants, 2026-09-25/26) and 44122930 + 44981351 (adults, 2026-09-18/24) · companion note:
*RANCH under exact inference*, working note v3.4 (2026-12-24)

## What this is

RANCH is a rational-learner model of habituation and dishabituation (Raz, Cao, Saxe & Frank; eLife reviewed
preprint). A learner watches a stimulus through noisy perceptual samples, infers a Gaussian concept and its
own perceptual noise, and keeps looking in proportion to how informative the next sample is expected to be.
This package computes that model **exactly** — the published implementation approximated its inference on a
five-point random grid, and that approximation turned out to be load-bearing — and it contains the pipeline
that regenerates every number in the companion note from the public data.

Per embedding dimension (three principal components of ResNet-50 embeddings, treated independently):

```
(mu, sigma^2) ~ Normal-inverse-gamma(mu0 = 0, nu, alpha, beta)      the concept
y_k | mu, sigma^2 ~ N(mu, sigma^2)                                  the exemplar shown on presentation k
z_kt | y_k ~ N(y_k, eps^2)                                          the t-th perceptual sample of it
```

The learner infers `eps` (prior N(0.001, sd_eps), truncated to a box); the world draws samples with noise
`sigma_true`. Exemplars and the concept mean integrate out in closed form; the remaining posterior over
(sigma^2, eps) is a fixed quadrature (`ranch.settings.QUADRATURE`). Looking stops by a Luce rule,
P(look away) = w / (value + w), on a decision variable.

## The named configurations (`ranch.canonical`)

| name | world | learner's noise | decision variable | status |
|---|---|---|---|---|
| `CANONICAL` | noisy (`sigma_true` .2 infants, .1 adults) | inferred | **concept EIG**, I(z'; mu, sigma^2 \| data), eps a nuisance — the paper's own equation | the model of record |
| `PUBLISHED_CORRECTED` | noiseless | fixed | realized gain (the published quantity) | the published implementation made exact; coherent, but not the model the paper describes |
| `PUBLISHED_SPEC` | noiseless | inferred | realized gain | the published *specification* under exact inference: degenerate (eps collapses on identical samples; about one sample per stimulus) |
| `TOTAL_EIG_REFERENCE` | noisy | inferred | total EIG, information about (mu, sigma^2, eps) | fails: a familiar stimulus is as informative about eps as a novel one |

Two coherent forms exist — `CANONICAL` and `PUBLISHED_CORRECTED`. What the model is **not**: the published
code's quantity is a *realized* information gain evaluated at the true stimulus, not an expected one, and the
published behaviour depended on the coarse grid.

Canonical parameters: prior nu = 3, alpha = 1, beta = .1 and sd_eps = 1 in both populations; infants
sigma_true = .2, w = 5.2e-6; adults sigma_true = .1, w = 3.2e-5. Other registered decision variables: total EIG
(`mi`), KL between successive joint posteriors over (mu, sigma^2, eps) (`kl`), the **concept KL** between
successive posteriors over (mu, sigma^2) with eps integrated out (`kl_concept`: the realized, backward-looking
counterpart of the concept EIG), surprisal (`surprisal_b`), the published realized gain (`eig_code`).

## Evaluation

The statistic is the one the paper describes: looking time is mapped as LT = a + b x samples (b >= 0) on one part of the
participants and scored on the rest (`ranch.crossval`). Infants: 400 random split halves, 15 condition means. Adults:
10-fold, fitted on nine folds and scored on the tenth, 100 repetitions, 75 condition means (trial type x trial x block
length). R^2 is a squared correlation, so it cannot see a reversed prediction; the signed r is given where it matters.
Settings are selected on Experiment 1 by cross-validated RMSE, and every parameter is carried unchanged to Experiment 2.

| Experiment 1, selected setting | infants RMSE (s) / R^2 | adults RMSE (s) / R^2 |
|---|---|---|
| **concept EIG** (`mi_concept`) | **3.56 / .467** | **.344 / .628** |
| concept KL (`kl_concept`) | 3.61 / .447 | .373 / .540 |
| surprisal (`surprisal_b`) | 3.65 / .422 | .341 / .635 |
| published code's realized gain (`eig_code`) | 4.24 / .135 | .392 / .477 |
| total EIG, including information about eps (`mi`) | 4.35 / .128 | .392 / .479 |
| joint KL, over (mu, sigma^2, eps) (`kl`) | 4.27 / .160 | .393 / .476 |
| no-noise lesion | 4.40 / .066 (r = -.22) | .515 / constant |
| constant | 4.36 / - | .515 / - |
| linear in exposure, no model | 3.77 / .388 | .435 / .330 |
| published model's EIG, stored curves, same statistic | 3.64 / .462 | .330 / .666 |

| Experiment 2, parameters carried over | infants (5 test types): r, R^2, RMSE (s) | adults (18 conditions): r, R^2, RMSE (s) |
|---|---|---|
| **concept EIG** | +.69, .48, 1.54 | +.90, .81, .132 |
| concept KL | +.66, .43, 1.62 | +.89, .79, .136 |
| surprisal | +.68, .46, 1.58 | +.79, .62, .184 |
| realized gain | -.65 (order reversed) | +.51, .26, .256 |
| total EIG | -.22 | +.58, .33, .244 |
| joint KL | +.14 | +.63, .40, .232 |

- **Across the four tests the concept EIG is best or within .01 of the best R^2.** No other variable is.
- **Single tests separate less.** Participant bootstrap of the R^2 difference: infants EIG - surprisal +.05
  [-.04, +.12], EIG - KL +.02 [-.06, +.10]; adults EIG - surprisal -.009 [-.018, .000], EIG - KL +.12 [+.10, +.13]. In
  infant Experiment 2, five points, the EIG's r has the interval [.12, .94]. Adult Experiment 2 has simulation spread only
  (SD of R^2 .02-.04 over runs).
- **Quantities that count information about the learner's own noise fit much worse** (total EIG, joint KL and the realized
  gain), and none of them predicts the infants' order of violations.
- Predicted order in Experiment 2, concept EIG, both populations: animacy > identity > number > pose.
- **Joint scaling** (one regression through the origin for both populations, as in the paper's supplement): the best joint
  RMSE is .997 s with every parameter free and 1.009 s with all shared but w (re-evaluated settings: .983 and .998).
  Letting sd_eps differ gains at most .003 s, so the paper's developmental difference in sd_eps is not supported.

The numbers come from `export_paper_results.py`, the bootstrap from `sherlock/diagnostics/cv_comparisons.py`, the published
row from `sherlock/diagnostics/record_vs_published.py`, joint scaling from `sherlock/diagnostics/joint_scaling_paper.py`.

**Protocol.** *Grid.* Infants: 96 settings x 19-26 thresholds, 8 rollouts of each of the 480 stimulus sequences, 200
simulated samples per test trial, no cap; the stopping time is integrated analytically. Adults: 32 settings x 11-13
thresholds, 96 trajectories each. *Shortlist.* The ten best settings per variable are re-evaluated on fresh seeds (infants 32
rollouts per sequence; adults every one of the 1,180 stimulus pairs x 4). *Record.* The best of them is run on 8 further
independent runs: Exp. 1 as in the shortlist, Exp. 2 with 16 rollouts per sequence (infants) or every one of the 845 pairs
x 12 (adults). **The eight curves are averaged before scoring**: averaging each run's R^2 instead penalizes the noisier
variables. The infant KL, surprisal, total-EIG and joint-KL settings are scored on 400-sample runs, because part of their
expected looking lay beyond 200 samples (22%, 7%, 71%, 35%). At 400 the shares are 0.02%, 0.5%, 33% and 0.4%, so
the total-EIG row remains approximate; the reruns changed no Experiment-1 R^2 by more than .01, and
raised the concept KL's infant Experiment-2 R^2 from .38 to .43.

**The September statistic.** Up to note v3.3 the record scored condition means without holding participants out (infants
.75, adults .89 on 21 condition means, Exp. 2 .51 / .78). Those tables stay in `granch_fast/phase1/` and are pinned by the
golden tests, the infant ones as regenerated with 200 samples (.75 at another setting; Exp. 2 .50). They are not the numbers
to quote.

## Limitations

- **Amplitude.** In its own units the model habituates and dishabituates less than people do (infants: familiar
  looking falls to .92 of its initial value against .57, novel/familiar 1.08 against 1.72; adults .84 and 1.12 against .64
  and 1.31), and the fitted linear map stretches the pattern. R^2 is blind to this. For adults the amplitude depends on the
  prior on the concept variance: at beta = .01 it is close to the adults' (.68 / 1.33), at a small cost in fit
  (exploratory extension scored on the September statistic; tables `*_selfcons_beta.csv`).
- **The adults' first trial.** Familiar looking falls by 8% after the first trial in model units; adults' falls
  by 31%. Neither a weaker prior on the mean (nu < 1) nor a tighter one on the variance fixes it. The same gap
  appears in Exp. 2 as too little looking on trial 1.
- **For infants the data do not separate the good variables** from each other, and a line in exposure (R^2 .39) comes close to
  them (.42-.47).
- **Not robust across the grid.** Median R^2 of the concept EIG over grid settings: .17 (infants) and .26 (adults), against
  .47 and .63 at the selected ones. 84% of infant and 77% of adult settings beat a constant (concept KL 78 / 92%, surprisal
  96 / 74%). Grid settings are single noisy estimates, which lowers their R^2.
- **Embedding scale is not a free choice.** Multiplying the embeddings by c is the same model as dividing
  beta by c^2 and sigma_true, sd_eps, mu_eps and the supports of sigma and eps by c. The record uses the
  tenfold-downscaled embeddings of the published runs; unscaled embeddings give adult-like amplitudes but
  break the Exp. 2 ordering (`sherlock/diagnostics/embedding_scale.py`; run in September under the earlier infant protocol
  and statistic, not repeated).
- **One fitted parameter more than the published model**: the world's sample noise, fitted per population.
- **Selection on the scored data**, as in the paper; Exp. 2 is the out-of-sample test. Infant Exp. 2 has five
  condition means and uses the six stimulus pairs per type of the published analysis.
- **Scope.** Two experiments, one stimulus set (218 stimuli, three principal components of ResNet-50
  embeddings, mu0 = 0: the model is not translation-invariant in embedding space). Parameter values are fitted
  constants, not measurements of infants' or adults' perception. Not a model of individual participants.
- **Numerics are part of the model's behaviour.** Monte-Carlo noise attenuates R^2; a coarse quadrature over
  eps biased the adult fits; six stimulus pairs were not the experiment's 1180. Each of these changed reported
  numbers before it was found (see Corrections). New configurations should be checked against a finer eps
  axis on identical seeds (`sherlock/diagnostics/`).

## Corrections and retractions

1. **The July 2026 note** (first exact-inference analysis): an infant data-handling bug (exposure-phase rows
   included; a non-unique subject key) invalidated its within-subject result and its infant fits; its claim
   that a proper EIG gives zero dishabituation was wrong (the sigma^2 channel is distance-sensitive); its
   "corrected model" used a functional that was not the published code's. Corrected in the August audit (v2).
2. **Retracted 2026-09-15:** "a noisy world revives the described model with the total EIG". The result came
   from a formula slip in our own closed-form EIG (1/2 log E[v] where the entropy needs E[1/2 log v]); fixed,
   the total EIG fails (R^2 .23). The concept EIG — the paper's equation, with eps a nuisance — is what works.
3. **Numerical corrections to the adult results:** v3 (2026-09-17, morning) under-reported them from too few
   rollouts; v3.1 computed them on a 30-node linear eps axis (+.03 in R^2) and on six stimulus pairs (-.06,
   irregular curves, a compressed difference between pose and identity violations); v3.2 is the regeneration on 120 log-spaced nodes and every
   stimulus pair. Infant results were unaffected throughout (the infant cell moves by .005 on the finer axis).
4. **Corrected 2026-09-24: KL "far behind" the concept EIG.** Note v3.2 reported KL at .23 / .30 against the
   concept EIG's .75 / .89 and concluded that the backward-looking quantity fails; this card listed the same KL
   values. That KL was over (mu, sigma^2, eps) and, like the total EIG, contains the update of the learner's
   beliefs about its own noise. The KL over the concept alone fits nearly as well (.66-.70 / .82). The contrast
   was about the object of the information, not about forward- against backward-looking.
5. **Corrected December 2026: the adult cross-validation.** Note v3.3 described the paper's adult statistic as 10-fold
   cross-validation over 75 condition means and gave the concept EIG .83 against the published .905. The folds are over
   participants, and the v2 code fitted on one fold and scored on the other nine. Run that way it reproduces the published
   values (.905, .899); fitted on nine folds and scored on the tenth, as the paper describes, the published EIG scores .666
   and the concept EIG .628.
6. **Corrected December 2026: "the EIG leads surprisal for adults".** This came from averaging the R^2 of single runs, which
   attenuates surprisal more. On averaged curves surprisal is level with the EIG or slightly ahead in adult Experiment 1; the
   EIG is well ahead in Experiment 2.
7. **Corrected December 2026: joint scaling.** Analysis B of note v3.3 used an intercept, which the paper's analysis does not,
   and reported a small sd_eps difference in the paper's direction. With the paper's regression there is none.
8. **Corrected 2026-09-25: "adult intervals too narrow by a factor of two".** That rested on one low seed family. Over eight
   families the within-run bootstrap intervals are about right (1.15 times too narrow).

## Reproducing the results

```bash
# layout: <root>/RANCH_model (this repository), <root>/pkbb_paper_writing, <root>/RANCH_cluster  (or set RANCH_ROOT)
pip install -r requirements-lock.txt && pip install -e . --no-deps     # the record's environment (Python 3.12)
ranch check                                  # the 15 input files hash as pinned in granch_fast/tests/data_manifest.json
cd granch_fast && python -m pytest           # fast suite (130 tests); `-m slow` for the statistical ones
sbatch sherlock/pipeline.sbatch              # the grids and the September-statistic tables
python sherlock/diagnostics/infant_curves.py ...                        # then the December record, in this order; each
python sherlock/diagnostics/{infant,adult}_cv_selection.py ...          # script's docstring gives its arguments and stages
python sherlock/diagnostics/joint_scaling_reeval.py ... && python sherlock/diagnostics/joint_scaling_paper.py ...
python -m ranch figures && Rscript granch_fast/plot_paper_panels.R     # the note's figure data and figures
```

**Cost.** CPU only. One infant setting takes about 5 core-hours (13 minutes on a 24-core node) for all six variables and every
threshold together; one adult setting about 17 core-hours (41 minutes). The whole December record took about 4,300
core-hours, or 7.5 days of one 24-core node: grids 1,040, infant selection and final runs 1,080, adult selection and final
runs 2,020, joint scaling 170. These are allocated core-hours from the cluster's accounting; the breakdown by job is in
`sherlock/logs/timings_2026-12-24.txt`.

**Exporting to the manuscript.** `python export_paper_results.py <paper checkout>` writes everything the manuscript
reads from the model into `<paper checkout>/data/model_results/`: Table 1 (`table1.csv`), every headline number with
its provenance (`results.json`), the bootstrap comparisons between linking variables, the joint-scaling fits, and the
per-setting and figure files in the formats of the v2 manuscript. It reads only the committed record under
`granch_fast/phase1/`, takes about 15 s, and gives the same bytes on a rerun; `README.md` in the output folder
describes each file, and `granch_fast/tests/test_export.py` checks the output. The manuscript's v2 model outputs
are not touched.

Every stochastic stage takes explicit seeds (documented in `ranch.pipeline` / `ranch.selection`); golden
tests pin the tables of record; the pipeline was verified bit-for-bit against the scripts that produced the
earlier results (`sherlock/logs/step3f_verdict_2026-09-17.txt`). The suite passes on Python 3.12 / numpy
1.26 (the cluster, where the record was computed) and on Python 3.13 / numpy 2.5 (a laptop). Continuous integration runs the fast suite on
every push (`.github/workflows/tests.yml`). Install editably: the pipeline reads and writes tables next to the
code. Exploratory scripts at the top level of `granch_fast/` (outside the package and the pipeline) predate
the package and are kept for the record only.

## Data and licence

Input data are read from two public repositories at pinned commits — `GalRaz/pkbb_paper_writing` (human
looking times, the published model's plot data) and `anjiecao/RANCH_cluster` (stimulus pairs) — and the
stimulus embeddings in this repository. The human data belong to the paper's authors. **No licence has been
chosen yet for this repository or the data repositories; until one is, reuse needs the authors' permission.**

## Provenance

The exact-inference analysis, this package and the companion note were produced by an AI assistant (Claude,
Anthropic) working with Michael C. Frank between July and December 2026; the first analysis (July) was audited
independently in August, which corrected it (above); the companion note lists three derivations that a human should still re-derive independently. Contact:
Michael C. Frank. Please cite the paper (Raz, Cao, Saxe & Frank) and this repository.
