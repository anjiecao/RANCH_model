"""Named configurations. Team decision (MCF, 2026-09-14): the CANONICAL RANCH is the model
the paper describes -- noisy glimpses, a learner that infers its noise level, and the
forward-looking EIG -- not the corrected published implementation. The other two are kept
as named references: what was published (degenerate under exact inference) and its
corrected form (realized gain in a clean world).

2026-09-15/16: the EIG in that decision is the CONCEPT EIG, I(z; mu, sigma^2 | data) with eps
marginalized as a nuisance -- which is the paper's own equation for EIG (expected KL between
successive posteriors over (mu, sigma)) computed exactly. The total EIG (including
information about eps) was what the retracted 2026-09-14 result had been credited to; under
the correct formula it does not reproduce the phenomena (infants R2 .23, dis 1.03), while the
concept EIG does (infants .75 +/- .03 on 32 fresh rollouts, adults .64-.73 on 64, Exp-2
.51/.61 with the correct orderings; noisy-world study of 2026-09-16). Confirmed by MCF
(2026-09-16): the canonical variable is the concept EIG, and world noise may differ between
infants and adults, so each population is pinned at its own best cell (infants
sigma_true .2 / sd_eps 1, adults .1 / .5).

2026-09-17: the adult cell is the one selected by the shortlist protocol (plan §0 #14: the 16-rollout
grid cannot rank its own best cells; the 10 best per rule are re-evaluated at 512 rollouts per pair,
the best of them reported on independent seeds): V3 a1 b0.1, sd_eps .5, sigma_true .1, w 1e-4 --
the same prior as the infants' -- R2 .851 [.794, .878], Exp-2 .787 [.742, .815]. The grid-argmax
cell of the morning (V1, w 3.2e-5) is fifth on the re-evaluated shortlist (.775).

2026-09-18/20: the adult cell was regenerated after two numerical problems were found in that record (a 30-node
linear eps axis that parked the eps posterior between two nodes; six of the experiment's 1180 stimulus pairs):
on 120 log-spaced eps nodes and every stimulus pair the shortlist protocol selects V3 a1 b0.1, sd_eps 1,
sigma_true .1, w 3.2e-5 -- R2 .890 [.853, .907], Exp-2 .778 [.710, .813] (settings.QUADRATURE, pipeline.PAIRS;
job 44122930). The adult numbers of the paragraphs above are superseded; the infant ones stand.

2026-12-17/24: both cells are now selected by the statistic the paper describes, cross-validation over participants
(ranch.crossval; infants split halves, adults 10-fold), and scored on the average of 8 independent runs. Same prior and
noise belief in both populations, as before; the infants' threshold moves from 1e-5 to 5.2e-6 (their grid was extended
downwards and simulates 200 samples without a cap), the adult cell is unchanged. All fit numbers above are superseded:
see MODEL_CARD.md and granch_fast/phase1/cv_selection/.
"""
from dataclasses import dataclass

from .config import Prior, LearnerNoise, Quadrature, Model
from .decision import EIG, EIGConcept, RealizedGain


@dataclass(frozen=True)
class NamedConfiguration:
    name: str
    model: Model                 # infant prior + noise belief
    sigma_true: float            # infant world noise
    variable: object             # the decision variable driving looking
    w_infants: float
    w_adults: float
    adult_model: Model           # adult prior + noise belief
    adult_sigma_true: float      # adult world noise (may differ from the infants': MCF, 2026-09-16)
    note: str


CANONICAL = NamedConfiguration(
    name="canonical: noisy world + inferred eps + concept EIG (eps a nuisance)",
    model=Model(Prior(0.0, 3.0, 1.0, 0.1, (0.001, 1.5)), LearnerNoise.inferred(1e-3, 1.0, (1e-3, 1.2)),
                quadrature=Quadrature(n_sigma=80, n_eps=30)),
    sigma_true=0.2, variable=EIGConcept, w_infants=5.179474679e-6, w_adults=10 ** -4.5,
    adult_model=Model(Prior(0.0, 3.0, 1.0, 0.1, (0.001, 1.5)), LearnerNoise.inferred(1e-3, 1.0, (1e-3, 1.2)),
                      quadrature=Quadrature(n_sigma=80, n_eps=120, spacing="log")),     # settings.QUADRATURE["adults"]
    adult_sigma_true=0.1,
    note="each population at its own best cell (MCF, 2026-09-16: world noise may differ between populations): "
         "selected by cross-validation over participants, scored on the average of 8 independent runs (December 2026 record, "
         "granch_fast/phase1/cv_selection). Infants sigma_true .2 / w 5.2e-6 -> split-half R2 .467, RMSE 3.56 s (hab .92 dis "
         "1.08); adults sigma_true .1 / w 3.2e-5 -> 10-fold R2 .628, RMSE .344 s (hab .84 dis 1.12). Carried to Exp 2: R2 .48 "
         "/ .81, animacy > identity > number > pose in both. The beta < .1 and nu < 1 extensions did not beat the adult cell "
         "on the September statistic")

TOTAL_EIG_REFERENCE = NamedConfiguration(
    name="reference: noisy world + inferred eps + total EIG (information about eps included)",
    model=Model(Prior(0.0, 3.0, 1.0, 0.1, (0.001, 1.5)), LearnerNoise.inferred(1e-3, 0.5, (1e-3, 1.2)),
                quadrature=Quadrature(n_sigma=80, n_eps=30)),
    sigma_true=0.1, variable=EIG, w_infants=4.6e-4, w_adults=3.2e-3,
    adult_model=Model(Prior(0.0, 10.0, 1.0, 0.1, (0.001, 1.5)), LearnerNoise.inferred(1e-3, 0.5, (1e-3, 1.2)),
                      quadrature=Quadrature(n_sigma=80, n_eps=30)),
    adult_sigma_true=0.1,
    note="the configuration the retracted 2026-09-14 finding was credited to: with the correct formula, "
         "infants R2 .23 (dis 1.03), adults .23, Exp-2 .04/.28 -- the familiar supplies information about eps too")

PUBLISHED_CORRECTED = NamedConfiguration(
    name="published implementation, corrected: noiseless world + fixed eps + realized gain",
    model=Model(Prior(0.0, 1.0, 10.0, 0.1, (0.001, 1.5)), LearnerNoise.fixed(0.2), quadrature=Quadrature(160, 1)),
    sigma_true=0.0, variable=RealizedGain(window="exemplar_mean", half_width=1e-4, n_z=1),
    w_infants=5.6e-6, w_adults=3.2e-6,
    adult_model=Model(Prior(0.0, 1.0, 10.0, 0.1, (0.001, 1.5)), LearnerNoise.fixed(0.2), quadrature=Quadrature(160, 1)),
    adult_sigma_true=0.0,
    note="amplitude showcase (infants hab .55 / dis 1.58); the best-CV infant setting is V3 a1 b0.1 eps .5; "
         "in a noiseless world every centering equals the published oracle one")

PUBLISHED_SPEC = NamedConfiguration(
    name="published specification under exact inference: noiseless world + inferred eps (degenerate)",
    model=Model(Prior(0.0, 1.0, 10.0, 0.1, (0.001, 1.5)), LearnerNoise.inferred(1e-3, 0.5, (1e-6, 1.0)),
                quadrature=Quadrature(120, 30)),
    sigma_true=0.0, variable=RealizedGain(window="exemplar_mean", half_width=1e-4, n_z=1),
    w_infants=1e-4, w_adults=1e-4,
    adult_model=Model(Prior(0.0, 1.0, 10.0, 0.1, (0.001, 1.5)), LearnerNoise.inferred(1e-3, 0.5, (1e-6, 1.0)),
                      quadrature=Quadrature(120, 30)),
    adult_sigma_true=0.0,
    note="eps posterior collapses on identical glimpses; ~1 sample at any w (the grid approximation was load-bearing)")

CONFIGURATIONS = {c.name: c for c in (CANONICAL, PUBLISHED_CORRECTED, PUBLISHED_SPEC, TOTAL_EIG_REFERENCE)}
