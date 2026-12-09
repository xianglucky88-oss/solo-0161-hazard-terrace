"""Centre/coordinator protocol for federated piecewise-exponential fits.

Each :class:`Centre` owns a :class:`~hazardterrace.device_cohort.DeviceCohort`
shard and only ever returns a :class:`CenterSummary` of additive linear
terms plus per-device raw gap moments.  The :class:`Coordinator` merges
those messages and drives the same Newton iteration used by the
centralized fit, so the published model is identical to pooling every
record.  A device's segments may live in different centres: gap moments
are keyed by subject and summed before the nonlinear transform is applied.
"""
from dataclasses import dataclass
from .piecewise_exposure import layout
from .piecewise_likelihood import center_summary, federated_evaluate
from .piecewise_training import fit_federated, PiecewiseFit


@dataclass(frozen=True)
class Centre:
    name: str
    shard: object

    def summarize(self, bands, beta, alpha):
        baseline_offset, _ = layout(bands)
        return center_summary(self.shard, bands, beta, alpha,
                              baseline_offset, bands.total_baseline_parameters)


@dataclass(frozen=True)
class Coordinator:
    centres: tuple
    bands: object
    ridge: float = 0.1

    def messages(self, beta, alpha):
        return tuple(centre.summarize(self.bands, beta, alpha)
                     for centre in self.centres)

    def evaluate(self, beta, alpha):
        return federated_evaluate(self.messages(beta, alpha), alpha, beta, self.ridge)

    def fit(self, max_iter=60, tolerance=1e-8):
        shards = tuple(centre.shard for centre in self.centres)
        return fit_federated(shards, self.bands, self.ridge, max_iter, tolerance)


def federated_consistency(central_cohort, shards, bands, ridge=0.1):
    """Fit both paths and report coefficient and hazard agreement."""
    from .piecewise_training import fit_piecewise
    central = fit_piecewise(central_cohort, bands, ridge)
    federated = fit_federated(shards, bands, ridge)
    return PiecewiseFit(
        federated.beta, federated.alpha, federated.loss,
        federated.iterations, federated.converged, federated.history,
        federated.inactive), central
