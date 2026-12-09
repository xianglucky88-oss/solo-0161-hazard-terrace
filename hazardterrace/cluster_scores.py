"""Subject-level partial likelihood scores under delayed entry and tied events."""
from math import exp
from .objective import evaluate
from .strata import groups, centered
from .events import failures
from .membership import at_risk
from .risk import predictors, risk_moments
from .ties import denominators

def cluster_scores(cohort, beta, method='efron'):
    evaluate(cohort, beta, method)
    totals = {row.subject: [0.0] * cohort.dimension for row in cohort.rows}
    for rows in groups(cohort).values():
        rows = centered(rows)
        scores = predictors(rows, beta)
        for time, tied in failures(rows):
            offset, risk, event = risk_moments(rows, tied, time, scores)
            for row in tied:
                for coordinate, value in enumerate(row.features):
                    totals[row.subject][coordinate] += value
            failed = set(tied)
            active = at_risk(rows, time)
            for step, moment in enumerate(denominators(risk, event, len(tied), method)):
                fraction = step / len(tied) if method == 'efron' else 0.0
                for row in active:
                    weight = exp(scores[row] - offset)
                    if row in failed:
                        weight *= 1.0 - fraction
                    share = weight / moment.mass
                    for coordinate, value in enumerate(row.features):
                        totals[row.subject][coordinate] -= share * value
    return {subject: tuple(score) for subject, score in totals.items()}
