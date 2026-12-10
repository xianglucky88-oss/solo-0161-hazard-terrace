"""Deterministic multi-center demonstration of the corrected ranking metric.

This builds a *synthetic* three-center validation scenario with a model
published through :func:`hazardterrace.model_io.dumps`, writes the center
follow-up files plus the published model and horizon to ``artifacts/``, and
checks that the fast sweep engine, the pairwise oracle, the shard entry and
the aggregate-only censoring summary all agree.  It is a self-check and a
runnable example -- it is not the real center cohort.
"""

from __future__ import annotations

import json
import math
import os
import random

from .records import Observation
from .cohort import Cohort
from .training import fit
from .model import publish
from .model_io import dumps
from .concordance import concordance
from .weighted_concordance import (
    evaluate,
    weighted_concordance_shards,
    pairwise_weighted_concordance,
    center_censor_summary,
    merge_censor_tables,
    censor_table,
)
from .weighted_cli import load_center_file, load_model

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ARTIFACT_DIR = os.path.join(REPO_ROOT, "artifacts")

BETA_TRUE = (0.9, -0.55)
STRATA = (
    ("cardio", -0.55),   # stratum name, baseline log-rate (per year)
    ("renal", -1.25),
)
CENTERS = (
    ("center_alpha", 0.12),
    ("center_beta", 0.28),
    ("center_gamma", 0.45),
)
HORIZON = 5.0
ADMIN_STOP = 6.0
SEED = 20261210


def _sample_subject(rng, subject, stratum, alpha, center_censor_rate,
                    split_intervals):
    x1 = rng.gauss(0.0, 1.0)
    x2 = rng.gauss(0.0, 1.0)
    features = (x1, x2)
    eta = BETA_TRUE[0] * x1 + BETA_TRUE[1] * x2
    event_rate = math.exp(alpha + eta)
    entry = rng.uniform(0.0, 0.6)
    d_event = rng.expovariate(event_rate)
    d_censor = rng.expovariate(center_censor_rate) if center_censor_rate > 0 else math.inf
    event_time = entry + d_event
    censor_time = min(entry + d_censor, ADMIN_STOP)
    stop = min(event_time, censor_time)
    if stop <= entry:  # pragma: no cover - guarded by positive durations
        stop = entry + 1e-6
    event = event_time <= censor_time

    if split_intervals and stop - entry > 1.2:
        mid = entry + (stop - entry) * rng.uniform(0.35, 0.65)
        first = Observation(subject, stratum, entry, mid, False, features)
        second = Observation(subject, stratum, mid, stop, event, features)
        return [first, second]
    return [Observation(subject, stratum, entry, stop, event, features)]


def build_training(rng, per_stratum=220):
    rows = []
    sid = 0
    for stratum, alpha in STRATA:
        for _ in range(per_stratum):
            sid += 1
            rows.extend(_sample_subject(
                rng, f"train-{stratum}-{sid}", stratum, alpha, 0.2, False))
    return tuple(rows)


def build_validation(rng, per_center_stratum=95, split_fraction=0.06):
    """Return ``{center_name: [Observation, ...]}`` with globally unique ids."""
    bundles = {}
    for center_name, censor_rate in CENTERS:
        rows = []
        sid = 0
        for stratum, alpha in STRATA:
            for _ in range(per_center_stratum):
                sid += 1
                split = rng.random() < split_fraction
                rows.extend(_sample_subject(
                    rng, f"{center_name}-{stratum}-{sid:04d}", stratum,
                    alpha, censor_rate, split))
        bundles[center_name] = rows
    return bundles


def _record_to_dict(r: Observation) -> dict:
    return {
        "subject": r.subject,
        "stratum": r.stratum,
        "start": r.start,
        "stop": r.stop,
        "event": r.event,
        "features": list(r.features),
    }


def run_demo(output_dir: str | None = None, *, write_files: bool = True) -> dict:
    output_dir = output_dir or DEFAULT_ARTIFACT_DIR
    centers_dir = os.path.join(output_dir, "centers")
    if write_files:
        os.makedirs(centers_dir, exist_ok=True)

    rng = random.Random(SEED)

    # 1) Publish a model from a separate training cohort through the library.
    train_rows = build_training(rng)
    train_cohort = Cohort(train_rows)
    fit_result = fit(train_cohort, method="efron", ridge=0.1, max_iter=80)
    published = publish(train_cohort, fit_result)
    model_text = dumps(published)
    model_path = os.path.join(output_dir, "published_model.json")
    if write_files:
        with open(model_path, "w", encoding="utf-8") as fh:
            fh.write(model_text + "\n")
        with open(os.path.join(output_dir, "task.json"), "w", encoding="utf-8") as fh:
            json.dump({"horizon": HORIZON, "metric": "ipcw_weighted_concordance",
                       "seed": SEED, "description": "synthetic multi-center demo"},
                      fh, ensure_ascii=False, indent=2)

    # 2) Build the per-center validation follow-up and write center files.
    bundles = build_validation(rng)
    center_paths = []
    all_rows = []
    summaries = []
    for center_name, rows in bundles.items():
        all_rows.extend(rows)
        summaries.append(center_censor_summary(center_name, rows))
        path = os.path.join(centers_dir, f"{center_name}.json")
        center_paths.append(path)
        if write_files:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"center": center_name,
                           "rows": [_record_to_dict(r) for r in rows]},
                          fh, ensure_ascii=False)

    beta = tuple(published.coefficients)

    # 3) Compute through the public engines and the file/CLI loaders.
    fast = evaluate(all_rows, beta, HORIZON, method="fast", centers=tuple(bundles))
    pair = pairwise_weighted_concordance(all_rows, beta, HORIZON)
    shard_value = weighted_concordance_shards(
        [(name, Cohort(rows) if len({r.subject for r in rows}) == len(rows)
          else rows) for name, rows in bundles.items()],
        beta, HORIZON)

    loaded_beta, _method = load_model(model_path) if write_files else (beta, "efron")
    file_rows = []
    file_centers = []
    if write_files:
        for path in center_paths:
            for name, rows in load_center_file(path):
                file_centers.append(name)
                file_rows.extend(rows)
        from .weighted_concordance import evaluate as _eval
        file_report = _eval(file_rows, loaded_beta, HORIZON, centers=tuple(file_centers))
    else:
        file_report = fast

    naive = concordance(Cohort(all_rows), beta)

    # 4) Aggregate-only censoring summaries must rebuild the pooled curve.
    merged_tables = merge_censor_tables(summaries)
    table_checks = {}
    for stratum in sorted({r.stratum for r in all_rows}):
        direct = censor_table([r for r in all_rows if r.stratum == stratum])
        merged = merged_tables[stratum]
        table_checks[stratum] = {
            "steps_match": len(direct) == len(merged) and all(
                abs(a.product - b.product) <= 1e-15 and a.time == b.time
                and a.at_risk == b.at_risk and a.censored == b.censored
                for a, b in zip(direct, merged)),
            "final_g": direct[-1].product if direct else 1.0,
            "steps": len(direct),
        }

    checks = {
        "fast_vs_pairwise_abs_diff": abs(fast.value - pair.value) if fast.value and pair.value else None,
        "fast_pairwise_match": fast.estimable and pair.estimable
        and abs(fast.value - pair.value) < 1e-12 and fast.pairs == pair.pairs,
        "shards_match": shard_value is not None and fast.value is not None
        and abs(float(shard_value) - fast.value) < 1e-15,
        "file_loader_match": file_report.estimable and fast.estimable
        and abs(file_report.value - fast.value) < 1e-15,
        "censor_summary_merge": all(v["steps_match"] for v in table_checks.values()),
        "fit_converged": fit_result.converged,
    }

    # 5) Explicit non-estimable probes.
    na_probes = _na_probes(beta)

    result = {
        "scenario": "synthetic three-center validation (self-check, not real data)",
        "artifact_dir": output_dir if write_files else None,
        "horizon": HORIZON,
        "seed": SEED,
        "published_coefficients": list(beta),
        "fit_converged": fit_result.converged,
        "n_validation_records": len(all_rows),
        "n_validation_subjects": len({r.subject for r in all_rows}),
        "centers": list(bundles),
        "naive_unweighted_concordance": naive,
        "weighted_corrected_proportion": fast.value,
        "weighted_report": fast.to_dict(),
        "pairwise_reference_value": pair.value,
        "shards_value": float(shard_value) if shard_value is not None else None,
        "file_loader_value": file_report.value,
        "censor_table_checks": table_checks,
        "equivalence_checks": checks,
        "non_estimable_probes": na_probes,
    }
    if write_files:
        with open(os.path.join(output_dir, "demo_result.json"), "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def _na_probes(beta):
    """Small constructed cohorts that must be reported non-estimable."""
    # (a) horizon earlier than every event -> no index event.
    early = (Observation("a", "s", 0.0, 2.0, True, (1.0,)),
             Observation("b", "s", 0.0, 4.0, False, (0.0,)))
    r_a = evaluate(early, beta[:1] if len(beta) == 2 else beta, horizon=1.0)

    # (b) a lone event with no crossing comparator -> no comparable pairs.
    lone = (Observation("a", "s", 0.0, 2.0, True, (1.0,)),)
    r_b = evaluate(lone, (1.0,), horizon=5.0)

    # (c) delayed-entry censoring curve extinct (G(2-)=0) before an event that
    #     has a late-entering comparator -> weight undefined.
    extinct = (
        Observation("c", "s", 0.0, 1.0, False, (0.0,)),   # censored at 1, sole early risk
        Observation("a", "s", 1.2, 2.0, True, (1.0,)),   # late entry, event at 2
        Observation("b", "s", 1.5, 3.0, False, (0.0,)),  # crosses t=2
    )
    r_c = evaluate(extinct, (1.0,), horizon=5.0)

    # (d) hand-worked example: 25/34 under strict pre-event G convention.
    hand = (
        Observation("A", "s", 0.0, 2.0, True, (1.0,)),
        Observation("B", "s", 0.0, 4.0, False, (0.0,)),
        Observation("C", "s", 0.0, 3.0, True, (2.0,)),
        Observation("D", "s", 0.0, 2.0, False, (1.0,)),
    )
    r_d = evaluate(hand, (1.0,), horizon=5.0)
    r_d_at = evaluate(hand, (1.0,), horizon=5.0, g_eval="at")

    return {
        "no_event_in_horizon": {"estimable": r_a.estimable, "reason": r_a.reason},
        "no_comparable_pairs": {"estimable": r_b.estimable, "reason": r_b.reason},
        "censoring_support_lost": {"estimable": r_c.estimable, "reason": r_c.reason},
        "hand_example_before": {"value": r_d.value, "expected": 25 / 34},
        "hand_example_g_at": {"value": r_d_at.value, "expected": 2 / 3},
    }


if __name__ == "__main__":
    summary = run_demo()
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
