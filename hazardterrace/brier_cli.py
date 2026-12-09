"""Command line entry point for the IPCW Brier validation.

Examples
--------
``python3 -B -m hazardterrace.brier_cli \
    --data /path/to/center_shards --model /path/to/published_model.json \
    --landmark 12 --horizons 6,12,24,36 --out brier_scores.json``

A task spec JSON may supply every option::

    {"model": "model.json", "data": "centers/", "landmark": 12,
     "horizons": [6, 12, 24, 36], "boundary": "risk_set",
     "support_scope": "pooled"}

The JSON report contains one entry per horizon; unsupported horizons have
``"brier": null`` and ``"marker": "不可估计"`` with an explicit reason.
"""
import argparse
import csv
import json
import os
import sys

from .brier import NOT_ESTIMABLE, compute_report
from .brier_io import (DataError, discover_center_shards, horizons_from_spec,
                       load_task_spec)
from .model_io import loads as load_model


def _resolve_spec_path(spec_path, value):
    """Resolve a path from a task spec relative to the spec file's directory."""
    if value is None or os.path.isabs(str(value)):
        return value
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(spec_path)), value))


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="hazardterrace.brier_cli",
        description="IPCW Brier scores per follow-up horizon for a published "
                    "stratified Cox model, with center-stratified censoring "
                    "weights and sharded/central reconciliation.",
    )
    parser.add_argument("--spec", help="task specification JSON")
    parser.add_argument("--data", help="center shard directory or single record file")
    parser.add_argument("--model", help="published model JSON (hazardterrace model_io format)")
    parser.add_argument("--landmark", type=float, help="prediction landmark time t0")
    parser.add_argument("--horizons", help="comma-separated follow-up horizons, e.g. 6,12,24")
    parser.add_argument("--boundary", choices=("risk_set", "inclusive"),
                        default="risk_set",
                        help="landmark coverage convention (default: library risk-set start<t<=stop)")
    parser.add_argument("--support-scope", choices=("pooled", "center"),
                        default="pooled",
                        help="horizon support check: pooled follow-up or every center")
    parser.add_argument("--min-subjects", type=int, default=1,
                        help="minimum evaluation persons for an estimable horizon")
    parser.add_argument("--feature-columns", default=None,
                        help="comma-separated ordered CSV feature columns")
    parser.add_argument("--out", default=None,
                        help="JSON report path (default: brier_scores.json)")
    parser.add_argument("--csv-out", default=None, help="optional per-horizon CSV path")
    parser.add_argument("--no-reconcile", action="store_true",
                        help="skip the sharded-vs-central consistency check")
    parser.add_argument("--quiet", action="store_true", help="only print the output path")
    return parser


def _print_table(report):
    print(f"landmark t0={report.landmark:g}  evaluation N={report.n_evaluation}  "
          f"boundary={report.boundary}  support_scope={report.support_scope}")
    print(f"centers: " + ", ".join(
        f"{c}(n={report.center_counts.get(c, 0)}, support="
        f"{report.center_support.get(c, float('nan')):g})"
        for c in sorted(set(report.center_curves) | set(report.center_counts))
    ))
    header = f"{'horizon':>8} {'target':>8} {'estimable':>10} {'Brier':>10} " \
             f"{'event':>6} {'surv':>6} {'lost?':>6}  marker/reason"
    print(header)
    print("-" * len(header))
    for s in report.scores:
        if s.estimable:
            brier = f"{s.brier:.6f}"
            marker = ""
        else:
            brier = "NA"
            marker = f"{NOT_ESTIMABLE}: {s.reason}"
        print(f"{s.horizon:>8g} {s.target:>8g} {str(s.estimable):>10} {brier:>10} "
              f"{s.n_event:>6} {s.n_survived:>6} {s.n_censored_unknown:>6}  {marker}")
    recon = report.reconciliation
    print("-" * len(header))
    print(f"reconciliation: {recon.get('method')} -> consistent={recon.get('consistent')} "
          f"max_abs_diff={recon.get('max_abs_brier_diff', 0.0):.3e}")


def write_csv(report, path):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["horizon", "target", "estimable", "brier", "marker",
                         "reason", "n", "n_event", "n_survived",
                         "n_censored_unknown"])
        for s in report.scores:
            writer.writerow([
                s.horizon, s.target, s.estimable,
                "" if s.brier is None else repr(s.brier),
                NOT_ESTIMABLE if not s.estimable else "",
                s.reason or "", s.n, s.n_event, s.n_survived,
                s.n_censored_unknown,
            ])


def run(argv=None):
    args = _build_parser().parse_args(argv)
    spec_path = args.spec
    spec = load_task_spec(spec_path) if spec_path else {}

    data_path = args.data or spec.get("data") or spec.get("data_dir") or spec.get("centers")
    model_path = args.model or spec.get("model") or spec.get("model_path")
    if spec_path:
        data_path = _resolve_spec_path(spec_path, data_path) if data_path and not args.data else data_path
        model_path = _resolve_spec_path(spec_path, model_path) if model_path and not args.model else model_path
        if not args.out and spec.get("out"):
            args.out = _resolve_spec_path(spec_path, spec["out"])
        if not args.csv_out and spec.get("csv_out"):
            args.csv_out = _resolve_spec_path(spec_path, spec["csv_out"])
    # Zero-argument convenience: discover a task spec in the current directory
    # or under data/ (the expected drop location for the real center batch).
    if not spec_path and not args.data and not args.model:
        for candidate in ("data/task_spec.json", "task_spec.json",
                          "task.json", "brier_task.json"):
            if os.path.exists(candidate):
                spec_path = candidate
                spec = load_task_spec(spec_path)
                data_path = _resolve_spec_path(spec_path, spec.get("data") or spec.get("centers"))
                model_path = _resolve_spec_path(spec_path, spec.get("model"))
                if spec.get("out"):
                    args.out = _resolve_spec_path(spec_path, spec["out"])
                if spec.get("csv_out"):
                    args.csv_out = _resolve_spec_path(spec_path, spec["csv_out"])
                break

    landmark = args.landmark if args.landmark is not None else spec.get("landmark")
    horizons = horizons_from_spec(spec, args.horizons)
    boundary = args.boundary if args.boundary != "risk_set" else spec.get("boundary", "risk_set")
    support_scope = args.support_scope if args.support_scope != "pooled" else spec.get(
        "support_scope", "pooled")
    min_subjects = args.min_subjects if args.min_subjects != 1 else int(
        spec.get("min_subjects", 1))
    feature_columns = None
    fc = args.feature_columns or spec.get("feature_columns")
    if fc:
        feature_columns = [c.strip() for c in str(fc).split(",") if c.strip()]
    out_path = args.out or spec.get("out") or "brier_scores.json"
    csv_path = args.csv_out or spec.get("csv_out")
    do_reconcile = not args.no_reconcile and bool(spec.get("reconcile", True))

    if not data_path:
        raise DataError("missing --data (or 'data' in task spec)")
    if not model_path:
        raise DataError("missing --model (or 'model' in task spec)")
    if landmark is None:
        raise DataError("missing --landmark (or 'landmark' in task spec)")
    landmark = float(landmark)

    with open(model_path, "r", encoding="utf-8") as handle:
        model = load_model(handle.read())
    shards = discover_center_shards(data_path, feature_columns=feature_columns)
    if not shards:
        raise DataError(f"no center segments loaded from {data_path}")

    report = compute_report(
        tuple(seg for segs in shards.values() for seg in segs),
        model, landmark, horizons, boundary=boundary,
        min_subjects=min_subjects, support_scope=support_scope,
        segments_by_center=shards if do_reconcile else None,
    )

    payload = report.to_dict()
    payload["model"] = {"path": str(model_path), "method": model.method,
                        "coefficients": list(model.coefficients)}
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    if csv_path:
        write_csv(report, csv_path)

    if not args.quiet:
        _print_table(report)
        print(f"\nJSON report written to {out_path}")
        if csv_path:
            print(f"CSV report written to {csv_path}")
    return report


def main(argv=None):
    try:
        run(argv)
    except (DataError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"brier_cli: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
