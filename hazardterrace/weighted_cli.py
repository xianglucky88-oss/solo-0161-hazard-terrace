"""Command-line / file interface for the censoring-corrected ranking proportion.

Expected inputs (all plain JSON/CSV, standard library only)
------------------------------------------------------------
Published model: a file produced by :func:`hazardterrace.model_io.dumps`
(``{"coefficients": [...], "method": "efron|breslow", "baselines": [...]}``),
or any JSON object carrying ``coefficients`` (or ``beta``).

Center follow-up: one file per center.  JSON accepts either a list of record
objects or ``{"center": "C1", "rows": [ ... ]}`` (a file may also contain
``{"centers": [{"center": ..., "rows": [...]}, ...]}``).  CSV columns are
``subject,stratum,start,stop,event,features`` where ``features`` is a JSON
array (``[0.1, 0.2]``) or pipe-separated (``0.1|0.2``); ``event`` is
``true/false/1/0/yes/no``.

Record fields mirror :class:`hazardterrace.records.Observation`:
``subject``, ``stratum``, ``start``, ``stop``, ``event``, ``features``.

Convenience discovery: with no arguments the command looks for
``--data-dir`` (default ``$HAZARD_TERRACE_DATA``, then ``./data`` and
``/workspace/data``), loads every ``*.json``/``*.csv`` center file there,
the first ``model.json``/``published_model.json``/``model`` file, and reads
the horizon from ``task.json`` (``{"horizon": 5.0}``) or ``horizon.txt``.

The result is printed as JSON; an non-estimable proportion is reported as
``{"estimable": false, "value": null, "reason": ...}`` rather than raised.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

from .records import Observation
from .model_io import loads as load_model_text
from .weighted_concordance import evaluate, coerce_beta

DEFAULT_DATA_CANDIDATES = (
    os.environ.get("HAZARD_TERRACE_DATA"),
    os.path.join(os.getcwd(), "data"),
    "/workspace/data",
)
MODEL_NAMES = ("model.json", "published_model.json", "model.htmodel", "model")
TASK_NAMES = ("task.json", "config.json", "horizon.txt")
CENTER_SUFFIXES = (".json", ".csv", ".tsv")


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y", "event", "failure", "d"):
        return True
    if text in ("false", "0", "no", "n", "censor", "censored"):
        return False
    raise ValueError(f"invalid event flag: {value!r}")


def _parse_features(value):
    if isinstance(value, (list, tuple)):
        return tuple(float(x) for x in value)
    text = str(value).strip()
    if not text:
        raise ValueError("empty features")
    if text.startswith("["):
        return tuple(float(x) for x in json.loads(text))
    sep = "|" if "|" in text else ","
    return tuple(float(x) for x in text.split(sep) if x != "")


def observation_from_dict(obj: dict, center: str | None = None) -> Observation:
    if "features" not in obj:
        raise ValueError(f"record missing features: {obj!r}")
    return Observation(
        subject=str(obj["subject"]),
        stratum=str(obj["stratum"]),
        start=float(obj["start"]),
        stop=float(obj["stop"]),
        event=_parse_bool(obj["event"]),
        features=_parse_features(obj["features"]),
    )


def records_from_json_obj(obj, default_center: str | None = None):
    """Return ``(center_name, [Observation, ...])`` bundles from parsed JSON."""
    bundles: list[tuple[str, list[Observation]]] = []
    if isinstance(obj, list):
        if not all(isinstance(r, dict) for r in obj):
            raise ValueError("center JSON list must contain record objects")
        rows = [observation_from_dict(r, default_center) for r in obj]
        bundles.append((default_center or "center", rows))
    elif isinstance(obj, dict):
        if "centers" in obj and isinstance(obj["centers"], list):
            if not all(isinstance(center, dict) and "rows" in center
                       for center in obj["centers"]):
                raise ValueError("'centers' must be a list of {center, rows} objects")
            for idx, center in enumerate(obj["centers"], start=1):
                name = str(center.get("center", center.get("name", f"center-{idx}")))
                rows = [observation_from_dict(r, name) for r in center["rows"]]
                bundles.append((name, rows))
        elif "rows" in obj and isinstance(obj["rows"], list):
            name = str(obj.get("center", obj.get("name", default_center or "center")))
            rows = [observation_from_dict(r, name) for r in obj["rows"]]
            bundles.append((name, rows))
        else:
            raise ValueError("unrecognized center JSON layout")
    else:
        raise ValueError("center file must contain a list or object")
    return bundles


def json_is_center_layout(path: str) -> bool:
    """True if a JSON file has one of the accepted center-follow-up layouts."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
    except (ValueError, OSError):
        return False
    if isinstance(obj, list):
        return all(isinstance(r, dict) and "subject" in r and "features" in r for r in obj)
    if isinstance(obj, dict):
        if isinstance(obj.get("rows"), list):
            return True
        centers = obj.get("centers")
        return isinstance(centers, list) and all(
            isinstance(c, dict) and isinstance(c.get("rows"), list) for c in centers
        )
    return False


def load_center_file(path: str):
    """Load one center file; returns a list of ``(center_name, rows)``."""
    lower = path.lower()
    if lower.endswith(".csv") or lower.endswith(".tsv"):
        delimiter = "\t" if lower.endswith(".tsv") else ","
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            rows = [observation_from_dict(row) for row in reader]
        name = os.path.splitext(os.path.basename(path))[0]
        return [(name, rows)]
    with open(path, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    name = os.path.splitext(os.path.basename(path))[0]
    return records_from_json_obj(obj, default_center=name)


def load_model(path: str):
    """Load coefficients from a published-model serialization or plain JSON."""
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    try:
        model = load_model_text(text)
        return tuple(model.coefficients), model.method
    except Exception:
        obj = json.loads(text)
        return coerce_beta(obj), str(obj.get("method", "efron"))


def _read_horizon_file(path: str):
    if path.endswith(".txt"):
        text = open(path, "r", encoding="utf-8").read().strip()
        return float(text.split()[0])
    obj = json.load(open(path, "r", encoding="utf-8"))
    for key in ("horizon", "tau", "time_limit", "deadline"):
        if key in obj and obj[key] is not None:
            return float(obj[key])
    return None


def discover_data_dir(explicit: str | None):
    candidates = [explicit] if explicit else list(DEFAULT_DATA_CANDIDATES)
    for directory in candidates:
        if directory and os.path.isdir(directory):
            return os.path.abspath(directory)
    return None


def discover_inputs(data_dir: str):
    """Find model, horizon and center files under a data directory."""
    model_path = None
    for name in MODEL_NAMES:
        candidate = os.path.join(data_dir, name)
        if os.path.isfile(candidate):
            model_path = candidate
            break
    horizon = None
    for name in TASK_NAMES:
        candidate = os.path.join(data_dir, name)
        if os.path.isfile(candidate):
            horizon = _read_horizon_file(candidate)
            break
    center_paths = []
    for entry in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, entry)
        if not os.path.isfile(path):
            continue
        if entry in MODEL_NAMES or entry in TASK_NAMES:
            continue
        lower = entry.lower()
        if lower.endswith((".csv", ".tsv")):
            center_paths.append(path)
        elif lower.endswith(".json") and json_is_center_layout(path):
            center_paths.append(path)
    centers_dir = os.path.join(data_dir, "centers")
    if os.path.isdir(centers_dir):
        for entry in sorted(os.listdir(centers_dir)):
            path = os.path.join(centers_dir, entry)
            if not os.path.isfile(path):
                continue
            lower = entry.lower()
            if lower.endswith((".csv", ".tsv")) or (
                lower.endswith(".json") and json_is_center_layout(path)
            ):
                center_paths.append(path)
    return model_path, horizon, center_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m hazardterrace weighted-concordance",
        description="Censoring-corrected stratified ranking proportion (IPCW C-index).",
    )
    parser.add_argument("--model", help="published model JSON (model_io serialization)")
    parser.add_argument("--beta", help="comma/pipe separated coefficients, e.g. 0.3,-0.2")
    parser.add_argument("--center", action="append", default=[],
                        help="center follow-up file (JSON/CSV); repeat per center")
    parser.add_argument("--data-dir", help="directory with model.json, task.json and center files")
    parser.add_argument("--horizon", type=float, default=None,
                        help="specified horizon tau; only events with stop <= tau count")
    parser.add_argument("--method", choices=("fast", "pairwise"), default="fast")
    parser.add_argument("--g-eval", choices=("before", "at"), default="before",
                        help="G(t-) strict pre-event (default) or G(t) including same-time steps")
    parser.add_argument("--out", help="write JSON result to this path")
    parser.add_argument("--format", choices=("json", "text"), default="json")
    parser.add_argument("--quiet", action="store_true", help="suppress human text on stderr")
    return parser


def run_cli(argv=None) -> int:
    args = build_parser().parse_args(argv)

    data_dir = discover_data_dir(args.data_dir)
    model_path = args.model
    horizon = args.horizon
    center_paths = list(args.center)

    if data_dir is not None:
        disc_model, disc_horizon, disc_centers = discover_inputs(data_dir)
        model_path = model_path or disc_model
        if horizon is None:
            horizon = disc_horizon
        center_paths.extend(disc_centers)

    beta = None
    if args.beta:
        sep = "|" if "|" in args.beta else ","
        beta = tuple(float(x) for x in args.beta.split(sep) if x != "")
    elif model_path:
        beta, _method = load_model(model_path)

    if beta is None:
        print(json.dumps({"estimable": False, "value": None,
                          "reason": "missing_model",
                          "error": "provide --model or --beta (or place model.json in --data-dir)"},
                         ensure_ascii=False, indent=2))
        return 2
    if not center_paths:
        print(json.dumps({"estimable": False, "value": None,
                          "reason": "missing_centers",
                          "error": "provide --center files or --data-dir with center records"},
                         ensure_ascii=False, indent=2))
        return 2

    all_rows = []
    centers = []
    for path in center_paths:
        for name, rows in load_center_file(path):
            centers.append(name)
            all_rows.extend(rows)

    report = evaluate(all_rows, beta, horizon, method=args.method,
                      g_eval=args.g_eval, centers=tuple(centers))
    payload = report.to_dict()
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")

    if args.format == "text":
        if report.estimable:
            print(f"censoring-corrected ranking proportion (horizon={horizon}, "
                  f"method={args.method}, G={args.g_eval}): {report.value:.12f}")
            print(f"events={report.events} pairs={report.pairs} "
                  f"weighted numerator={report.numerator:.12g} "
                  f"denominator={report.denominator:.12g} centers={len(centers)}")
            for s in report.strata:
                print(f"  stratum {s.stratum!r}: value={s.value if s.value is None else round(s.value, 12)} "
                      f"events={s.events} pairs={s.pairs} estimable={s.supported}")
        else:
            print(f"NOT_ESTIMABLE: {report.reason}")
            for s in report.strata:
                if not s.supported or s.value is None:
                    print(f"  stratum {s.stratum!r}: {s.reason or 'no ratio'} "
                          f"events={s.events} pairs={s.pairs}")
        if args.out:
            print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


def main(argv=None) -> int:
    return run_cli(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
