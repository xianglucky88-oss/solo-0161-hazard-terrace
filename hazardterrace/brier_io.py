"""Load center-owned follow-up shards and task specifications.

The on-disk layout is intentionally flexible because the validation batch is
delivered per center. Supported inputs:

* a directory containing one shard file per center
  (``<dir>/<center>.json|.jsonl|.csv``) — the center id defaults to the file
  stem and may also be carried by a ``center``/``site`` column;
* a single ``.json`` (list of records or ``{"records": [...]}``),
  ``.jsonl`` or ``.csv`` file whose records carry a center field;
* a task spec JSON with keys ``landmark``, ``horizons``, ``model``,
  ``data`` (file or directory), plus optional ``boundary``,
  ``support_scope``, ``min_subjects`` and ``feature_columns``.

Field names are matched case-insensitively against a small alias table so
common export conventions (Chinese-free machine schemas) all work. Feature
vectors may be a JSON/list field (``features``/``x``/``covariates``) or
ordered columns named in ``feature_columns`` / ``x0..xk``.
"""
import csv
import json
import os

from .brier import Segment

PERSON_KEYS = ("person_id", "person", "subject_id", "subject", "patient_id",
                "patient", "pid", "id", "patientid")
CENTER_KEYS = ("center_id", "center", "centre", "center_name", "centre_name",
               "site_id", "site", "hospital", "center_code", "centre_code")
STRATUM_KEYS = ("stratum", "strata", "baseline_stratum", "risk_stratum",
                "population", "group", "cohort_stratum")
START_KEYS = ("start", "start_time", "entry", "entry_time", "enroll_time",
              "enrollment_time", "enrolment_time", "enrolled_at", "begin",
              "index_time", "origin")
STOP_KEYS = ("stop", "stop_time", "end", "end_time", "followup_end",
             "follow_up_end", "last_contact", "last_followup",
             "last_follow_up", "exit_time", "observation_end", "time")
EVENT_KEYS = ("event", "failure", "failed", "is_event", "event_indicator",
              "status", "outcome", "y")
FEATURE_KEYS = ("features", "feature", "x", "covariates", "covariate", "z")
FEATURE_TIME_KEYS = ("feature_time", "covariate_time", "covariates_at",
                     "as_of", "measurement_time", "covariate_as_of",
                     "observation_time")

EVENT_TRUE = {"1", "true", "t", "yes", "y", "event", "failure", "failed",
              "death", "died", "dead", "case", "1.0", "TRUE", "Yes"}
EVENT_FALSE = {"0", "false", "f", "no", "n", "censored", "censor", "censoring",
               "loss", "lost", "lost_to_followup", "followup", "follow_up",
               "alive", "survived", "admin", "administrative", "0.0",
               "FALSE", "No"}


class DataError(ValueError):
    """Raised when a shard cannot be interpreted as follow-up segments."""


def _norm_key(key):
    return str(key).strip().lower().replace(" ", "_").replace("-", "_")


def _pick(record, keys, default=None):
    normalized = {_norm_key(k): v for k, v in record.items()}
    for key in keys:
        nk = _norm_key(key)
        if nk in normalized and normalized[nk] is not None and normalized[nk] != "":
            return normalized[nk]
    return default


def _as_float(value, what):
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise DataError(f"cannot parse {what}={value!r} as a number") from exc


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value) == 1.0:
            return True
        if float(value) == 0.0:
            return False
        raise DataError(f"ambiguous event indicator {value!r}")
    text = str(value).strip()
    if text in EVENT_TRUE:
        return True
    if text in EVENT_FALSE:
        return False
    # Chinese outcome labels commonly used in the task domain.
    if any(token in text for token in ("事件", "死亡", "失败", "发病")):
        return True
    if any(token in text for token in ("删失", "失访", "截尾", "存活", "随访结束")):
        return False
    raise DataError(f"cannot interpret event/status value {value!r}")


def _as_features(record, feature_columns=None):
    for key in FEATURE_KEYS:
        raw = _pick(record, (key,))
        if raw is None:
            continue
        if isinstance(raw, str):
            text = raw.strip()
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = [part for part in text.replace(";", ",").split(",") if part != ""]
        else:
            parsed = raw
        if isinstance(parsed, dict):
            parsed = list(parsed.values())
        if isinstance(parsed, (list, tuple)) and parsed:
            return tuple(_as_float(v, f"feature {key}") for v in parsed)
    if feature_columns:
        values = []
        for col in feature_columns:
            if col not in record:
                raise DataError(f"feature column {col!r} missing from record")
            values.append(_as_float(record[col], f"feature column {col}"))
        return tuple(values)
    # Default ordered columns x0, x1, ... (also cov_0 ..., feat_0 ...).
    numbered = []
    for prefix in ("x", "cov", "feat", "feature"):
        cols = sorted(
            (k for k in record if _norm_key(k).startswith(prefix)
             and _norm_key(k).split("_")[-1].isdigit()),
            key=lambda k: int(_norm_key(k).split("_")[-1]),
        )
        if cols:
            numbered = [_as_float(record[k], f"column {k}") for k in cols]
            break
    if numbered:
        return tuple(numbered)
    raise DataError("record carries no feature vector (expected features/x/covariates or x0.. columns)")


def parse_record(record, center_default=None, source="", feature_columns=None):
    if not isinstance(record, dict):
        raise DataError(f"expected an object record, got {type(record)!r}")
    person = _pick(record, PERSON_KEYS)
    if person is None or str(person).strip() == "":
        raise DataError(f"record without person identifier: {record!r}")
    center = _pick(record, CENTER_KEYS, default=center_default)
    if center is None or str(center).strip() == "":
        raise DataError(f"record for person {person!r} has no center")
    stratum = _pick(record, STRATUM_KEYS)
    if stratum is None or str(stratum).strip() == "":
        raise DataError(f"record for person {person!r} has no model stratum")
    start = _as_float(_pick(record, START_KEYS), "start/entry")
    stop_raw = _pick(record, STOP_KEYS)
    stop = _as_float(stop_raw, "stop/time")
    event = _as_bool(_pick(record, EVENT_KEYS))
    features = _as_features(record, feature_columns)
    ftime_raw = _pick(record, FEATURE_TIME_KEYS)
    feature_time = _as_float(ftime_raw, "feature_time") if ftime_raw is not None else None
    return Segment(
        person=str(person).strip(), center=str(center).strip(),
        stratum=str(stratum).strip(), start=start, stop=stop, event=event,
        features=features, feature_time=feature_time, source=source,
    )


def _read_json_records(path):
    with open(path, "r", encoding="utf-8") as handle:
        obj = json.load(handle)
    if isinstance(obj, dict) and "records" in obj:
        obj = obj["records"]
    if not isinstance(obj, list):
        raise DataError(f"{path}: expected a JSON list of records")
    return obj


def _read_jsonl_records(path):
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DataError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return records


def _read_csv_records(path):
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_shard_file(path, center_default=None, feature_columns=None):
    """Read one center shard file (json/jsonl/csv) into Segments."""
    lower = str(path).lower()
    if lower.endswith(".json"):
        raw_records = _read_json_records(path)
    elif lower.endswith(".jsonl") or lower.endswith(".ndjson"):
        raw_records = _read_jsonl_records(path)
    elif lower.endswith(".csv") or lower.endswith(".tsv") or lower.endswith(".txt"):
        if lower.endswith(".tsv"):
            with open(path, "r", encoding="utf-8", newline="") as handle:
                raw_records = list(csv.DictReader(handle, delimiter="\t"))
        else:
            raw_records = _read_csv_records(path)
    else:
        # Try JSONL then CSV as a fallback.
        try:
            raw_records = _read_jsonl_records(path)
        except (DataError, json.JSONDecodeError):
            raw_records = _read_csv_records(path)
    return tuple(parse_record(r, center_default=center_default, source=str(path),
                              feature_columns=feature_columns)
                 for r in raw_records)


def discover_center_shards(data_path, feature_columns=None):
    """Return ``{center_id: (Segment, ...)}`` for a directory or file.

    A directory is scanned for ``*.json`` / ``*.jsonl`` / ``*.csv`` /
    ``*.tsv`` files (top level and one level of ``centers/``); each file's
    stem is the default center id, while an explicit center column wins per
    record (records are grouped by their resolved center).
    """
    data_path = os.path.abspath(os.fspath(data_path))
    if os.path.isdir(data_path):
        files = []
        for root, _dirs, names in os.walk(data_path):
            for name in sorted(names):
                if name.startswith("."):
                    continue
                if name.lower().endswith((".json", ".jsonl", ".ndjson", ".csv", ".tsv")):
                    files.append(os.path.join(root, name))
        if not files:
            raise DataError(f"no shard files found under {data_path}")
        by_center = {}
        for path in files:
            stem = os.path.splitext(os.path.basename(path))[0]
            default_center = stem
            # Strip common prefixes like "center_" / "site_" for readability.
            for prefix in ("center_", "centre_", "site_", "shard_"):
                if default_center.lower().startswith(prefix):
                    default_center = default_center[len(prefix):]
            segs = read_shard_file(path, center_default=default_center,
                                   feature_columns=feature_columns)
            for seg in segs:
                by_center.setdefault(seg.center, []).append(seg)
        return {c: tuple(segs) for c, segs in sorted(by_center.items())}
    segs = read_shard_file(data_path, feature_columns=feature_columns)
    by_center = {}
    for seg in segs:
        by_center.setdefault(seg.center, []).append(seg)
    return {c: tuple(segs) for c, segs in sorted(by_center.items())}


def load_task_spec(path):
    """Load a task specification JSON."""
    with open(path, "r", encoding="utf-8") as handle:
        spec = json.load(handle)
    if not isinstance(spec, dict):
        raise DataError(f"task spec {path} must be a JSON object")
    return spec


def horizons_from_spec(spec, cli_horizons=None):
    if cli_horizons:
        return tuple(float(x) for x in str(cli_horizons).split(",") if str(x).strip())
    raw = spec.get("horizons") or spec.get("horizon") or spec.get("time_points")
    if raw is None:
        raise DataError("task spec must define 'horizons' (or pass --horizons)")
    if isinstance(raw, str):
        raw = [part for part in raw.replace(";", ",").split(",") if part.strip()]
    if isinstance(raw, (int, float)):
        raw = [raw]
    return tuple(float(x) for x in raw)


def segments_from_observations(rows, center=None, center_by_subject=None,
                               source="observation"):
    """Adapt native ``hazardterrace.records.Observation`` rows to Segments.

    The library record has no center attribute; supply either a single
    ``center`` for all rows or a ``center_by_subject`` mapping/callable. The
    observation ``subject`` is the global person identifier, so rows sharing
    a subject across center assignments are linked by :mod:`hazardterrace.brier`.
    """
    if center is None and center_by_subject is None:
        raise DataError("provide center or center_by_subject to map observations to centers")
    if center is not None:
        def resolve(subject):
            return center
    elif callable(center_by_subject):
        resolve = center_by_subject
    elif isinstance(center_by_subject, dict):
        mapping = center_by_subject
        resolve = lambda subject: mapping[subject]  # noqa: E731
    else:
        raise DataError("center_by_subject must be a mapping or callable")
    segments = []
    for row in rows:
        c = resolve(row.subject)
        if c is None:
            raise DataError(f"no center mapping for subject {row.subject!r}")
        segments.append(Segment(
            person=row.subject, center=str(c), stratum=row.stratum,
            start=row.start, stop=row.stop, event=row.event,
            features=tuple(row.features), source=source,
        ))
    return tuple(segments)
