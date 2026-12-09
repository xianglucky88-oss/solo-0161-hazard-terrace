#!/usr/bin/env python3
"""Independent verification for the IPCW Brier implementation.

Runs, with no shared scoring code except the published-model loader:

1. a brute-force re-implementation of the landmark IPCW Brier on the generated
   multi-center batch, compared against ``hazardterrace.brier`` and the CLI
   JSON report;
2. hand-computed tiny cases, including the cross-center identity and
   lost-to-follow-up traps;
3. a KM curve cross-check against the library's own ``censor_curve``;
4. end-to-end CLI runs (center directory, task spec, flat file);
5. regression: the new workflow, the full existing workflow suite, compileall.

Writes ``out/verification.txt`` and exits non-zero on any failure.
"""
import json
import math
import os
import subprocess
import sys
from math import exp, fsum, log

sys.path.insert(0, "/workspace")

from hazardterrace.brier import (  # noqa: E402
    Segment, compute_report, select_evaluation, center_censor_curves,
    center_censor_curve_for, center_terminal_rows,
)
from hazardterrace.brier_io import discover_center_shards  # noqa: E402
from hazardterrace.model_io import loads as load_model  # noqa: E402
from hazardterrace.censor_curve import censor_curve  # noqa: E402
from hazardterrace.records import Observation  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)
LOG = []
FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    LOG.append(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


# ---------------------------------------------------------------------------
# Independent brute-force reference (deliberately written from the formula)
# ---------------------------------------------------------------------------

def ref_survival(model, stratum, features, entry, query):
    """Independent re-implementation of the published model's conditional S."""
    table = dict(model.baselines)[stratum]
    score = fsum(b * x for b, x in zip(model.coefficients, features))
    terms = [h + score for t, h in table if entry < t <= query]
    if not terms:
        return 1.0
    high = max(terms)
    mass = exp(high) * fsum(exp(x - high) for x in terms)
    return exp(-mass)


def load_raw_records():
    records = []
    for name in sorted(os.listdir(os.path.join(DATA, "centers"))):
        if not name.endswith(".jsonl"):
            continue
        with open(os.path.join(DATA, "centers", name), encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def ref_brier(records, model, t0, horizons, boundary="risk_set"):
    persons = {}
    for r in records:
        persons.setdefault(r["person_id"], []).append(r)

    def covers(s, t):
        return (s["start"] < t <= s["stop"]) if boundary == "risk_set" \
            else (s["start"] <= t <= s["stop"])

    eval_persons = []
    for pid, segs in persons.items():
        covering = [s for s in segs if covers(s, t0)]
        if not covering:
            continue
        event_times = [s["stop"] for s in segs if s["event"]]
        et = min(event_times) if event_times else None
        if et is not None and et <= t0 + 1e-12:
            continue
        known = [s for s in segs if s.get("feature_time", s["start"]) <= t0 + 1e-12]
        dated = [s for s in known if "feature_time" in s]
        if dated:
            lt = max(s["feature_time"] for s in dated)
            cand = [s for s in dated if abs(s["feature_time"] - lt) <= 1e-12]
            active = [s for s in cand if covers(s, t0)]
            chosen = sorted(active or cand, key=lambda s: (s["start"], s["center"]))[-1]
        else:
            chosen = sorted(known or covering, key=lambda s: (s["start"], s["center"]))[-1]
        intervals = sorted((s["start"], s["stop"]) for s in segs)
        merged = []
        for lo, hi in intervals:
            if not merged or lo > merged[-1][1] + 1e-12:
                merged.append([lo, hi])
            else:
                merged[-1][1] = max(merged[-1][1], hi)
        cend = None
        for lo, hi in merged:
            if lo < t0 <= hi:
                cend = hi
                break
        if cend is None:
            continue
        lc = sorted(covering, key=lambda s: (s["start"], s["center"]))[-1]["center"]
        eval_persons.append(dict(pid=pid, center=lc, stratum=chosen["stratum"],
                                 feats=tuple(chosen["features"]), et=et, cend=cend))
    eval_persons.sort(key=lambda e: e["pid"])
    eval_ids = {e["pid"] for e in eval_persons}

    centers = sorted({r["center"] for r in records})
    curves = {}
    for c in centers:
        terminal = {}
        for r in records:
            if r["center"] != c or r["person_id"] not in eval_ids:
                continue
            k = r["person_id"]
            if k not in terminal or (r["stop"], r["start"]) > (terminal[k]["stop"], terminal[k]["start"]):
                terminal[k] = r
        jumps = {}
        for r in terminal.values():
            if not r["event"]:
                jumps[r["stop"]] = jumps.get(r["stop"], 0) + 1
        curve, g = [], 1.0
        for t in sorted(jumps):
            risk = sum(1 for r in terminal.values() if r["start"] < t <= r["stop"])
            g *= 1.0 - jumps[t] / risk
            curve.append((t, g))
        curves[c] = curve

    def g_at(c, t):
        v = 1.0
        for ct, cg in curves[c]:
            if ct <= t + 1e-12 * max(1.0, abs(t)):
                v = cg
            else:
                break
        return v

    out = {}
    support = max(e["cend"] for e in eval_persons)
    for h in horizons:
        T = t0 + h
        if T > support + 1e-9 * max(1.0, abs(T)):
            out[h] = None
            continue
        num = 0.0
        counts = dict(event=0, survived=0, unknown=0)
        for e in eval_persons:
            s = ref_survival(model, e["stratum"], e["feats"], t0, T)
            p = 1.0 - s
            if e["et"] is not None and t0 < e["et"] <= T + 1e-12:
                counts["event"] += 1
                gw = g_at(e["center"], e["et"])
                num += (1 - p) ** 2 / gw
            elif e["cend"] >= T - 1e-12:
                counts["survived"] += 1
                gw = g_at(e["center"], T)
                num += p ** 2 / gw
            else:
                counts["unknown"] += 1
        out[h] = dict(brier=num / len(eval_persons), counts=counts, n=len(eval_persons))
    return out, eval_persons, curves


# ---------------------------------------------------------------------------
# Run verification
# ---------------------------------------------------------------------------

def main():
    model_path = os.path.join(DATA, "published_model.json")
    model = load_model(open(model_path, encoding="utf-8").read())
    raw = load_raw_records()
    shards = discover_center_shards(os.path.join(DATA, "centers"))
    all_segments = tuple(s for segs in shards.values() for s in segs)
    horizons = [6.0, 12.0, 24.0, 36.0]
    t0 = 12.0

    report = compute_report(all_segments, model, t0, horizons, boundary="risk_set",
                           segments_by_center=shards)
    ref, ref_eval, ref_curves = ref_brier(raw, model, t0, horizons)

    check("evaluation cohort size matches brute force",
          report.n_evaluation == len(ref_eval),
          f"library={report.n_evaluation} ref={len(ref_eval)}")

    # Every person appears exactly once.
    eval_lib = select_evaluation(all_segments, t0, "risk_set", model)
    pids = [p.person for p in eval_lib]
    check("linked persons counted once", len(pids) == len(set(pids)), f"n={len(pids)}")

    # Independent survival recomputation matches the published model path.
    max_surv_diff = 0.0
    for p in eval_lib:
        for h in horizons[:3]:
            a = model.survival(p.stratum, p.features, t0, t0 + h)
            b = ref_survival(model, p.stratum, p.features, t0, t0 + h)
            max_surv_diff = max(max_surv_diff, abs(a - b))
    check("independent survival math matches Model.survival", max_surv_diff < 1e-14,
          f"max_diff={max_surv_diff:.2e}")

    # Brier values match the independent reference.
    for s in report.scores:
        h = s.horizon
        r = ref[h]
        if r is None:
            check(f"h={h:g} marked non-estimable", not s.estimable and s.brier is None,
                  s.reason or "")
        else:
            check(f"h={h:g} Brier matches brute force",
                  s.estimable and abs(s.brier - r["brier"]) < 1e-10,
                  f"lib={s.brier:.10f} ref={r['brier']:.10f} "
                  f"counts lib=({s.n_event},{s.n_survived},{s.n_censored_unknown}) "
                  f"ref={r['counts']}")
            check(f"h={h:g} outcome counts match",
                  (s.n_event, s.n_survived, s.n_censored_unknown) ==
                  (r["counts"]["event"], r["counts"]["survived"], r["counts"]["unknown"]))

    check("h=36 carries the Chinese non-estimable marker",
          report.to_dict()["scores"][3]["marker"] == "不可估计")
    check("sharded vs central reconciliation exact",
          report.reconciliation["consistent"] and
          report.reconciliation["max_abs_brier_diff"] == 0.0,
          str(report.reconciliation["max_abs_brier_diff"]))

    # Cross-center transfer persons linked and t0-known covariates used.
    manifest = json.load(open(os.path.join(DATA, "scenario_manifest.json"), encoding="utf-8"))
    by_pid = {p.person: p for p in eval_lib}
    check("all designed transfer persons in evaluation",
          all(pid in by_pid for pid in manifest["transfer_persons"]),
          str(manifest["transfer_persons"]))
    for pid in manifest["covariate_update_persons"]:
        base = next(r for r in raw if r["person_id"] == pid and r.get("note") ==
                    "transfer_to_another_center")
        ep = by_pid[pid]
        check(f"{pid} uses only pre-landmark covariates",
              tuple(ep.features) == tuple(base["features"]),
              f"used={ep.features} base={base['features']}")
        updated = next(r for r in raw if r["person_id"] == pid and
                       r.get("note") == "followup_at_receiving_center")
        check(f"{pid} post-landmark updated covariates were NOT used",
              tuple(ep.features) != tuple(updated["features"]))
    for pid in manifest["forced_lost"]:
        check(f"forced-loss person {pid} is in the evaluation cohort",
              any(e["pid"] == pid for e in ref_eval))
    h24_counts = ref[24.0]["counts"]
    check("h=24 brute-force counts include lost-before-horizon persons",
          h24_counts["unknown"] >= 2, str(h24_counts))

    # KM curves agree with the library censor_curve on equivalent rows.
    km_max_diff = 0.0
    for center in shards:
        eval_ids = {p.person for p in eval_lib}
        rows_triples = center_terminal_rows(center, all_segments, eval_ids)
        obs = [Observation(subject=f"{center}|{i}", stratum="low",
                           start=st, stop=sp, event=not cens, features=(0.0,))
               for i, (st, sp, cens) in enumerate(rows_triples)]
        lib_curve = censor_curve(obs)
        our_curve = center_censor_curve_for(center, all_segments, eval_ids)
        if len(lib_curve) != len(our_curve):
            km_max_diff = 1.0
            continue
        for (t1, g1), (t2, g2) in zip(lib_curve, our_curve):
            km_max_diff = max(km_max_diff, abs(t1 - t2), abs(g1 - g2))
    check("center KM curves match hazardterrace.censor_curve", km_max_diff < 1e-12,
          f"max_diff={km_max_diff:.2e}")

    # ------------------------------------------------------------------
    # Tiny hand-computed case (4 persons, t0=0, inclusive boundary)
    # ------------------------------------------------------------------
    from hazardterrace.model import Model
    tiny_model = Model((0.0,), "efron",
                       (("S1", ((6.0, -2.0), (12.0, -1.6), (24.0, -1.2))),))
    tiny = (
        Segment("p1", "C1", "S1", 0.0, 6.0, True, (0.0,)),
        Segment("p2", "C1", "S1", 0.0, 12.0, False, (0.0,)),
        Segment("p3", "C2", "S1", 0.0, 9.0, False, (0.0,)),
        Segment("p4", "C2", "S1", 0.0, 24.0, True, (0.0,)),
    )
    tiny_rep = compute_report(tiny, tiny_model, 0.0, [6.0], boundary="inclusive",
                              segments_by_center={"C1": tiny[:2], "C2": tiny[2:]})
    p6 = 1 - exp(-exp(-2.0))
    hand_h6 = ((1 - p6) ** 2 + 3 * p6 ** 2) / 4
    check("tiny case matches hand calculation",
          abs(tiny_rep.scores[0].brier - hand_h6) < 1e-12,
          f"got={tiny_rep.scores[0].brier:.12f} hand={hand_h6:.12f}")

    # Trap: a person lost before the horizon must not be counted as survivor.
    trap = (
        Segment("L", "C1", "S1", 0.0, 8.0, False, (0.0,)),   # lost at 8 < T=12
        Segment("A", "C1", "S1", 0.0, 12.0, True, (0.0,)),  # event at T
        Segment("B", "C1", "S1", 0.0, 20.0, False, (0.0,)), # followed past T
        Segment("D", "C2", "S1", 0.0, 20.0, True, (0.0,)),
    )
    trap_rep = compute_report(trap, tiny_model, 0.0, [12.0], boundary="inclusive")
    sc = trap_rep.scores[0]
    check("lost-before-horizon classified unknown (not survivor)",
          sc.n_censored_unknown == 1 and sc.n_event == 1 and sc.n_survived == 2,
          f"counts E={sc.n_event} S={sc.n_survived} U={sc.n_censored_unknown}")
    # Naive wrong analysis: treat the lost person as Y=0 with unweighted p^2.
    s12 = tiny_model.survival("S1", (0.0,), 0.0, 12.0)
    p12 = 1 - s12
    naive = (((1 - p12) ** 2) + 3 * p12 ** 2) / 4  # L wrongly gets p^2, no IPCW
    check("IPCW result differs from naive lost=survived score",
          abs(sc.brier - naive) > 1e-4,
          f"ipcw={sc.brier:.6f} naive={naive:.6f}")

    # ------------------------------------------------------------------
    # CLI end-to-end: directory, spec, flat file
    # ------------------------------------------------------------------
    cli_dir = os.path.join(OUT, "cli_dir.json")
    cmd_dir = [sys.executable, "-B", "-m", "hazardterrace.brier_cli",
                "--data", os.path.join(DATA, "centers"),
                "--model", model_path, "--landmark", "12",
                "--horizons", "6,12,24,36", "--out", cli_dir, "--quiet"]
    run_proc(cmd_dir, "CLI directory run")

    cli_spec = os.path.join(OUT, "cli_spec.json")
    spec_path = os.path.join(DATA, "task_spec.json")
    # Point the spec's output at a verification file without editing the spec:
    spec_obj = json.load(open(spec_path, encoding="utf-8"))
    spec_obj["out"] = cli_spec
    spec_verify = os.path.join(DATA, "task_spec.verify.json")
    json.dump(spec_obj, open(spec_verify, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    cmd_spec = [sys.executable, "-B", "-m", "hazardterrace.brier_cli",
                "--spec", spec_verify, "--quiet"]
    run_proc(cmd_spec, "CLI spec run")

    cli_flat = os.path.join(OUT, "cli_flat.json")
    cmd_flat = [sys.executable, "-B", "-m", "hazardterrace.brier_cli",
                "--data", os.path.join(DATA, "all_records.jsonl"),
                "--model", model_path, "--landmark", "12",
                "--horizons", "6,12,24,36", "--out", cli_flat, "--quiet"]
    run_proc(cmd_flat, "CLI flat-file run")

    dir_json = json.load(open(cli_dir, encoding="utf-8"))
    spec_json = json.load(open(cli_spec, encoding="utf-8"))
    flat_json = json.load(open(cli_flat, encoding="utf-8"))
    lib_values = [s.brier for s in report.scores]
    for label, payload in (("directory", dir_json), ("spec", spec_json), ("flat", flat_json)):
        cli_values = [s["brier"] for s in payload["scores"]]
        maxdiff = max((abs((a or 0) - (b or 0)) for a, b in zip(cli_values, lib_values)),
                      default=0.0)
        check(f"CLI {label} matches in-process report", maxdiff < 1e-12, f"maxdiff={maxdiff:.2e}")
        check(f"CLI {label} reconciliation consistent",
              payload["reconciliation"]["consistent"] is True)
    check("CLI directory marks h=36 不可估计",
          dir_json["scores"][3]["brier"] is None and
          dir_json["scores"][3]["marker"] == "不可估计")

    # ------------------------------------------------------------------
    # Regression: library workflows and build
    # ------------------------------------------------------------------
    run_proc([sys.executable, "-m", "compileall", "-q", "/workspace/hazardterrace"],
             "compileall hazardterrace")
    run_proc([sys.executable, "-B", "-m", "hazardterrace", "brier ipcw"],
             "workflow 'brier ipcw'")
    all_wf = subprocess.run([sys.executable, "-B", "-m", "hazardterrace"],
                            cwd="/workspace", capture_output=True, text=True)
    check("full library workflow suite exits 0", all_wf.returncode == 0,
          all_wf.stderr[-500:] if all_wf.returncode else f"{len(all_wf.stdout.splitlines())} lines")

    # ------------------------------------------------------------------
    summary = "\n".join(LOG) + f"\n\n{len(FAILURES)} failure(s): {FAILURES}\n"
    with open(os.path.join(OUT, "verification.txt"), "w", encoding="utf-8") as fh:
        fh.write(summary)
    print("\n" + summary)
    return 1 if FAILURES else 0


def run_proc(cmd, label):
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True)
    check(label + " exits 0", proc.returncode == 0,
          (proc.stderr[-800:] or proc.stdout[-400:]) if proc.returncode else "")
    if proc.returncode != 0:
        raise SystemExit(f"{label} failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    raise SystemExit(main())
