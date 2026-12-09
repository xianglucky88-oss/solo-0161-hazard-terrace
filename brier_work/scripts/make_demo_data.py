#!/usr/bin/env python3
"""Generate a self-contained multi-center validation batch for the IPCW Brier task.

This is *not* the real production batch (no center data ships with the
hazardterrace snapshot): it creates a deterministic, realistic scenario that
exercises every semantic rule in the task prompt and lets the pipeline be
end-to-end verified:

* a published stratified Cox model is fitted through the real library path on
  a separate training cohort and serialized with model_io;
* three centers own JSONL shards;
* 8 persons have two segments at different centers (cross-center identity);
* covariates measured after the landmark at a transfer are present and must be
  ignored (only t0-known covariates are used);
* genuine loss-to-follow-up cases end before a horizon with unknown outcome;
* one requested horizon (36 months after t0=12 -> target 48) lies beyond the
  generated follow-up support (max stop ~42) and must be marked 不可估计.

Run from /workspace:  python3 -B brier_work/scripts/make_demo_data.py
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, "/workspace")

from hazardterrace.records import Observation
from hazardterrace.cohort import Cohort
from hazardterrace.training import fit
from hazardterrace.model import publish
from hazardterrace.model_io import dumps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CENTERS = os.path.join(DATA, "centers")
os.makedirs(CENTERS, exist_ok=True)

SEED = 20261209
rng = random.Random(SEED)

T0 = 12.0
HORIZONS = [6.0, 12.0, 24.0, 36.0]
# Piecewise-constant baseline monthly hazards per model stratum on the common
# month axis (grid boundaries).
GRID = [0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0]
BASE_RATE = {
    "low":  [0.012, 0.018, 0.022, 0.028, 0.032, 0.038, 0.045, 0.050],
    "high": [0.020, 0.030, 0.038, 0.046, 0.054, 0.062, 0.072, 0.080],
}
BETA = (0.55, -0.40)
CENTER_CENSOR_RATE = {"C1": 0.006, "C2": 0.012, "C3": 0.030}
CENTER_ADMIN_CAP = {"C1": 42.0, "C2": 40.0, "C3": 30.0}
CENTERS_LIST = ["C1", "C2", "C3"]


def person_event_time(stratum, x1, x2, rng):
    """Draw an event time from the piecewise-exponential PH DGP."""
    eta = BETA[0] * x1 + BETA[1] * x2
    target_h = -math.log(rng.random())
    cumulative = 0.0
    for j in range(len(GRID) - 1):
        lo, hi = GRID[j], GRID[j + 1]
        rate = BASE_RATE[stratum][j] * math.exp(eta)
        block_h = rate * (hi - lo)
        if cumulative + block_h >= target_h:
            remain = target_h - cumulative
            return lo + remain / rate
        cumulative += block_h
    return GRID[-1] + rng.uniform(0, 6)


def draw_censor_time(center, rng):
    return rng.expovariate(CENTER_CENSOR_RATE[center])


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 1) Training cohort + published model (the "已发布模型")
# ---------------------------------------------------------------------------
train_rows = []
for i in range(180):
    pid = f"TR{i:03d}"
    stratum = rng.choices(["low", "high"], weights=[0.55, 0.45], k=1)[0]
    x1 = round(rng.gauss(0.0, 1.0), 3)
    x2 = round(rng.gauss(0.0, 1.0), 3)
    start = round(rng.uniform(0.0, 4.0), 2)
    t_event = person_event_time(stratum, x1, x2, rng)
    c_time = draw_censor_time("C1", rng)  # training censoring process
    while t_event <= start + 0.5 or c_time <= start + 0.5:
        t_event = person_event_time(stratum, x1, x2, rng)
        c_time = draw_censor_time("C1", rng)
    cap = 48.0
    stop = min(t_event, c_time, cap)
    event = t_event <= min(c_time, cap)
    train_rows.append(Observation(
        subject=pid, stratum=stratum, start=start, stop=round(stop, 2),
        event=event, features=(x1, x2),
    ))

train_cohort = Cohort(tuple(train_rows))
fit_result = fit(train_cohort, method="efron", ridge=0.0, max_iter=200)
assert fit_result.converged, fit_result.history
published = publish(train_cohort, fit_result)
model_path = os.path.join(DATA, "published_model.json")
with open(model_path, "w", encoding="utf-8") as handle:
    handle.write(dumps(published))
print(f"published model: beta={tuple(round(b, 4) for b in fit_result.coefficients)} "
      f"method={published.method} strata={[k for k, _ in published.baselines]}")
print(f"  -> {model_path}")

# ---------------------------------------------------------------------------
# 2) Validation batch (another batch), sharded per center
# ---------------------------------------------------------------------------
rng = random.Random(SEED + 1)
N_VAL = 72
home_center = {}
records_by_center = {c: [] for c in CENTERS_LIST}
flat_records = []
transfer_persons = set()
forced_lost = {"V007", "V023"}

# Pre-generate person-level attributes and outcomes.
persons = []
for i in range(1, N_VAL + 1):
    pid = f"V{i:03d}"
    center = ["C1", "C1", "C2", "C2", "C3", "C1"][i % 6]
    if pid in forced_lost:
        center = "C3"
    stratum = rng.choices(["low", "high"], weights=[0.55, 0.45], k=1)[0]
    x1 = round(rng.gauss(0.0, 1.0), 3)
    x2 = round(rng.gauss(0.0, 1.0), 3)
    enroll = round(rng.uniform(0.0, 10.0), 2)
    t_event = person_event_time(stratum, x1, x2, rng)
    c_time = draw_censor_time(center, rng)
    cap = CENTER_ADMIN_CAP[center]
    while min(t_event, c_time, cap) <= enroll + 0.5:
        t_event = person_event_time(stratum, x1, x2, rng)
        c_time = draw_censor_time(center, rng)
    x_obs = min(t_event, c_time, cap)
    event = t_event <= min(c_time, cap)
    persons.append(dict(pid=pid, center=center, stratum=stratum, x1=x1, x2=x2,
                        enroll=enroll, t_event=t_event, c_time=c_time,
                        x_obs=x_obs, event=event))
    home_center[pid] = center

# Cross-center transfers: the eight designed persons are constructed
# deterministically so the semantic traps are guaranteed (the random DGP
# alone could leave a candidate with too little follow-up). Every transfer
# happens after the landmark (tr > t0) but before a late terminal outcome.
DESIGNED_TRANSFERS = [f"V{i:03d}" for i in (8, 17, 26, 35, 44, 53, 62, 71)]
UPDATE_COV_PIDS = {"V017", "V035", "V062"}
for k, pid in enumerate(DESIGNED_TRANSFERS):
    p = next(q for q in persons if q["pid"] == pid)
    a = p["center"]
    b = next(c for c in CENTERS_LIST if c != a)
    tr = round(14.0 + 2.0 * (k % 4), 2)                 # 14,16,18,20
    term = round(24.0 + 3.0 * (k % 5), 2)               # 24..36
    term = min(term, CENTER_ADMIN_CAP[b] - 1.0)
    p["x_obs"] = term
    p["event"] = (k % 2 == 0)                           # mixed terminal outcomes
    p["transfer"] = (a, b, tr)
    transfer_persons.add(pid)
    # Updated covariates measured at the receiving center AFTER t0: the
    # landmark prediction must keep using the pre-landmark vector.
    if pid in UPDATE_COV_PIDS:
        p["x1_new"] = round(p["x1"] + (0.9 if k % 2 == 0 else -0.8), 3)
        p["x2_new"] = round(p["x2"] + (-0.7 if k % 2 == 0 else 0.8), 3)

for p in persons:
    pid = p["pid"]
    base_feats = [p["x1"], p["x2"]]
    if pid in forced_lost:
        # Genuine loss to follow-up at C3 before the 24-month horizon target 36.
        loss_time = round(rng.uniform(15.0, 26.0), 2)
        rec = dict(person_id=pid, center="C3", stratum=p["stratum"],
                   start=p["enroll"], stop=loss_time, event=False,
                   features=base_feats, feature_time=p["enroll"],
                   note="forced_loss_to_followup")
        records_by_center["C3"].append(rec)
        flat_records.append(rec)
        continue
    if "transfer" in p:
        a, b, tr = p["transfer"]
        rec_a = dict(person_id=pid, center=a, stratum=p["stratum"],
                     start=p["enroll"], stop=tr, event=False,
                     features=base_feats, feature_time=p["enroll"],
                     note="transfer_to_another_center")
        new_feats = [p.get("x1_new", p["x1"]), p.get("x2_new", p["x2"])]
        rec_b = dict(person_id=pid, center=b, stratum=p["stratum"],
                     start=tr, stop=round(p["x_obs"], 2), event=bool(p["event"]),
                     features=new_feats, feature_time=tr,
                     note="followup_at_receiving_center")
        records_by_center[a].append(rec_a)
        records_by_center[b].append(rec_b)
        flat_records.extend([rec_a, rec_b])
    else:
        rec = dict(person_id=pid, center=p["center"], stratum=p["stratum"],
                   start=p["enroll"], stop=round(p["x_obs"], 2),
                   event=bool(p["event"]), features=base_feats,
                   feature_time=p["enroll"])
        records_by_center[p["center"]].append(rec)
        flat_records.append(rec)

for center in CENTERS_LIST:
    path = os.path.join(CENTERS, f"{center}.jsonl")
    write_jsonl(path, records_by_center[center])
    print(f"center {center}: {len(records_by_center[center])} segments -> {path}")

flat_path = os.path.join(DATA, "all_records.jsonl")
write_jsonl(flat_path, flat_records)
print(f"flat concatenated shard: {len(flat_records)} segments -> {flat_path}")
print(f"cross-center linked persons: {sorted(transfer_persons)}")
print(f"forced lost persons: {sorted(forced_lost)}")

spec = {
    "description": "Demo task spec for the IPCW Brier validation (synthetic batch)",
    "landmark": T0,
    "horizons": HORIZONS,
    "boundary": "risk_set",
    "support_scope": "pooled",
    "model": "published_model.json",
    "data": "centers",
    "out": os.path.join(ROOT, "out", "brier_scores_demo.json"),
}
with open(os.path.join(DATA, "task_spec.json"), "w", encoding="utf-8") as handle:
    json.dump(spec, handle, ensure_ascii=False, indent=2)
print(f"task spec -> {os.path.join(DATA, 'task_spec.json')}")

# Compact manifest of the generated scenario for the verification script.
manifest = {
    "seed": SEED, "landmark": T0, "horizons": HORIZONS,
    "n_persons": N_VAL, "transfer_persons": sorted(transfer_persons),
    "covariate_update_persons": sorted(UPDATE_COV_PIDS),
    "forced_lost": sorted(forced_lost),
    "center_censor_rate": CENTER_CENSOR_RATE,
    "center_admin_cap": CENTER_ADMIN_CAP,
    "beta_true": BETA,
    "beta_published": tuple(round(b, 6) for b in fit_result.coefficients),
}
with open(os.path.join(DATA, "scenario_manifest.json"), "w", encoding="utf-8") as handle:
    json.dump(manifest, handle, ensure_ascii=False, indent=2)
print("done.")
