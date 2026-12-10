"""Stdlib-only checks for hazardterrace.weighted_concordance.

Run:  python3 -B /workspace/tests/test_weighted_concordance.py
"""

import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hazardterrace.records import Observation
from hazardterrace.cohort import Cohort
from hazardterrace.weighted_concordance import (
    evaluate,
    weighted_concordance,
    pairwise_weighted_concordance,
    weighted_concordance_shards,
    censor_table,
    center_censor_summary,
    merge_censor_tables,
    g_pre_event,
    NO_EVENT_IN_HORIZON,
    NO_COMPARABLE_PAIRS,
    CENSORING_SUPPORT_LOST,
)
from hazardterrace.weighted_cli import run_cli, load_center_file, load_model

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok  {name}")
    else:
        FAILURES.append((name, detail))
        print(f"  FAIL {name} {detail}")
        raise AssertionError(f"{name}: {detail}")


def close(a, b, tol=1e-12):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# ---------------------------------------------------------------------------
# 1. Hand-worked example: strict pre-event G convention -> 25/34
# ---------------------------------------------------------------------------
HAND = (
    Observation("A", "s", 0.0, 2.0, True, (1.0,)),    # score 1, event t=2
    Observation("B", "s", 0.0, 4.0, False, (0.0,)),  # score 0, crosses t=2 and t=3
    Observation("C", "s", 0.0, 3.0, True, (2.0,)),    # score 2, event t=3
    Observation("D", "s", 0.0, 2.0, False, (1.0,)),   # censored exactly at t=2 (excluded as comparator at t=2)
)


def test_hand_example():
    print("test_hand_example")
    rep = evaluate(HAND, (1.0,), horizon=5.0)
    check("estimable", rep.estimable, rep.reason)
    check("value == 25/34 (strict G(t-))", close(rep.value, 25 / 34, 1e-15),
          f"got {rep.value} expected {25/34}")
    check("pair count = 3", rep.pairs == 3, rep.pairs)
    check("denominator = 34/9", close(rep.denominator, 34 / 9, 1e-15), rep.denominator)
    check("numerator = 25/9", close(rep.numerator, 25 / 9, 1e-15), rep.numerator)

    rep_at = evaluate(HAND, (1.0,), horizon=5.0, g_eval="at")
    check("g_eval=at gives unweighted 2/3", close(rep_at.value, 2 / 3, 1e-15), rep_at.value)

    rep_h2 = evaluate(HAND, (1.0,), horizon=2.0)
    check("horizon=2 keeps only A -> 1/2", close(rep_h2.value, 0.5, 1e-15), rep_h2.value)
    check("horizon=1 -> no event", evaluate(HAND, (1.0,), horizon=1.0).reason
          == NO_EVENT_IN_HORIZON)
    check("public fn returns float subclass", isinstance(weighted_concordance(HAND, (1.0,), 5.0), float))
    check("public fn None when NA", weighted_concordance(HAND, (1.0,), 1.0) is None)

    # G lookup sanity: G(2-)=1 (D's step at 2 is excluded), G(3-)=0.75.
    steps = censor_table(HAND)
    check("G(2-) == 1", g_pre_event(steps, 2.0) == 1.0, g_pre_event(steps, 2.0))
    check("G(3-) == 0.75", close(g_pre_event(steps, 3.0), 0.75), g_pre_event(steps, 3.0))
    check("final G == 0 (B censored at 4 with Y=1)", close(steps[-1].product, 0.0), steps[-1])


# ---------------------------------------------------------------------------
# 2. Tie scores count half; strict crossing and same-subject exclusion
# ---------------------------------------------------------------------------
def test_ties_and_rules():
    print("test_ties_and_rules")
    rows = (
        Observation("e1", "s", 0.0, 2.0, True, (1.0,)),   # event score 1
        Observation("t1", "s", 0.0, 3.0, False, (1.0,)),  # equal score -> 0.5
        Observation("w1", "s", 0.0, 3.0, False, (0.0,)),  # lower score -> win 1
        Observation("w2", "s", 0.0, 3.0, False, (0.5,)),  # lower score -> win 1
        Observation("l1", "s", 0.0, 3.0, False, (2.0,)),  # higher score -> loss 0
        Observation("edge_start", "s", 2.0, 4.0, False, (0.0,)),  # start == t -> excluded
        Observation("edge_stop", "s", 0.0, 2.0, False, (0.0,)),   # stop == t -> excluded
    )
    rep = evaluate(rows, (1.0,), horizon=5.0)
    # 4 crossing comparators: tie .5 + two wins + one loss = 2.5 credit.
    check("tie half credit -> 2.5/4", close(rep.value, 2.5 / 4, 1e-15), rep.value)
    check("pair count 4", rep.pairs == 4, rep.pairs)

    # Same subject never compares with itself even via a second interval.
    multi = (
        Observation("x", "s", 0.0, 1.0, False, (1.0,)),
        Observation("x", "s", 1.0, 2.0, True, (1.0,)),
        Observation("y", "s", 0.0, 3.0, False, (0.0,)),
    )
    rep2 = evaluate(multi, (1.0,), horizon=5.0)
    check("multi-interval subject: only y compared -> 1/1", close(rep2.value, 1.0), rep2.value)
    check("multi-interval pair count 1", rep2.pairs == 1, rep2.pairs)


# ---------------------------------------------------------------------------
# 3. Non-estimable cases
# ---------------------------------------------------------------------------
def test_non_estimable():
    print("test_non_estimable")
    lone = (Observation("a", "s", 0.0, 2.0, True, (1.0,)),)
    r = evaluate(lone, (1.0,), horizon=5.0)
    check("lone event -> no_comparable_pairs", (not r.estimable) and r.reason == NO_COMPARABLE_PAIRS, r.reason)
    check("public returns None", weighted_concordance(lone, (1.0,), 5.0) is None)

    extinct = (
        Observation("c", "s", 0.0, 1.0, False, (0.0,)),
        Observation("a", "s", 1.2, 2.0, True, (1.0,)),
        Observation("b", "s", 1.5, 3.0, False, (0.0,)),
    )
    r = evaluate(extinct, (1.0,), horizon=5.0)
    check("extinct G -> censoring_curve_nonpositive",
          (not r.estimable) and r.reason == CENSORING_SUPPORT_LOST, r.reason)
    check("pairwise flags same", pairwise_weighted_concordance(extinct, (1.0,), 5.0).reason
          == CENSORING_SUPPORT_LOST)

    no_events = (Observation("a", "s", 0.0, 2.0, True, (1.0,)),)
    r = evaluate(no_events, (1.0,), horizon=0.5)
    check("horizon before events", r.reason == NO_EVENT_IN_HORIZON, r.reason)

    # Two strata: one healthy ('s' = HAND), one degenerate ('z') -> global NA.
    extinct_z = tuple(
        Observation(r.subject, "z", r.start, r.stop, r.event, r.features)
        for r in extinct
    )
    mixed = HAND + extinct_z
    r = evaluate(mixed, (1.0,), horizon=5.0)
    check("any unsupported stratum -> global NA", not r.estimable and r.reason == CENSORING_SUPPORT_LOST, r.reason)
    check("per-stratum reports present", len(r.strata) == 2, len(r.strata))


# ---------------------------------------------------------------------------
# 4. Randomized equivalence fast vs pairwise vs shards vs summary merge
# ---------------------------------------------------------------------------
def random_cohort(rng, seed):
    n_subjects = rng.randint(1, 70)
    n_strata = rng.randint(1, 3)
    n_feat = rng.randint(1, 3)
    beta = tuple(rng.uniform(-1.5, 1.5) for _ in range(n_feat))
    strata = [f"st{k}" for k in range(n_strata)]
    centers = [f"c{k}" for k in range(rng.randint(1, 4))]
    rows = []
    bundles = {c: [] for c in centers}
    for i in range(n_subjects):
        subj = f"subj-{seed}-{i}"
        st = rng.choice(strata)
        center = rng.choice(centers)
        feats = tuple(rng.gauss(0, 1) for _ in range(n_feat))
        start = rng.uniform(0.0, 2.0)
        dur = rng.uniform(0.4, 8.0)
        stop = start + dur
        event = rng.random() < 0.55
        if rng.random() < 0.12 and dur > 1.5:
            mid = start + dur * rng.uniform(0.35, 0.65)
            r1 = Observation(subj, st, start, mid, False, feats)
            r2 = Observation(subj, st, mid, stop, event, feats)
            rows.extend([r1, r2])
            bundles[center].extend([r1, r2])
        else:
            r = Observation(subj, st, start, stop, event, feats)
            rows.append(r)
            bundles[center].append(r)
    horizon_choice = rng.choice([None, None, 1.0, 2.5, 4.0, 6.0, 100.0])
    return tuple(rows), beta, horizon_choice, bundles, centers


def test_random_equivalence():
    print("test_random_equivalence (300 seeded cohorts)")
    rng = random.Random(424242)
    mismatches = 0
    na_agreement = 0
    for seed in range(300):
        rows, beta, horizon, bundles, centers = random_cohort(rng, seed)
        fast = evaluate(rows, beta, horizon, method="fast")
        pair = pairwise_weighted_concordance(rows, beta, horizon)
        if fast.estimable != pair.estimable:
            mismatches += 1
            print(f"  seed {seed}: estimability mismatch fast={fast.estimable} pair={pair.estimable} "
                  f"reasons {fast.reason} vs {pair.reason}")
            continue
        if not fast.estimable:
            na_agreement += 1
            if fast.reason != pair.reason:
                mismatches += 1
                print(f"  seed {seed}: reason mismatch {fast.reason} vs {pair.reason}")
            continue
        if not close(fast.value, pair.value, 1e-11) or fast.pairs != pair.pairs:
            mismatches += 1
            print(f"  seed {seed}: value mismatch fast={fast.value!r} pair={pair.value!r} "
                  f"pairs {fast.pairs} vs {pair.pairs}")
        # Shard entry over center bundles.
        sv = weighted_concordance_shards(
            [(cname, crows) for cname, crows in bundles.items() if crows], beta, horizon)
        if sv is None or not close(float(sv), fast.value, 1e-14):
            mismatches += 1
            print(f"  seed {seed}: shards mismatch {sv} vs {fast.value}")
        # Censor summary merge reproduces direct tables.
        summaries = [center_censor_summary(cname, crows)
                     for cname, crows in bundles.items() if crows]
        merged = merge_censor_tables(summaries)
        for st, direct_steps in [(s, censor_table([r for r in rows if r.stratum == s]))
                                 for s in {r.stratum for r in rows}]:
            m = merged.get(st, ())
            if len(m) != len(direct_steps) or any(
                a.time != b.time or a.censored != b.censored or a.at_risk != b.at_risk
                or not close(a.product, b.product, 1e-14)
                for a, b in zip(direct_steps, m)):
                mismatches += 1
                print(f"  seed {seed} stratum {st}: censor summary merge mismatch")
    check("all 300 random cohorts agree across engines/shards/summaries", mismatches == 0,
          f"{mismatches} mismatches; NA cases agreed={na_agreement}")


# ---------------------------------------------------------------------------
# 5. CLI end-to-end on temp center files + model
# ---------------------------------------------------------------------------
def test_cli_end_to_end():
    print("test_cli_end_to_end")
    with tempfile.TemporaryDirectory() as tmp:
        c1 = os.path.join(tmp, "center_a.json")
        c2 = os.path.join(tmp, "center_b.csv")
        import json
        with open(c1, "w", encoding="utf-8") as fh:
            json.dump({"center": "center_a", "rows": [
                {"subject": "a1", "stratum": "s", "start": 0, "stop": 2, "event": True, "features": [1.0]},
                {"subject": "a2", "stratum": "s", "start": 0, "stop": 4, "event": False, "features": [0.0]},
            ]}, fh)
        with open(c2, "w", encoding="utf-8") as fh:
            fh.write("subject,stratum,start,stop,event,features\n")
            fh.write("b1,s,0,3,true,[2.0]\n")
            fh.write("b2,s,0,2,false,[1.0]\n")
        model_path = os.path.join(tmp, "model.json")
        with open(model_path, "w", encoding="utf-8") as fh:
            json.dump({"coefficients": [1.0], "method": "efron",
                       "baselines": [["s", [[2.0, 0.5], [3.0, 0.2]]]]}, fh)
        out_path = os.path.join(tmp, "out", "result.json")
        rc = run_cli(["--model", model_path, "--center", c1, "--center", c2,
                      "--horizon", "5", "--out", out_path, "--format", "text"])
        check("cli exit 0", rc == 0, rc)
        saved = json.load(open(out_path, encoding="utf-8"))
        # Same hand structure as HAND but split across two centers:
        # a1=A(event2,score1), a2=B(censor4,score0), b1=C(event3,score2), b2=D(censor2,score1)
        check("cli saved value == 25/34", close(saved["value"], 25 / 34, 1e-12), saved["value"])
        check("cli reports centers", set(saved["centers"]) == {"center_a", "center_b"}, saved["centers"])
        beta, method = load_model(model_path)
        check("load_model coefficients", beta == (1.0,) and method == "efron", (beta, method))
        loaded = load_center_file(c2)
        check("csv loader one bundle", len(loaded) == 1 and len(loaded[0][1]) == 2, loaded)

        # Data-dir discovery path with task.json horizon.
        ddir = os.path.join(tmp, "data")
        os.makedirs(os.path.join(ddir, "centers"))
        import shutil
        shutil.copy(c1, os.path.join(ddir, "center_a.json"))
        shutil.copy(model_path, os.path.join(ddir, "published_model.json"))
        with open(os.path.join(ddir, "task.json"), "w", encoding="utf-8") as fh:
            json.dump({"horizon": 5.0}, fh)
        rc2 = run_cli(["--data-dir", ddir])
        check("data-dir discovery exit 0", rc2 == 0, rc2)


# ---------------------------------------------------------------------------
# 6. Scale: fast engine handles a large cohort and stays exact vs a medium pair check
# ---------------------------------------------------------------------------
def test_scale():
    print("test_scale")
    rng = random.Random(7)
    n = 120000
    rows = []
    for i in range(n):
        st = f"st{i % 4}"
        start = rng.uniform(0, 3)
        stop = start + rng.uniform(0.5, 10)
        rows.append(Observation(f"p{i}", st, start, stop, rng.random() < 0.5,
                                (rng.gauss(0, 1), rng.gauss(0, 1))))
    import time
    t0 = time.perf_counter()
    rep = evaluate(tuple(rows), (0.7, -0.4), horizon=6.0)
    dt = time.perf_counter() - t0
    check("large cohort estimable", rep.estimable, rep.reason)
    check("large cohort runtime < 8s", dt < 8.0, f"{dt:.2f}s")
    print(f"    large run: n={n} pairs={rep.pairs} value={rep.value:.6f} time={dt:.2f}s")

    medium = tuple(rows[:1500])
    fast = evaluate(medium, (0.7, -0.4), horizon=6.0)
    pair = pairwise_weighted_concordance(medium, (0.7, -0.4), horizon=6.0)
    check("medium fast==pairwise", close(fast.value, pair.value, 1e-11) and fast.pairs == pair.pairs,
          (fast.value, pair.value, fast.pairs, pair.pairs))


def main():
    test_hand_example()
    test_ties_and_rules()
    test_non_estimable()
    test_random_equivalence()
    test_cli_end_to_end()
    test_scale()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} CHECK(S) FAILED")
        for name, detail in FAILURES:
            print(" -", name, detail)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
