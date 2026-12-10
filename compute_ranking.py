#!/usr/bin/env python3
"""Task entry point: censoring-corrected ranking proportion.

The real multi-center validation follow-up and the published model are passed
as arguments (or placed in ``/workspace/data`` with ``model.json`` and
``task.json``).  Examples:

    python3 -B compute_ranking.py \\
        --model /path/to/published_model.json \\
        --center /path/to/center_a.json --center /path/to/center_b.json \\
        --horizon 5

    python3 -B compute_ranking.py --data-dir /workspace/data

With no arguments it uses ``/workspace/data`` and writes
``/workspace/artifacts/ranking_proportion.json``.  A non-estimable cohort is
reported as ``{"estimable": false, "value": null, "reason": ...}``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hazardterrace.weighted_cli import main

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    argv = sys.argv[1:]
    if not argv:
        argv = [
            "--data-dir", os.path.join(here, "data"),
            "--out", os.path.join(here, "artifacts", "ranking_proportion.json"),
        ]
    raise SystemExit(main(argv))
