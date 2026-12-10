#!/usr/bin/env python3
"""Print unverified TRIZ group suggestions from the trained native teacher."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.triz_wave_teacher import triz_group_scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem")
    parser.add_argument("--improves", required=True)
    parser.add_argument("--worsens", required=True)
    parser.add_argument("--condition", action="append", default=[])
    parser.add_argument("--constraint", action="append", default=[])
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/triz/triz-wave-teacher.v1.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    case = {"problem": args.problem, "contradiction": {"improves": args.improves, "worsens": args.worsens},
            "conditions": args.condition or ["caller supplied condition"],
            "constraints": args.constraint or ["caller supplied constraint"]}
    scores = triz_group_scores(case, args.checkpoint)
    result = {"status": "unverified", "checkpoint": str(args.checkpoint),
              "groups": [{"group": i + 1, "score": score} for i, score in enumerate(scores)],
              "note": "Scores are candidate hypotheses, not verified TRIZ recommendations."}
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else result["note"] + "\n" +
          "\n".join(f"group {x['group']}: {x['score']:.4f}" for x in result["groups"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
