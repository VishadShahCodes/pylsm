"""Does the model help every time, or was one search lucky?

    python -m evolve.repeats

For every seed, compares the search with the model against the same search without it (number
tuning only). Both pick their winner on validation and are scored once on held-out workloads.
"""

import json
from pathlib import Path

from .finalists import best_of
from .sandbox import Judge

HERE = Path(__file__).parent


def main() -> None:
    judge, rows = Judge(timeout=60), []
    seeds = sorted(int(f.stem.rsplit("_", 1)[1]) for f in (HERE / "runs").glob("paced_model_*.jsonl"))
    for seed in seeds:
        row = {"seed": seed}
        for kind in ("model", "control"):
            best = best_of(kind, judge, seed)
            row[kind] = {
                "round": best["round"],
                "train": round(best["score"], 4),
                "validation": round(best["validation"], 4),
                "held_out": round(judge.score(best["code"], "held_out")["score"], 4),
            }
        rows.append(row)
        print(row, flush=True)
    judge.close()
    (HERE / "repeats.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
