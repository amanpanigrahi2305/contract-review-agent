"""Build the fixed, seeded evaluation samples.

- test: 60 contracts sampled from the official CUAD *test* split (102 contracts).
- dev:  10 contracts sampled from the official CUAD *train* split, so dev and test never
        overlap. All tuning and error analysis use dev only.

Writes evals/splits/{test,dev}.json (titles + text hashes; no contract text).
"""

from __future__ import annotations

import argparse
import json
import random

from evals.cuad import ALL_LABELS, SPLITS_DIR, category_labels, load_split, master_answers_for

SEED = 2305
TEST_N = 60
DEV_N = 10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    for split in ("test", "train"):
        missing = set(ALL_LABELS) - category_labels(split)
        if missing:
            raise SystemExit(f"clause labels not found in CUAD {split} split: {sorted(missing)}")
    print("clause labels match CUAD:", ", ".join(ALL_LABELS))

    test_all = load_split("test")
    train_all = load_split("train")
    overlap = set(test_all) & set(train_all)
    if overlap:
        raise SystemExit(f"CUAD train/test overlap: {sorted(overlap)[:3]}")

    rng = random.Random(args.seed)
    test_titles = rng.sample(sorted(test_all), TEST_N)
    dev_titles = rng.sample(sorted(train_all), DEV_N)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, titles, source, pool in (
        ("test", test_titles, "test", test_all),
        ("dev", dev_titles, "train", train_all),
    ):
        spec = {
            "name": name,
            "source_split": source,
            "seed": args.seed,
            "n": len(titles),
            "titles": titles,
            "text_sha256": {t: pool[t].sha256 for t in titles},
        }
        (SPLITS_DIR / f"{name}.json").write_text(json.dumps(spec, indent=2) + "\n")
        n_present = sum(pool[t].present(c) for t in titles for c in pool[t].labels)
        n_master = sum(master_answers_for(t) is not None for t in titles)
        print(
            f"{name}: {len(titles)} contracts from CUAD {source} split, "
            f"{n_present} labeled clause instances, {n_master} with master answers"
        )


if __name__ == "__main__":
    main()
