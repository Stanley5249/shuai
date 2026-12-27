"""Play a candidate against frozen development snapshots on paired maps."""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def panel(root):
    opponents = {}
    for line in Path(__file__).with_name("opponents.sha256").read_text().splitlines():
        expected, name = line.split()
        if digest(root / name) != expected:
            raise ValueError(f"Unexpected opponent weights: {name}")
        opponents[name] = expected
    return opponents


def scores(path, seed, pairs):
    remaining = {(s, seat) for s in range(seed, seed + pairs) for seat in (0, 1)}
    counts = Counter()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["seed"]), int(row["seat"])
            if key not in remaining or row["result"] not in {"W", "L", "D"}:
                raise ValueError(f"Invalid game in {path}: {row}")
            remaining.remove(key)
            counts[row["result"]] += 1
    if remaining:
        raise ValueError(f"Missing games in {path}: {sorted(remaining)}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--shuai", type=Path, default=Path("target/release/shuai")
    )
    parser.add_argument("--seed", type=int, default=721043)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--policy", default="standard", help="Candidate policy, e.g. rollout[games=64]"
    )
    parser.add_argument(
        "--prior",
        type=Path,
        action="append",
        default=[],
        help="Extra snapshot, scored separately. Repeat for multiple rounds.",
    )
    args = parser.parse_args()
    if (
        args.pairs < 1
        or args.threads < 1
        or args.seed < 0
        or args.seed + args.pairs > 2**31
    ):
        parser.error("Use positive pairs and threads and development seeds below 2^31")
    if ":" in args.policy:
        parser.error("Pass the weights separately from the policy")
    opponents = panel(args.archive)
    schedule = {Path(name).parts[0]: args.archive / name for name in opponents}
    prior = {f"prior-{i}": path for i, path in enumerate(args.prior, 1)}
    schedule.update(prior)
    prior_hashes = {key: digest(path) for key, path in prior.items()}
    config = {
        "prior": {
            key: {"name": path.name, "sha256": prior_hashes[key]}
            for key, path in prior.items()
        },
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "binary": digest(args.shuai),
        "candidate": digest(args.candidate),
        "policy": args.policy,
        "opponents": opponents,
        "seed": args.seed,
        "pairs": args.pairs,
        "threads": args.threads,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "run.json").write_text(
        json.dumps(config, indent=2) + "\n", newline="\n"
    )
    first = (
        str(args.candidate)
        if args.policy == "standard"
        else f"{args.policy}:{args.candidate}"
    )
    total = Counter()
    mature = Counter()
    for label, opponent in schedule.items():
        path = args.output / f"{label}.csv"
        with path.with_suffix(".log").open("w") as log:
            subprocess.run(
                [
                    args.shuai,
                    "arena",
                    first,
                    opponent,
                    "--games",
                    str(2 * args.pairs),
                    "--seed",
                    str(args.seed),
                    "--threads",
                    str(args.threads),
                    "--no-replays",
                    "--results",
                    path,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        counts = scores(path, args.seed, args.pairs)
        if label not in prior:
            total.update(counts)
            if label != "v22-base":
                mature.update(counts)
        print(label, *(counts[key] for key in "WLD"), flush=True)
    if (
        digest(args.candidate) != config["candidate"]
        or digest(args.shuai) != config["binary"]
        or panel(args.archive) != opponents
        or any(digest(path) != prior_hashes[key] for key, path in prior.items())
    ):
        raise ValueError("Weights or program changed during the run")
    for label, counts in [("all", total), ("without-v22-R10", mature)]:
        print(
            label,
            *(counts[key] for key in "WLD"),
            f"{counts['W'] / counts.total():.1%}",
        )


if __name__ == "__main__":
    main()
