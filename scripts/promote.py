# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb"]
# ///
"""Champion-Challenger promotion gate for Shuai checkpoints.

Evaluates a challenger checkpoint against a frozen champion and anchor pool on paired unseen
maps, separating pure network strength (`raw:`) from opening/tactical assistance (`planned:`),
enforcing schema metadata verification, paired bootstrap CIs, exact sign-test significance,
and decision-latency bounds before recommending promotion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Any

import duckdb


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    meta = header.get("__metadata__", {})
    return {
        "path": str(path),
        "sha256": sha256,
        "format": meta.get("format", "unknown"),
        "obs": meta.get("obs", "v2 (legacy-default)"),
        "spatial": meta.get("spatial", "0") == "1",
        "shape": f"{meta.get('width')}x{meta.get('layers')}x{meta.get('heads')}x{meta.get('hidden')}",
    }


def parse_arena_output(output: str) -> dict[str, Any]:
    score = re.search(r" (\d+) - (\d+) .+, (\d+) draws", output)
    paired = re.search(
        r"Paired outcomes: (\d+) won-pair, (\d+) split/tied, (\d+) lost-pair \(sign-test p=([0-9.]+)\)",
        output,
    )
    ci = re.search(
        r"Paired bootstrap 95% win interval: ([0-9.]+)% to ([0-9.]+)%", output
    )
    lat = re.search(
        r"decision_p50_ms ([0-9.]+), decision_p95_ms ([0-9.]+), decision_p99_ms ([0-9.]+)",
        output,
    )
    if not (score and paired and ci and lat):
        raise RuntimeError(f"Could not parse arena score:\n{output}")
    wins, losses, draws = map(int, score.groups())
    total = max(wins + losses + draws, 1)
    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_pct": round(100.0 * wins / total, 1),
        "won_pairs": int(paired.group(1)),
        "split_pairs": int(paired.group(2)),
        "lost_pairs": int(paired.group(3)),
        "sign_p": float(paired.group(4)),
        "ci_low": float(ci.group(1)),
        "ci_high": float(ci.group(2)),
        "p50_ms": float(lat.group(1)),
        "p95_ms": float(lat.group(2)),
        "p99_ms": float(lat.group(3)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "challenger", type=Path, help="Candidate checkpoint (.safetensors)"
    )
    parser.add_argument(
        "champion", type=Path, help="Current champion checkpoint (.safetensors)"
    )
    parser.add_argument(
        "--anchors",
        type=Path,
        nargs="*",
        default=[],
        help="Additional anchor checkpoints",
    )
    parser.add_argument(
        "--pool", type=Path, required=True, help="Unseen paired map pool JSON"
    )
    parser.add_argument(
        "--games", type=int, default=64, help="Paired games per matchup (even)"
    )
    parser.add_argument("--seed", type=int, default=100, help="Pool sampling seed")
    parser.add_argument(
        "--device", default="cpu", help="Inference device for shuai arena"
    )
    parser.add_argument(
        "--max-p95-ms", type=float, default=150.0, help="Max p95 decision latency (ms)"
    )
    parser.add_argument(
        "--bin",
        type=Path,
        default=Path("target/release/shuai"),
        help="Path to shuai binary",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Parquet table of the matches"
    )
    args = parser.parse_args()
    if args.games < 16 or args.games % 2:
        parser.error(
            "use at least eight complete seat pairs for the bootstrap interval"
        )
    if args.out.exists():
        parser.error("choose a fresh output path")

    def freeze(path: Path) -> Path:
        action = "import" if path.is_file() else "path"
        return Path(
            subprocess.check_output(
                [args.bin, "model", action, path], text=True
            ).strip()
        )

    labels = [f"anchor:{p.stem}" for p in args.anchors]
    args.challenger = freeze(args.challenger)
    args.champion = freeze(args.champion)
    anchors = [freeze(p) for p in args.anchors]
    if len({args.challenger, args.champion, *anchors}) != 2 + len(anchors):
        parser.error("each role needs distinct weights")
    pool_sha = digest(args.pool)
    binary_sha = digest(args.bin)
    challenger_meta = inspect_checkpoint(args.challenger)
    champion_meta = inspect_checkpoint(args.champion)
    print(f"Challenger: {challenger_meta}")
    print(f"Champion:   {champion_meta}")

    opponents = [("champion", args.champion), *zip(labels, anchors, strict=True)]
    rows: list[dict[str, Any]] = []
    for policy in ("raw", "planned"):
        for label, opp_path in opponents:
            cmd = [
                str(args.bin),
                "arena",
                f"{policy}:{args.challenger}",
                f"{policy}:{opp_path}",
                "--pool",
                str(args.pool),
                "--seed",
                str(args.seed),
                "--games",
                str(args.games),
                "--device",
                args.device,
            ]
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            if digest(args.pool) != pool_sha or digest(args.bin) != binary_sha:
                raise ValueError("arena binary or pool changed during evaluation")
            for model in (args.challenger, opp_path):
                if digest(model) != model.stem:
                    raise ValueError("model changed during evaluation")
            parsed = parse_arena_output(proc.stdout)
            folder = next(
                line.removeprefix("Recording ")
                for line in proc.stdout.splitlines()
                if line.startswith("Recording ")
            )
            run = json.loads(
                subprocess.check_output([args.bin, "storage", "run", folder])
            )
            if [item["sha256"] for item in run["files"]][:3] != [
                binary_sha,
                args.challenger.stem,
                opp_path.stem,
            ]:
                raise ValueError("arena recorded different inputs")
            if sum(parsed[k] for k in ("wins", "losses", "draws")) != args.games:
                raise ValueError("incomplete arena results")
            rows.append(
                {
                    "run_id": run["run_id"],
                    "policy": policy,
                    "seed": args.seed,
                    "pool_sha": pool_sha,
                    "binary_sha": binary_sha,
                    "device": args.device,
                    "opponent": label,
                    "challenger_sha": challenger_meta["sha256"],
                    "opponent_sha": inspect_checkpoint(opp_path)["sha256"],
                    **parsed,
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table = duckdb.sql("SELECT unnest(?, recursive := true)", params=[rows])
    table.write_parquet(str(args.out))
    table.show(max_width=240)

    # Promotion criteria: beat champion on BOTH raw and planned (CI low > 50%, p < 0.05),
    # no regression (< 50% CI high) against any anchor, and p95 latency within clock budget.
    champ_rows = [r for r in rows if r["opponent"] == "champion"]
    beats_champion = all(r["ci_low"] > 50.0 and r["sign_p"] < 0.05 for r in champ_rows)
    no_anchor_regression = all(
        r["ci_high"] >= 50.0 for r in rows if r["opponent"] != "champion"
    )
    within_latency = all(r["p95_ms"] <= args.max_p95_ms for r in rows)
    promote = beats_champion and no_anchor_regression and within_latency
    print(
        f"\nVERDICT: {'PROMOTE' if promote else 'REJECT'} "
        f"(beats_champion={beats_champion}, no_anchor_regression={no_anchor_regression}, "
        f"within_latency={within_latency})"
    )
    return 0 if promote else 2


if __name__ == "__main__":
    sys.exit(main())
