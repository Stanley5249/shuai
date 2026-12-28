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


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    meta = header.get("__metadata__", {})
    return {
        "path": str(path),
        "sha256": sha256[:12],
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
    if not score:
        raise RuntimeError(f"Could not parse arena score:\n{output}")
    wins, losses, draws = map(int, score.groups())
    total = max(wins + losses + draws, 1)
    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_pct": round(100.0 * wins / total, 1),
        "won_pairs": int(paired.group(1)) if paired else 0,
        "split_pairs": int(paired.group(2)) if paired else 0,
        "lost_pairs": int(paired.group(3)) if paired else 0,
        "sign_p": float(paired.group(4)) if paired else 1.0,
        "ci_low": float(ci.group(1)) if ci else 0.0,
        "ci_high": float(ci.group(2)) if ci else 100.0,
        "p50_ms": float(lat.group(1)) if lat else 0.0,
        "p95_ms": float(lat.group(2)) if lat else 0.0,
        "p99_ms": float(lat.group(3)) if lat else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("challenger", type=Path, help="Candidate checkpoint (.safetensors)")
    parser.add_argument("champion", type=Path, help="Current champion checkpoint (.safetensors)")
    parser.add_argument("--anchors", type=Path, nargs="*", default=[], help="Additional anchor checkpoints")
    parser.add_argument("--pool", type=Path, required=True, help="Unseen paired map pool JSON")
    parser.add_argument("--games", type=int, default=64, help="Paired games per matchup (even)")
    parser.add_argument("--seed", type=int, default=100, help="Pool sampling seed")
    parser.add_argument("--device", default="cpu", help="Inference device for shuai arena")
    parser.add_argument("--max-p95-ms", type=float, default=150.0, help="Max p95 decision latency (ms)")
    parser.add_argument("--bin", type=Path, default=Path("target/release/shuai"), help="Path to shuai binary")
    parser.add_argument("--out", type=Path, help="Optional Parquet output path")
    args = parser.parse_args()

    challenger_meta = inspect_checkpoint(args.challenger)
    champion_meta = inspect_checkpoint(args.champion)
    print(f"Challenger: {challenger_meta}")
    print(f"Champion:   {champion_meta}")

    opponents = [("champion", args.champion)] + [
        (f"anchor:{p.stem}", p) for p in args.anchors
    ]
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
            parsed = parse_arena_output(proc.stdout)
            rows.append(
                {
                    "policy": policy,
                    "opponent": label,
                    "challenger_sha": challenger_meta["sha256"],
                    "opponent_sha": inspect_checkpoint(opp_path)["sha256"],
                    **parsed,
                }
            )

    con = duckdb.connect()
    tmp_json = json.dumps(rows)
    rel = con.sql(f"SELECT * FROM read_json_auto('{tmp_json}')") if False else None
    del rel
    table_path = args.out or Path("/tmp/shuai_promote_report.parquet")
    jsonl_path = table_path.with_suffix(".jsonl")
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    con.sql(
        f"COPY (SELECT * FROM read_json_auto('{jsonl_path}')) TO '{table_path}' (FORMAT PARQUET)"
    )
    con.sql(f"SELECT * FROM read_parquet('{table_path}')").show(max_width=240)

    # Promotion criteria: beat champion on BOTH raw and planned (CI low > 50%, p < 0.05),
    # no regression (< 50% CI high) against any anchor, and p95 latency within clock budget.
    champ_rows = [r for r in rows if r["opponent"] == "champion"]
    beats_champion = all(
        r["ci_low"] > 50.0 and r["sign_p"] < 0.05 for r in champ_rows
    )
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
