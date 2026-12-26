# Did two rewrites of the hybrid search help?

No. Keep S1, the hybrid search at `bb835cd`, as the baseline. S2 and S3a each won 11 fewer games than S1 against the same opponents on the same maps. Ten maps cannot show that either one is worse, but neither gives a reason to replace S1.

## What did we compare?

All three used the small round 120 weights with `hybrid[sims=32,batch=16,static=1.0]`, seeds 721043 through 721052 and both seats. The opponents played the standard policy. Each cell lists wins and losses. No game was a draw.

| Opponent         |      S1 |      S2 |     S3a |
| ---------------- | ------: | ------: | ------: |
| run-base-60r R60 |  12 / 8 |  9 / 11 |  5 / 15 |
| v21-base R80     |  11 / 9 |  8 / 12 |  8 / 12 |
| v22-base R10     |  13 / 7 |  11 / 9 |  11 / 9 |
| v23-base R60     |  9 / 11 |  8 / 12 |  6 / 14 |
| v24-base R120    | 10 / 10 |  8 / 12 |  9 / 11 |
| v25-corr R60     |  7 / 13 |  7 / 13 |  12 / 8 |
| Panel            | 62 / 58 | 51 / 69 | 51 / 69 |
| Own R90          |  11 / 9 |  12 / 8 |  6 / 14 |

Both rewrites change the panel win rate by -9.2 points. Resampling whole maps gives a 95% interval of -20.0 to +2.5 points for S2 and -23.3 to +5.0 points for S3a. The six opponents share ten maps, so 120 games hold much less evidence than 120 separate maps would.

## What remains unknown?

S3a changed several things at once: splitting the work on large boards, skipping the network when `static=1.0`, dropping losing attacks on neutral cities and gathering an army before a general kill. This comparison cannot say which one cost games. Test each alone before using it again.

The CSVs, logs and binary hashes are in the local archive under `2026-12-26-search-eval`. `wip-neon-s3a/s3a.patch` holds the S3a source on top of `bb835cd`. No saved source is confirmed to match S2, so only its binary hash identifies it. The build at `b4c29cd` with one view repeats all 20 S1 results and game lengths against v24-base.
