-- Run in the 2026-12-29-bounty archive.
-- Decided games per run and 50 rounds.
SELECT split_part(filename, '/', 2) AS arm,
       (split_part(filename, '/', 5)::INT - 1) // 50 * 50 AS after_round,
       count(*) AS games, round(100 * avg((winner IS NOT NULL)::INT), 1) AS decided_percent,
       median(end_tick) AS median_end
FROM read_parquet('p11_long/*/rec/rounds/*/games.parquet', filename = true)
GROUP BY ALL ORDER BY ALL;

-- Passes among the sampled decisions.
SELECT split_part(filename, '/', 2) AS arm,
       split_part(filename, '/', 5)::INT // 50 * 50 AS from_round,
       round(100 * avg((source_tile IS NULL)::INT), 1) AS pass_percent
FROM read_parquet('p11_long/*/rec/rounds/*/decisions.parquet', filename = true)
GROUP BY ALL ORDER BY ALL;

-- Entropy, the gate and the time of each run.
SELECT split_part(filename, '/', 2) AS arm, max(round) AS rounds,
       min(round) FILTER (stage = 4) AS first_round_at_last_stage,
       avg(entropy) FILTER (round > 550) AS last_entropy, max(abs(first_kl)) AS first_kl,
       sum(played_s + learned_s) / max(round) AS seconds_per_round
FROM read_json('p11_long/*/rec/metrics.jsonl', format = 'newline_delimited',
               filename = true, union_by_name = true)
WHERE round IS NOT NULL GROUP BY arm ORDER BY arm;

-- The two search comparisons, by map.
WITH maps AS (
    SELECT parse_filename(filename) AS change, map,
           avg(CASE outcome WHEN 'win' THEN 1 WHEN 'draw' THEN 0.5 ELSE 0 END) AS score
    FROM read_json(['device/views.log', 'device/reuse.log'], format = 'newline_delimited',
                   ignore_errors = true, filename = true, union_by_name = true)
    WHERE outcome IS NOT NULL GROUP BY ALL
)
SELECT change, count(*) AS maps, avg(score) AS score,
       avg(score) - 1.96 * stddev(score) / sqrt(count(*)) AS low,
       avg(score) + 1.96 * stddev(score) / sqrt(count(*)) AS high
FROM maps GROUP BY change ORDER BY change;
