-- Run in the 2026-12-28-qualifier archive.
WITH moves AS (
    SELECT id, player, tick,
           tick - lag(tick) OVER (PARTITION BY id, player ORDER BY tick) AS gap
    FROM 'alpine-20261229/ticks.parquet'
    WHERE moved
)
SELECT id, player, count(*) AS orders,
       countif(tick >= 60) AS orders_since_60,
       countif(tick >= 60 AND gap = 2) AS two_tick_gaps
FROM moves GROUP BY ALL ORDER BY id, player;

SELECT id, tick, player, land, army
FROM 'alpine-20261229/ticks.parquet'
WHERE tick IN (100, 200, 300) ORDER BY id, tick, player;

SELECT report.late, report.decisions, slowest_ms
FROM read_json_auto('alpine-20261229/serve.jsonl')
WHERE report IS NOT NULL;

SELECT parse_filename(filename) AS run, count(DISTINCT seed) AS maps,
       countif(result = 'W') AS wins, countif(result = 'L') AS losses,
       countif(result = 'D') AS draws
FROM read_csv_auto(['alpine-20261229/*.csv', 'pilots/d_arena_eq_time_*.csv',
                    'pilots/d_arena_prog_*.csv'], filename = true)
GROUP BY ALL ORDER BY run;

SELECT run, max(seconds) / max(round) AS seconds_per_round,
       avg(played_s) AS play, avg(learned_s) AS learning, max(abs(first_kl)) AS first_kl
FROM 'tables/group_d_metrics.parquet' GROUP BY run ORDER BY run;

SELECT split_part(filename, '/', 2) AS run, count(*) AS games,
       count(winner) AS decisive, max(end_tick) AS last_tick
FROM read_parquet(['pilots/vit_s101/rec/rounds/*/games.parquet',
                   'pilots/geovit_d_s202/rec/rounds/*/games.parquet'], filename = true)
WHERE tier = 'full' GROUP BY ALL;

SELECT matchup, wins, losses, draws FROM 'tables/item17_search.parquet';
