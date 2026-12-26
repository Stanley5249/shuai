-- Set runs to a directory or glob before loading these views.
CREATE OR REPLACE TEMP MACRO records(dataset) AS TABLE
    SELECT regexp_replace(filename, '/rounds/[^/]+/[^/]+$', '') AS run,
           * EXCLUDE (filename)
    FROM read_parquet(getvariable('runs') || '/rounds/*/' || dataset || '.parquet',
                      filename = true, hive_partitioning = false);

CREATE OR REPLACE TEMP VIEW rounds AS FROM records('rounds');
CREATE OR REPLACE TEMP VIEW updates AS FROM records('updates');
CREATE OR REPLACE TEMP VIEW games AS
    SELECT *, winner IS NULL AS truncated,
           CASE WHEN sampled THEN run || '/rounds/' || printf('%06d', round_id)
                || '/' || game_id || '.gior' END AS replay
    FROM records('games');
CREATE OR REPLACE TEMP VIEW players AS FROM records('players');
CREATE OR REPLACE TEMP VIEW decisions AS FROM records('decisions');

CREATE OR REPLACE TEMP VIEW player_games AS
    SELECT *, winner = player AS won
    FROM games JOIN players USING (run, game_id);

CREATE OR REPLACE TEMP VIEW outcomes AS
    SELECT run, round_id, tier, count(*) AS games,
           countif(truncated) AS timeouts,
           avg(end_tick - warmup_ticks) AS mean_played_ticks
    FROM games GROUP BY ALL;
