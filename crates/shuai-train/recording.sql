-- Set runs to a directory or glob before loading these views.
CREATE OR REPLACE TEMP MACRO records(dataset, merge_columns := false) AS TABLE
    SELECT regexp_replace(filename, '/rounds/[^/]+/[^/]+$', '') AS run,
           * EXCLUDE (filename)
    FROM read_parquet(getvariable('runs') || '/rounds/*/' || dataset || '.parquet',
                      filename = true, hive_partitioning = false, union_by_name = merge_columns);

-- Schema 2 rounds recorded before flight correlation lack these two columns.
CREATE OR REPLACE TEMP VIEW rounds AS
    FROM records('rounds', true)
    UNION ALL BY NAME SELECT NULL::VARCHAR AS run_id, NULL::UBIGINT AS attempt_id WHERE false;
CREATE OR REPLACE TEMP VIEW updates AS
    SELECT u.*, r.run_id, r.attempt_id
    FROM records('updates', true) u JOIN rounds r USING (run, round_id)
    UNION ALL BY NAME SELECT NULL::FLOAT AS grad_clip, NULL::BIGINT AS hidden_samples,
        NULL::FLOAT AS hidden_nll_sum, NULL::FLOAT AS policy_logit_span,
        NULL::FLOAT AS policy_grad_rms WHERE false;
CREATE OR REPLACE TEMP VIEW games AS
    SELECT *, winner IS NULL AS truncated FROM records('games');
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

CREATE OR REPLACE TEMP VIEW maps AS
    SELECT run, game_id, setup_json::JSON AS setup FROM records('maps');
CREATE OR REPLACE TEMP VIEW moves AS FROM records('moves');
CREATE OR REPLACE TEMP VIEW exits AS FROM records('exits');

-- Filter by run as well as game_id when comparing experiments with the same seed.
CREATE OR REPLACE TEMP MACRO replay(run_path, id) AS TABLE
    SELECT game_id, end_tick, winner, setup,
           (SELECT sum(executed_moves) FROM players
            WHERE run = run_path AND game_id = id) AS move_count,
           coalesce((SELECT list(struct_pack(player := player, start := source_tile,
                                             "end" := target_tile, half := half, turn := tick)
                                 ORDER BY sequence)
                     FROM moves WHERE run = run_path AND game_id = id), []) AS moves,
           coalesce((SELECT list([player, tick] ORDER BY sequence)
                     FROM exits WHERE run = run_path AND game_id = id), []) AS exits
    FROM games JOIN maps USING (run, game_id)
    WHERE run = run_path AND game_id = id;
