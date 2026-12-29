-- Set runs to a directory or glob before loading these views.
CREATE OR REPLACE TEMP MACRO records(dataset, merge_columns := false) AS TABLE
    SELECT regexp_replace(filename, '/rounds/[^/]+/[^/]+$', '') AS run,
           * EXCLUDE (filename)
    FROM read_parquet(getvariable('runs') || '/rounds/*/' || dataset || '.parquet',
                      filename = true, hive_partitioning = false, union_by_name = merge_columns);

-- Optional columns stay queryable across trainers and recording versions.
CREATE OR REPLACE TEMP VIEW rounds AS
    FROM records('rounds', true)
    UNION ALL BY NAME SELECT NULL::VARCHAR AS run_id, NULL::UBIGINT AS attempt_id,
        NULL::FLOAT AS value_explained, NULL::FLOAT AS advantage_deviation WHERE false;
CREATE OR REPLACE TEMP VIEW updates AS
    SELECT u.* EXCLUDE (run_id, attempt_id), r.run_id, r.attempt_id
    FROM (FROM records('updates', true)
          UNION ALL BY NAME SELECT NULL::VARCHAR AS run_id, NULL::UBIGINT AS attempt_id WHERE false) u
    JOIN rounds r USING (run, round_id)
    UNION ALL BY NAME SELECT NULL::FLOAT AS grad_clip, NULL::BIGINT AS hidden_samples,
        NULL::FLOAT AS hidden_nll_sum, NULL::FLOAT AS policy_logit_span,
        NULL::FLOAT AS policy_grad_rms, NULL::BIGINT AS epoch, NULL::FLOAT AS kl,
        NULL::FLOAT AS ratio_outside_clip, NULL::FLOAT AS value_mse,
        NULL::BOOLEAN AS critic_only, NULL::FLOAT AS learn_ms,
        NULL::FLOAT AS grade_ms, NULL::FLOAT AS step_ms, NULL::FLOAT AS uniform_entropy WHERE false;
CREATE OR REPLACE TEMP VIEW games AS
    SELECT *, winner IS NULL AS truncated FROM records('games');
CREATE OR REPLACE TEMP VIEW players AS FROM records('players');
CREATE OR REPLACE TEMP VIEW decisions AS FROM records('decisions');
-- Needs a run from after 2026-12-30.
CREATE OR REPLACE TEMP MACRO coverage(dataset := 'coverage') AS TABLE
    SELECT * REPLACE (['behind', 'level', 'ahead'][army::INT + 1] AS army,
                      ['behind', 'level', 'ahead'][income::INT + 1] AS income,
                      ['nobody', 'us', 'them', 'both'][cities::INT + 1] AS cities)
    FROM records(dataset);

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

-- Bind optional files only when requested. Earlier runs lack gradient samples.
CREATE OR REPLACE TEMP MACRO gradients(dataset := 'gradients') AS TABLE
    SELECT g.*, u.run_id, u.attempt_id, u.epoch, u.learning_rate, u.gradient_norm,
           u.kl, u.ratio_outside_clip, u.policy_grad_rms
    FROM records(dataset) g JOIN updates u USING (run, round_id, optimizer_step);

CREATE OR REPLACE TEMP MACRO matrix_diagnostics(dataset := 'gradients') AS TABLE
    SELECT run, attempt_id, epoch, matrix, count(*) AS samples,
           median(gradient_l2) AS median_l2, max(max_abs) AS peak,
           avg(zero_ratio) AS zeros, median(update_ratio) AS median_update,
           max(update_ratio) AS max_update
    FROM gradients(dataset) GROUP BY ALL;

-- Flight timestamps are worker-side host durations. Missing spans stay null.
CREATE OR REPLACE TEMP MACRO flight_updates(path) AS TABLE
    WITH spans AS (
        SELECT run_id, attempt_id, round_id, optimizer_step,
               sum(host_ns) FILTER (name = 'shuai.play') / 1e6 AS worker_play_ms,
               sum(host_ns) FILTER (name = 'shuai.learn') / 1e6 AS worker_learn_ms,
               sum(host_ns) FILTER (name = 'shuai.backward') / 1e6 AS worker_backward_ms,
               sum(host_ns) FILTER (name = 'shuai.update') / 1e6 AS worker_update_ms,
               sum(host_ns) FILTER (name IN ('shuai.backward', 'shuai.update')) / 1e6 AS worker_step_ms
        FROM read_json(path, columns = {name: 'VARCHAR', run_id: 'VARCHAR',
            attempt_id: 'UBIGINT', round_id: 'UBIGINT', optimizer_step: 'UBIGINT', host_ns: 'BIGINT'})
        WHERE name IN ('shuai.play', 'shuai.learn', 'shuai.backward', 'shuai.update')
        GROUP BY ALL
    )
    SELECT u.*, worker_play_ms, worker_learn_ms, worker_backward_ms, worker_update_ms, worker_step_ms
    FROM updates u LEFT JOIN spans USING (run_id, attempt_id, round_id, optimizer_step);

CREATE OR REPLACE TEMP VIEW policy_behavior AS
    WITH choices AS (
        SELECT *, lag(source_tile) OVER w AS previous_source,
               lag(target_tile) OVER w AS previous_target
        FROM decisions
        WINDOW w AS (PARTITION BY run, game_id, player ORDER BY tick)
    )
    SELECT run, round_id, tier, count(*) AS choices,
           countif(source_tile IS NULL) AS passes, countif(half) AS half_moves,
           countif(previous_target = source_tile AND previous_source = target_tile) AS reversals
    FROM choices JOIN games USING (run, game_id) GROUP BY ALL;
