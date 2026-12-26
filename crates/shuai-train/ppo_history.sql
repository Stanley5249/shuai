-- For PPO logs from before Parquet recording. Keep separate attempts after a rollback.
CREATE OR REPLACE TEMP VIEW ppo_history AS
WITH lines AS (
    SELECT row_number() OVER () AS line_number, *
    FROM read_json(getvariable('runs') || '/metrics.jsonl', filename = true,
        format = 'newline_delimited', columns = {
            run: 'JSON', round: 'BIGINT', step: 'BIGINT', kl: 'DOUBLE', clipped: 'DOUBLE',
            entropy: 'DOUBLE', value_explained: 'DOUBLE', hidden_nll: 'DOUBLE',
            gradient_norm: 'DOUBLE', played_s: 'DOUBLE', learned_s: 'DOUBLE',
            gradients: 'STRUCT(matrix VARCHAR, gradient_l2 DOUBLE, max_abs DOUBLE, zero_ratio DOUBLE, update_ratio DOUBLE)[]'
        })
)
SELECT regexp_replace(filename, '/metrics.jsonl$', '') AS run,
       count(run) OVER (PARTITION BY filename ORDER BY line_number) AS attempt_id,
       round AS round_id, step AS optimizer_step, kl, clipped AS ratio_outside_clip,
       entropy, value_explained, hidden_nll, gradient_norm, played_s, learned_s, gradients
FROM lines;

SELECT run, attempt_id, round_id, optimizer_step, kl, ratio_outside_clip,
       entropy, value_explained, hidden_nll, gradient_norm, played_s, learned_s
FROM ppo_history WHERE kl IS NOT NULL ORDER BY run, attempt_id, round_id;
