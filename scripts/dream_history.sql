-- What PPO logs about imagination, the economy and earlier snapshots. Set the variable `runs` to
-- a folder or a glob of SHUAI_RECORD folders first. Older logs give no rows.
SET VARIABLE metric_files = (SELECT list(file) FROM glob([getvariable('runs') || '/metrics/*.parquet', getvariable('runs') || '/rounds/*/metrics.parquet']));
CREATE OR REPLACE TEMP VIEW dream_log AS
SELECT regexp_replace(filename, '/(rounds/[^/]+/metrics|metrics/[^/]+).parquet$', '') AS run,
       unnest(from_json(payload, '{"round":"BIGINT","policy_share":"DOUBLE","taught_share":"DOUBLE",
       "economy_mse":"DOUBLE[]","still_economy_mse":"DOUBLE[]",
       "league":"STRUCT(rival_round VARCHAR, games BIGINT, won BIGINT)",
       "dream":"STRUCT(boards DOUBLE, policy_kl DOUBLE, other_nll DOUBLE, win_mse DOUBLE, critic_mse DOUBLE, still_critic_mse DOUBLE, economy_mse DOUBLE, still_economy_mse DOUBLE, changed DOUBLE, changed_right DOUBLE, wrong_tiles DOUBLE, army_mse DOUBLE, still_army_mse DOUBLE)[]"}'))
FROM read_parquet(getvariable('metric_files'), filename=true)
WHERE (payload::JSON->>'round') IS NOT NULL;

-- One row per round and depth. Depth 0 only decodes the observed position. `still_*` is the error
-- of expecting no change, which a useful prediction has to beat.
CREATE OR REPLACE TEMP VIEW dreams AS
SELECT run, round, unnest(range(len(dream))) AS depth, unnest(dream, recursive := true)
FROM dream_log WHERE dream[1].boards > 0;

-- One row per round and horizon of the predicted economy, in ticks.
CREATE OR REPLACE TEMP VIEW economy AS
SELECT run, round, unnest([10, 50, 200]) AS horizon,
       unnest(economy_mse) AS mse, unnest(still_economy_mse) AS still_mse
FROM dream_log WHERE economy_mse IS NOT NULL;

-- Results against earlier snapshots. A run that improves beats old ones more often.
CREATE OR REPLACE TEMP VIEW league AS
SELECT run, round, unnest(league) FROM dream_log WHERE league.games > 0;
