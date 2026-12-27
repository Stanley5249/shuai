-- Every run on this computer. `just sql` sets the variable `data` to `shuai directory`.
-- Runs from before 2026-12-28 name their contenders in other ways.
CREATE TEMP TABLE runs AS
    WITH files AS (
        SELECT parse_dirpath(filename) AS run, content::JSON AS info
        FROM read_text(getvariable('data') || '/**/run.json')
    )
    SELECT run,
           coalesce(info->>'kind',
                    CASE WHEN (info->'attempts') IS NOT NULL THEN 'train'
                         WHEN (info->'opponents') IS NOT NULL THEN 'arena'
                         ELSE 'duel' END) AS kind,
           info->>'run_id' AS run_id,
           to_timestamp(coalesce(info->>'started_unix_s',
                                 info->>'$.attempts[0].started_unix_s')::BIGINT) AS started,
           coalesce(info->>'revision', info->>'$.attempts[0].revision') AS revision,
           coalesce(info->>'$.contenders[0]',
                    (info->>'policy') || ':' ||
                    coalesce(info->>'$.files[2]', info->>'candidate')) AS bot,
           coalesce(info->>'$.contenders[1]', info->>'$.files[1]') AS opponent,
           coalesce(info->>'seed', info->>'$.config.seed')::HUGEINT AS seed,
           info
    FROM files;

-- One row for each evaluation game, from the perspective of `bot`.
CREATE TEMP VIEW matches AS
    SELECT run, kind, started, bot, coalesce(games.opponent, runs.opponent) AS opponent,
           games.seed, seat, outcome, turns, replay, error
    FROM (SELECT parse_dirpath(filename) AS run, * EXCLUDE (filename)
          FROM read_json(getvariable('data') || '/**/games.jsonl',
                         format = 'newline_delimited', filename = true,
                         columns = {opponent: 'VARCHAR', seed: 'UBIGINT', seat: 'UTINYINT',
                                    outcome: 'VARCHAR', turns: 'UINTEGER', replay: 'VARCHAR',
                                    error: 'VARCHAR'})) games
    JOIN runs USING (run);

-- Wins count over all valid games, including draws.
CREATE TEMP VIEW scores AS
    SELECT bot, opponent, kind, count(*) AS games,
           countif(outcome = 'win') AS wins, countif(outcome = 'loss') AS losses,
           countif(outcome = 'draw') AS draws, round(100 * wins / games, 1) AS win_percent,
           max(started) AS latest
    FROM matches WHERE outcome <> 'invalid' GROUP BY ALL;

-- What the arena measured. The metrics of training are in the views of recording.sql.
CREATE TEMP VIEW metrics AS
    SELECT run, started, revision, contender, m.opponent, name, value
    FROM (SELECT parse_dirpath(filename) AS run, * EXCLUDE (filename)
          FROM read_json(getvariable('data') || '/runs/*/metrics.jsonl',
                         format = 'newline_delimited', filename = true,
                         columns = {contender: 'VARCHAR', opponent: 'VARCHAR', name: 'VARCHAR',
                                    value: 'DOUBLE'})) m
    JOIN runs USING (run);
