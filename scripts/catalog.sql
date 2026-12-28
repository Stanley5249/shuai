-- Every run on this computer. sql.py sets the variables to the files in `shuai directory`.
-- Runs from before 2026-12-28 name their contenders in other ways.
CREATE TEMP TABLE runs AS
    WITH finishes AS (
        SELECT parse_dirpath(filename) AS run,
               (content::JSON->>'inputs_changed')::BOOLEAN AS inputs_changed
        FROM read_text(getvariable('finishes')) WHERE content <> ''
    ), files AS (
        SELECT parse_dirpath(filename) AS run, content::JSON AS info
        FROM read_text(getvariable('runs')) WHERE content <> ''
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
           coalesce((info->>'games')::BIGINT, 2 * (info->>'pairs')::BIGINT) AS games_each,
           (info->>'pool') IS NOT NULL AS uses_pool,
           info->>'terrain' AS terrain,
           inputs_changed,
           info
    FROM files LEFT JOIN finishes USING (run);

-- One row for each evaluation game, from the perspective of `bot`.
CREATE TEMP VIEW matches AS
    SELECT run, kind, started, uses_pool, inputs_changed, bot, coalesce(games.opponent, runs.opponent) AS opponent,
           games.seed, seat, outcome, turns, replay, error
    FROM (SELECT parse_dirpath(filename) AS run, * EXCLUDE (filename)
          FROM read_json(getvariable('games'),
                         format = 'newline_delimited', filename = true,
                         columns = {opponent: 'VARCHAR', seed: 'UBIGINT', seat: 'UTINYINT',
                                    outcome: 'VARCHAR', turns: 'UINTEGER', replay: 'VARCHAR',
                                    error: 'VARCHAR'})) games
    JOIN runs USING (run);

-- Wins count over all games, including draws. A run counts only if it finished every game against
-- the opponent, none of them invalid. `formal` runs are duels on the frozen pool whose programs
-- and weights stayed the same. Older runs did not record that, so they are never formal.
CREATE TEMP VIEW scores AS
    WITH complete AS (
        SELECT run, matches.opponent FROM matches JOIN runs USING (run)
        GROUP BY run, matches.opponent
        HAVING countif(outcome = 'invalid') = 0
           AND count(*) = coalesce(any_value(games_each), count(*))
    )
    SELECT bot, opponent, kind,
           kind = 'duel' AND uses_pool AND coalesce(NOT inputs_changed, false) AS formal,
           count(*) AS games,
           countif(outcome = 'win') AS wins, countif(outcome = 'loss') AS losses,
           countif(outcome = 'draw') AS draws, round(100 * wins / games, 1) AS win_percent,
           max(started) AS latest
    FROM matches JOIN complete USING (run, opponent) GROUP BY ALL;

-- What the arena measured. The metrics of training are in the views of recording.sql.
CREATE TEMP VIEW metrics AS
    SELECT run, started, revision, contender, m.opponent, name, value
    FROM (SELECT parse_dirpath(filename) AS run, * EXCLUDE (filename)
          FROM read_json(getvariable('metrics'),
                         format = 'newline_delimited', filename = true,
                         columns = {contender: 'VARCHAR', opponent: 'VARCHAR', name: 'VARCHAR',
                                    value: 'DOUBLE'})) m
    JOIN runs USING (run);
