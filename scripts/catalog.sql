-- The research export does not include accounts or preferences.
CREATE TEMP TABLE records AS
    FROM read_json(getvariable('records'), format='newline_delimited',
        columns={'table':'VARCHAR', folder:'VARCHAR', manifest:'VARCHAR', details:'VARCHAR',
                 sha:'VARCHAR', path:'VARCHAR', name:'VARCHAR', bytes:'BIGINT', number:'BIGINT'});
CREATE TEMP VIEW models AS
    SELECT sha, bytes FROM records WHERE "table"='model';
CREATE TEMP VIEW model_names AS
    SELECT name, sha FROM records WHERE "table"='name';
CREATE TEMP VIEW sources AS
    SELECT sha,path,details::JSON AS details FROM records WHERE "table"='source';
CREATE TEMP VIEW checkpoints AS
    SELECT DISTINCT sha, coalesce(details->>'$.origin.run_id',details->>'$.origin.export_session') AS run_id,
           coalesce(details->>'$.origin.round',details->>'$.origin.step')::BIGINT AS round
    FROM sources WHERE run_id IS NOT NULL AND round IS NOT NULL;
CREATE TEMP VIEW lineage AS
    SELECT DISTINCT sha, unnest((details->'$.origin.parents')::VARCHAR[]) AS parent FROM sources
    UNION SELECT sha, details->>'$.origin.initial_sha256' FROM sources
    WHERE (details->>'$.origin.initial_sha256') IS NOT NULL;

CREATE TEMP TABLE runs AS
    WITH finishes AS (
        SELECT folder AS run, (details::JSON->>'inputs_changed')::BOOLEAN AS inputs_changed
        FROM records WHERE "table"='finish'
    ), files AS (
        SELECT folder AS run, manifest::JSON AS info FROM records WHERE "table"='run'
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

-- Older attempts have no flight ID. Their source evidence can still name a flight.
CREATE TEMP VIEW attempts AS
    SELECT run, run_id, (attempt->>'attempt_id')::BIGINT AS attempt_id,
           (attempt->>'first_round')::BIGINT AS first_round, attempt->>'flight' AS flight,
           attempt->>'revision' AS revision, attempt AS details
    FROM (SELECT run, run_id, unnest((info->'attempts')::JSON[]) AS attempt FROM runs);

CREATE TEMP VIEW provenance AS
    SELECT sha, path, details->>'$.origin.kind' AS kind,
           details->>'$.origin.evidence' AS evidence,
           details->>'$.origin.initial.current_sha256' AS inferred_initial,
           details->>'$.origin.flight' AS flight, details->'origin' AS origin
    FROM sources;

-- One row for each evaluation game, from the perspective of `bot`.
CREATE TEMP VIEW matches AS
    SELECT run, kind, started, uses_pool, inputs_changed, bot, coalesce(games.opponent, runs.opponent) AS opponent,
           games.seed, seat, outcome, turns, replay, error
    FROM (SELECT folder AS run, unnest(from_json(details, '{"opponent":"VARCHAR","seed":"UBIGINT","seat":"UTINYINT","outcome":"VARCHAR","turns":"UINTEGER","replay":"VARCHAR","error":"VARCHAR"}'))
           FROM records WHERE "table"='game') games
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
    SELECT run, bot, opponent, kind,
           kind = 'duel' AND uses_pool AND coalesce(NOT inputs_changed, false) AS formal,
           count(*) AS games,
           countif(outcome = 'win') AS wins, countif(outcome = 'loss') AS losses,
           countif(outcome = 'draw') AS draws, round(100 * wins / games, 1) AS win_percent,
           max(started) AS latest
    FROM matches JOIN complete USING (run, opponent) GROUP BY ALL;

-- What the arena measured. The metrics of training are in the views of recording.sql.
CREATE TEMP VIEW metrics AS
    SELECT run, started, revision, contender, m.opponent, name, value
    FROM (SELECT parse_dirpath(parse_dirpath(filename)) AS run,
                 unnest(payload::JSON::STRUCT(contender VARCHAR, opponent VARCHAR, name VARCHAR, value DOUBLE))
          FROM read_parquet(getvariable('metrics'), filename=true)) m
    JOIN runs USING (run);


-- Keep each schedule separate even when a training output path gets reused.
CREATE TEMP VIEW evaluations AS
    SELECT runs.run_id, scores.*, runs.revision, runs.seed, runs.info->>'pool' AS pool,
           runs.info->>'device' AS device, runs.info->'files' AS inputs
    FROM scores JOIN runs USING (run);
