-- Run after recording.sql. The run path includes the recording directory.
CREATE TEMP VIEW training AS
SELECT split_part(run, '/', -2) AS model, * FROM updates;

SELECT model, max(round_id) AS rounds, count(*) AS steps,
       round(avg(gradient_norm), 3) AS mean_norm,
       round(median(gradient_norm), 3) AS median_norm,
       countif(gradient_norm > 0.5) AS above_half,
       countif(NOT isfinite(gradient_norm)) AS nonfinite,
       round(avg(learning_rate) FILTER (round_id = 40), 8) AS rate_at_40
FROM training GROUP BY model ORDER BY model;

SELECT model, (round_id - 1) // 40 AS phase,
       round(avg(top1), 3) AS top1, round(avg(general_probability), 3) AS general,
       round(avg(win_mse), 4) AS win_mse
FROM training WHERE model IN ('v24-base', 'v26-base')
GROUP BY ALL ORDER BY model, phase;

CREATE TEMP VIEW full_games AS
SELECT split_part(run, '/', -2) AS model, * FROM games WHERE tier = 'full';

SELECT model, count(*) AS games, median(end_tick) AS median_ticks,
       countif(truncated) AS timeouts, round(avg(general_distance), 2) AS distance
FROM full_games WHERE model IN ('v24-base', 'v26-base') AND round_id BETWEEN 61 AND 120
GROUP BY model ORDER BY model;

CREATE TEMP VIEW seats AS
SELECT * FROM full_games JOIN players USING (run, game_id)
WHERE model IN ('v24-base', 'v26-base') AND round_id BETWEEN 61 AND 120;

SELECT model, count(*) AS seats, median(first_contact_tick) AS contact,
       count(first_sighting_tick) AS sightings, median(first_sighting_tick) AS first_sighting,
       countif(first_sighting_tick IS NOT NULL AND first_general_attack_tick IS NULL) AS seen_no_attack,
       countif(first_general_attack_tick BETWEEN first_sighting_tick AND first_sighting_tick + 50) AS attacked_in_50,
       count(first_general_attack_tick) AS attacked,
       countif(first_general_attack_tick IS NOT NULL AND winner = player) AS attacker_wins
FROM seats GROUP BY model ORDER BY model;

SELECT model, first_sighting_tick <= 400 AS early, count(*) AS sightings,
       round(100 * countif(winner = player) / count(*), 1) AS win_pct
FROM seats WHERE first_sighting_tick IS NOT NULL GROUP BY ALL ORDER BY model, early;

SELECT model, CASE WHEN tick < 100 THEN 1 WHEN tick < 500 THEN 2 ELSE 3 END AS phase,
       count(*) AS moves, countif(half) AS splits, round(100 * avg(half::INT), 2) AS half_pct
FROM full_games JOIN moves USING (run, game_id)
WHERE model IN ('v24-base', 'v26-base', 'v26-small') AND round_id BETWEEN 41 AND 60
GROUP BY ALL ORDER BY model, phase;

SELECT model, sum(2 * (end_tick - warmup_ticks)) AS seat_ticks
FROM full_games WHERE model IN ('v24-base', 'v26-base', 'v26-small') AND round_id BETWEEN 41 AND 60
GROUP BY model ORDER BY model;
