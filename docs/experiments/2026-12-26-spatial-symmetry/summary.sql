SELECT frame, count(*) AS views, sum(changed) AS flips,
       round(avg(tv), 3) AS policy_tv,
       round(avg(belief) FILTER (NOT known), 3) AS hidden_tv,
       round(avg(value_delta), 4) AS value_delta,
       countif(margin >= 0.1) AS confident,
       sum(changed) FILTER (margin >= 0.1) AS confident_flips
FROM read_csv('predictions.csv') GROUP BY frame ORDER BY frame;

WITH per_game AS (
    SELECT column0, count(*) AS n, sum(-ln(column3)) AS original,
           sum(-ln(column4)) AS ensemble, sum(column5::INT) AS hits,
           sum(column6::INT) AS ensemble_hits
    FROM read_csv('hidden.csv', header = false)
    GROUP BY column0
)
SELECT sum(n), sum(original)/sum(n), sum(ensemble)/sum(n),
       sum(hits), sum(ensemble_hits), countif(ensemble < original), count(*)
FROM per_game;
