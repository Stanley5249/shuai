-- Load recording.sql first. Older recordings have no per-head statistics.
SELECT run, round_id,
       count(*) AS updates,
       count(grad_clip) AS measured,
       countif(NOT isfinite(gradient_norm)) AS nonfinite,
       median(gradient_norm) AS median_norm,
       avg((gradient_norm > grad_clip)::INT) AS clipped_fraction,
       sum(hidden_samples) AS unseen,
       sum(hidden_nll_sum) / nullif(sum(hidden_samples), 0) AS hidden_nll,
       sum(policy_logit_span * samples) / nullif(sum(samples) FILTER (policy_logit_span IS NOT NULL), 0) AS logit_span,
       sqrt(sum(policy_grad_rms ** 2 * samples) / nullif(sum(samples) FILTER (policy_grad_rms IS NOT NULL), 0)) AS policy_grad_rms
FROM updates
GROUP BY run, round_id
ORDER BY run, round_id;
