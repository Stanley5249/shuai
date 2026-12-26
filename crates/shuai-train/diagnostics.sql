-- Load recording.sql first. Older recordings have no per-head statistics.
SELECT run, attempt_id, round_id, epoch, critic_only,
       count(*) AS updates,
       count(grad_clip) AS measured,
       avg(learning_rate) AS mean_rate, avg(entropy) AS entropy,
       avg(kl) AS mean_kl, max(kl) AS max_kl,
       avg(ratio_outside_clip) AS ratio_outside_clip,
       avg(value_mse) AS value_mse, avg(win_mse) AS win_mse,
       avg(learn_ms) AS learn_ms, avg(grade_ms) AS grade_ms,
       avg(step_ms) AS step_ms, quantile_cont(step_ms, 0.95) AS p95_step_ms,
       countif(NOT isfinite(gradient_norm)) AS nonfinite,
       median(gradient_norm) AS median_norm,
       avg((gradient_norm > grad_clip)::INT) AS clipped_fraction,
       sum(hidden_samples) AS unseen,
       sum(hidden_nll_sum) / nullif(sum(hidden_samples), 0) AS hidden_nll,
       sum(policy_logit_span * samples) / nullif(sum(samples) FILTER (policy_logit_span IS NOT NULL), 0) AS logit_span,
       sqrt(sum(policy_grad_rms ** 2 * samples) / nullif(sum(samples) FILTER (policy_grad_rms IS NOT NULL), 0)) AS policy_grad_rms
FROM updates
GROUP BY ALL
ORDER BY run, round_id, epoch;
