-- tt-pilot supplies the flight column on both workload and device tables.
SELECT u.flight, u.run_id, u.attempt_id, u.round_id, u.optimizer_step,
       u.policy_loss, u.entropy, e.start_ns, e.end_ns,
       (e.end_ns - e.start_ns) / 1e6 AS host_ms, sum(r.ns) / 1e6 AS chip_ms
FROM updates u
JOIN events e ON e.flight = u.flight AND e.name = 'shuai.learn'
    AND e.text = u.run_id AND e.c = u.attempt_id
    AND e.a = u.round_id AND e.b = u.optimizer_step
LEFT JOIN replays r ON r.flight = u.flight AND r.chip = 0
    AND r.start_ns BETWEEN e.start_ns AND e.end_ns
GROUP BY ALL
