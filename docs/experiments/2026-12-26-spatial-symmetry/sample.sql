WITH chosen AS (
    SELECT run, game_id FROM games
    WHERE tier = 'full' AND width <= 21 AND height <= 21
      AND warmup_ticks = 0 AND end_tick > 300
    ORDER BY md5(game_id) LIMIT 24
)
SELECT game_id, any_value(setup_json),
       list([tick, player, source_tile, target_tile, half::INT] ORDER BY sequence)
FROM chosen JOIN records('maps') USING (run, game_id) JOIN moves USING (run, game_id)
WHERE tick < 300 GROUP BY run, game_id ORDER BY game_id
