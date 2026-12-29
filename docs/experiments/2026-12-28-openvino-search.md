# Can V4800 search without a Tenstorrent card?

Yes. On a Core Ultra 7 265K, OpenVINO on the Arrow Lake GPU and the processor together answer a 64-game search in about 240 ms. A tick lasts 500 ms.

## Which device should the search use?

Milliseconds for one network call from host inputs to host outputs, measured in Python with fixed batches.

| Boards |  GPU | CPU, 8 threads |
| -----: | ---: | -------------: |
|     64 | 11.2 |           11.4 |
|    128 | 18.9 |           22.5 |
|    256 | 35.0 |     not tested |

With 64 boards on each at the same time, the GPU took 10.8 ms and the processor 13.0 ms. So they hardly slow each other, and `openvino` splits every batch between them. The processor was slower with 12 or 20 threads than with 8.

Milliseconds for a whole search with 64 games, 4 candidates and 16 ticks, one match at a time.

| Device                     |     p50 |      p95 |      p99 |
| -------------------------- | ------: | -------: | -------: |
| `openvino`                 |     236 |      242 |      243 |
| `openvino`, no CPU pinning | 343-373 | not kept | not kept |
| `openvino-cpu`             |     388 | not kept |      401 |

Keep `ENABLE_CPU_PINNING` on, which is the default of OpenVINO.

## Does it work at generals.io?

One custom game on 2026-12-28 played the search on `tt` against the search on `openvino`. The round trip to the server took about 220 ms. This shows only that both keep up.

| Device     | Searches | p50 | p95 | Longest |
| ---------- | -------: | --: | --: | ------: |
| `tt`       |      172 | 147 | 165 |     175 |
| `openvino` |      210 | 261 | 272 |     287 |

The card fills its batch, so it played about 512 games per search. OpenVINO played 64.

## Does it make the bot stronger?

Probably. With the live limits, the search beat `planned:V4800` by 13 to 7 on 10 generated maps, each played from both seats. The 95% Wilson interval of the score is 43% to 82%, so 20 games alone cannot exclude an even match. The score is close to the [134 to 66](2026-12-27-search-controls.md) of the card against the policy without search. The slowest 1% of decisions took more than 251 ms.

The stronger `L20000` runs the same way. On 2026-12-30 `rollout:L20000` beat `planned:L20000` by 15 to 5 on another 10 generated maps, with a paired bootstrap interval of 60% to 90%. Its 2,260 searches took 240 ms at p50, 271 ms at p99 and at most 326 ms. The run ID is `99aca4dc40f509fc`. It also won both games of a duel over Socket.IO against `planned:V4800`.

No setting of the search changed. A temperature of 0.02 looked better on fixed positions but still needs a match.

## What about a laptop?

An earlier branch measured a Core Ultra 9 185H on Windows with the Arc GPU alone. With 32 games, a search took 202 ms at p50 and 241 ms at p95. With 64 games, p95 was between 432 and 653 ms, so it missed ticks. Start with `rollout[games=32]` there. The new program has not run on that laptop.

## Reproduce

```sh
pixi run cargo shuai arena "rollout[budget=150,deadline=240]:V4800" planned:V4800 \
  --games 20 --seed 8100100 --threads 1 --device openvino
```

Set `RUST_LOG=shuai_search=debug` to log the time of each search.
