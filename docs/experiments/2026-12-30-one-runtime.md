# Can OpenVINO replace our own forward pass?

[Experiments](README.md) | [Performance ideas](../ideas/performance.md)

Yes. It plays the same games at nearly the same speed, so the hand-written code for processors is gone. A faster encoder also made the host 1.3 times as fast in training, but the card limits what that saves.

All measurements used 12 efficiency cores (8 to 19) of a Core Ultra 7 265K, because a live game used the others. Repeat them on the whole computer before relying on the absolute times.

## Is OpenVINO as fast as our own code?

`cargo shuai arena` played `L20000` against an older model from revision `59a673e` and from the new code. Both gave the same score in every row.

| Bots              | Games | Hand-written | OpenVINO |
| ----------------- | ----: | -----------: | -------: |
| One view per move |    64 |       10.5 s |   12.1 s |
| `raw[views=8]`    |    12 |       34.1 s |   31.9 s |

The OpenVINO run needs about a second more to compile the networks. Its answers differ from the reference by 0.00003 at most, and the number of threads does not change them.

## Why does each game get its own compiled network?

One compiled network with 12 streams took about 15 seconds for the 64 games. The games and the streams used 24 threads, every board moved from one to the other, and the median move took 2.6 ms instead of 2.1 ms. A copy per game with one stream runs in the thread that asks.

A search is different. One thread sends its batches, so it uses one copy with all cores. Streams made it more than three times slower.

The processor and the GPU do not take work from a shared queue. They round differently, so the same seed would give different games.

## How much can a faster host save?

The trainer played 12 rounds of PPO from `L20000` with seed 401. All metrics stayed bit-for-bit the same.

| Per round            | Before |  After |
| -------------------- | -----: | -----: |
| Play                 | 1.07 s | 0.78 s |
| Learning on the card | 0.25 s | 0.25 s |

Three changes did this. The encoder no longer takes branches that depend on the tile, because the processor guessed them wrong. The list of legal actions is one flat vector. Labels for imagined positions are only made when the run uses them.

Earlier runs on the whole computer played a round in 0.50 to 0.60 seconds, and never faster than 0.503 seconds, which is the time of the card. So a full run gains at most about a tenth. The rest shows up when training shares the computer with other work.
