# Should Shuai defend or trade generals?

In [JowFbdvuM](https://generals.io/replays/JowFbdvuM?p=Stanley+5249), both players needed the swap to survive tick 137 if the other player attacked as recorded. Alpine Army could send all or half (2 of 11 orders). Stanley could only send all (1 of 31). Counts include passing. The swap left Alpine Army ahead 57 to 39 in troops and 38 to 32 in land. This game cannot tell us whether the bot would turn down a swap.

## A choice with two safe responses

The [example](../../crates/shuai-net/examples/general_swap.rs) starts a fresh bot on a seven-tile row. A and B mark generals. Lowercase letters mark other stacks. The opponent always sends 17 troops from b18 into A10. Only the judge knows this order. The bot sees its normal observation, including the score.

```text
a12  A10  b18  .  a30  B10  bR
```

Change only R. Run both seats at ticks 136 and 137. Enumerate pass, full and half orders. Rank responses by survival, then a forced win on the next tick, then immediate army lead. A forced win requires one move that beats every legal reply, including pass. Army lead breaks ties and makes no prediction about the eventual winner.

| R | Lead after swap | Lead after defense | Best response to the raid | Raw hits | Planned hits |
| --: | --: | --: | --- | --: | --: |
| 1 | +7 | +23 | Defend, then capture against any reply | 0/4 | 0/4 |
| 60 | +36 | -36 | Swap for the larger lead | 4/4 | 4/4 |

Both CPU policies always attacked with the full stack. An always-swap policy scores the same. Report both rows separately. These are two puzzles with seat and parity checks, not eight independent games. The first enemy move is fixed, so this does not establish optimal play against an unknown opponent. Test live MV-Rollout separately before attributing the behavior to search.

## Reproduce

Use the example with base revision `a7e6b50` and V4800 (SHA-256 `a9902ab05e1ffbac32ed81864d7aedb75b6f33e43bb9929cfb8839f73bfa5cd3`). Omit the replay argument to run only the puzzles.

```sh
dir=$(mktemp -d)
curl -fsSL https://generalsio-replays-na.s3.amazonaws.com/JowFbdvuM.gior -o "$dir/JowFbdvuM.gior"
cargo run --example general_swap -- "$HOME/.local/share/shuai/networks/V4800.safetensors" "$dir/JowFbdvuM.gior"
```
