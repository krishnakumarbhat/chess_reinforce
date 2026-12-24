# chess_reinforce ♟️🧠

[![CI](https://github.com/krishnakumarbhat/chess_reinforce/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakumarbhat/chess_reinforce/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)

A small transformer that learns chess only by playing against itself, with
policy gradients (PPO). It knows the legal moves and nothing else: no opening
book, no human games, no search.

## Result

One run on a laptop with an RTX 3050: 400 rounds of 128 games in 82 minutes,
including the test games. Each test is 200 games, half of them as White.

| Round | Against a random player: win / draw / loss | Score | Against a capture player: win / draw / loss | Score |
| --- | --- | --- | --- | --- |
| 0 | 15 / 173 / 12 | 0.507 | 0 / 180 / 20 | 0.450 |
| 50 | 24 / 172 / 4 | 0.550 | 1 / 170 / 29 | 0.430 |
| 100 | 25 / 175 / 0 | 0.562 | 1 / 188 / 11 | 0.475 |
| 150 | 37 / 161 / 2 | 0.588 | 0 / 182 / 18 | 0.455 |
| 200 | 45 / 152 / 3 | 0.605 | 0 / 184 / 16 | 0.460 |
| 250 | 61 / 133 / 6 | 0.637 | 0 / 182 / 18 | 0.455 |
| 300 | 54 / 146 / 0 | 0.635 | 3 / 179 / 18 | 0.463 |
| 350 | 68 / 131 / 1 | 0.667 | 4 / 176 / 20 | 0.460 |
| 400 | 47 / 151 / 2 | 0.613 | 0 / 182 / 18 | 0.455 |

The score counts a draw as half a win. The capture player always takes the most
valuable piece it can, and moves at random otherwise.

- **It learns something:** losses against the random player fall from 12 to
  about 3 in 200 games, and wins rise from 15 to about 50.
- **It is still a weak player.** Most games against the random player are draws,
  although it is far ahead: in 200 extra games, the 148 draws had a median lead of
  17 points of material (a queen is 9). It cannot give mate reliably within 200
  half moves.
- **It is clearly weaker than the capture player.** In the last six tests it won
  17, drew 1,066 and lost 117 of 1,200 games, and the score did not improve. The
  draws flatter it: in 200 extra games it was a median 13 points behind in them.
- This is one training run. A second run can end differently.

## How it works

```mermaid
flowchart LR
    B[Board, seen by the player to move<br/>64 squares x 12 piece types] --> T[Transformer<br/>4 layers, width 128]
    T --> P[Policy: 4,168 moves]
    T --> V[Value: expected result]
    P -->|legal moves only| G[128 games against itself]
    G -->|result minus expected result| L[PPO update]
    V --> L
    L --> T
```

- The board is turned so that the network always plays "upwards". One network
  therefore plays both colours.
- 4,096 numbers stand for "from square, to square" and 72 more for promotions to
  knight, bishop or rook. A plain pawn move to the last row means a queen.
- A move becomes more likely when the game ends better than the value head
  expected, and less likely when it ends worse.

## Quick start

```bash
git clone https://github.com/krishnakumarbhat/chess_reinforce.git
cd chess_reinforce/chess_dl
pip install -r requirements.txt

python -m pytest -q tests                    # under a minute
python main.py --rounds 2 --games 8          # short trial, works on a CPU
python main.py --rounds 400 --eval-every 25  # the run above
```

Every round is written to `runs/self_play/history.json`, and the network to
`runs/self_play/model.pt`.

## What was repaired

The first version could not learn. These faults were measured before the repair:

| Fault | Effect |
| --- | --- |
| Promotion moves got numbers up to 19,512, but the network had 4,672 outputs | 26 of 30 self-play games crashed |
| The board was reshaped along the wrong axis | up to 8 pieces on one "square" |
| The player to move was not part of the input | the same input for White and Black |
| The transformer mixed the boards of one batch (`batch_first` was missing) | the answer for a position changed with its neighbours |
| The policy was trained to repeat its own moves, whatever the result | winning did not matter |

The tests in `chess_dl/tests` cover these cases.

## Limits

- The network does not see castling rights, en passant or repeated positions.
- It plays its first idea. There is no tree search as in AlphaZero.
- `main.py` and `main.test.py` in the root folder are an early trial with another
  library. They are not part of this training.
- `chess_dl/debug_compare.py` trains nothing. Its Elo numbers come from fixed
  assumptions and are not measured playing strength.

## Files

```
chess_dl/
├── main.py                          training and command line
├── src/models/chess_transformer.py  the network
├── src/training/train_utils.py      board and move numbers
├── src/training/self_play.py        games, test opponents, matches
└── tests/test_chess.py
```

## License

MIT License
