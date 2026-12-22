# rl_tic_tac_toe

C++20 implementation of tabular **Q-learning** with only self-play for Tic-Tac-Toe.

## How It Works

- **Environment (`env_tic_tac_toe.hpp`)**: Models the 3×3 board and encodes each board state as a base-3 integer (`3^9 = 19,683` states) normalized to the current player's perspective (`+1` = current player, `0` = empty, `-1` = opponent).
- **Agent (`agent_tic_tac_toe.hpp`)**: Trains a single shared Q-table for both `X` and `O` using ε-greedy self-play (with ε decaying from `1.0` to `0.01`). Because states are player-normalized, bootstrapping uses negamax-style updates (`-gamma * max_a' Q(s', a')`): a good state for the next player is equally bad for the current player.
- As exploration decays, optimal self-play converges toward draws (~95%+ draws at ε = 0.01).

## Build & Run


```bash
make
./main
```

Clean build artifacts:

```bash
make clean
```

## Example Output

Training for 500,000 episodes (logging every 50,000 episodes, ~0.4s):

```text
ep:50000
X_win=56.164%, O_win=29.088%, draw=14.748%
EMA draw=13.9718%
-----------------------------------
...
ep:500000
X_win=3.242%, O_win=1.732%, draw=95.026%
EMA draw=96.6259%
-----------------------------------
```

## License

This project is licensed under the [MIT License](LICENSE).

