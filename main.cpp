#include <algorithm>
#include <cassert>
#include <cmath>
#include <ctime>
#include <iostream>
#include <limits>
#include <random>
#include <tuple>
#include <vector>


// constexpr to run at compile time
constexpr int ipow(int base, int exp) {
  int result = 1;
  while (exp > 0) {
    if (exp & 1)
      result *= base;
    base *= base;
    exp >>= 1;
  }
  return result;
}

constexpr int n_states = ipow(3, 9); // 3^9 = 19683
constexpr int n_actions = 9;
constexpr int SEED = 123;

static double q[n_states][n_actions];

// reset board to all zeros
void reset_board(int board[3][3]) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      board[i][j] = 0;
}

// encode the board as a base 3 int, normalized to player perspective.
int encode_board(int board[3][3], int player) {
  int state = 0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      int x = player * board[i][j]; // -1,0,1 where -1 is other, 0 is empty, 1 is current player
      int digit = x + 1;            // trasla di 1
      state = state * 3 + digit; // base 3 int
    }
  }
  return state;
}

// from base 3 encoding to array 3x3
void decode_board(int state, int board[3][3], int player) {
  int tmp[9];
  for (int k = 8; k >= 0; --k) {
    tmp[k] = state % 3;
    state /= 3;
  }
  int idx = 0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      int digit = tmp[idx++];   // 0,1,2
      int x = digit - 1;        // -1,0,1 wrt current player
      board[i][j] = player * x; // -1,0,1 meaning 0,empty,X
    }
  }
}

// TODO cancella non serve
int argmax_q(const double qarr[][n_actions], int s) {
  int best_a = 0;
  double best_value = -std::numeric_limits<double>::infinity();
  for (int a = 0; a < n_actions; ++a) {
    if (qarr[s][a] > best_value) {
      best_value = qarr[s][a];
      best_a = a;
    }
  }
  return best_a;
}

// return the maximum Q-value at state s, considering only legal (empty) actions
// player_of_state is the player perspective used when encoding 's'
double max_q(const double qarr[][n_actions], int s, int player_of_state) {
  int board[3][3];
  decode_board(s, board, player_of_state);

  double best_value = -std::numeric_limits<double>::infinity();
  bool any_valid = false;
  for (int a = 0; a < n_actions; ++a) {
    int i = a / 3, j = a % 3;
    if (board[i][j] == 0) {
      any_valid = true;
      best_value = std::max(best_value, qarr[s][a]);
    }
  }
  if (!any_valid) {
    // terminal means next value is 0 
    return 0.0;
  }
  return best_value;
}

static std::mt19937 rng(time(NULL));

// chooses an action with epsilon-greedy among valid actions only
int eps_greedy_action(int board[3][3], int player, double eps) {
  int s = encode_board(board, player);
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  double pp = dist(rng);

  // build valid actions
  std::vector<int> valid_actions;
  valid_actions.reserve(9);
  for (int a = 0; a < n_actions; ++a) {
    if (board[a / 3][a % 3] == 0)
      valid_actions.push_back(a);
  }

  if (valid_actions.empty()) {
    // no valid actions its a mistake in the code
    assert(false);
    return 0;
  }

  if (pp <= eps) {
    // random exploratory action
    std::uniform_int_distribution<int> uniform(0, static_cast<int>(valid_actions.size()) - 1);
    int a = valid_actions[uniform(rng)];
    return a;
  } else {
    // greedy action among valid actions only
    int best_a = valid_actions[0];
    double best_value = q[s][best_a];
    for (size_t i = 1; i < valid_actions.size(); ++i) {
      int a = valid_actions[i];
      if (q[s][a] > best_value) {
        best_value = q[s][a];
        best_a = a;
      }
    }
    return best_a;
  }
}

void print_board(int board[3][3]) {
  std::cout << "\n";
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      char c;
      if (board[i][j] == 1)
        c = 'X';
      else if (board[i][j] == -1)
        c = 'O';
      else
        c = ' ';
      std::cout << " " << c << " ";
      if (j < 2)
        std::cout << "|";
    }
    std::cout << "\n";
    if (i < 2)
      std::cout << "---+---+---\n";
  }
  std::cout << "\n";
}

enum terminal { X_WIN = 1, O_WIN = -1, DRAW = 0, KEEP = -2 };

// checks terminal status, returns X_WIN/O_WIN/DRAW/KEEP
terminal is_game_terminal(int board[3][3]) {
  for (int i = 0; i < 3; ++i) {
    int row_sum = board[i][0] + board[i][1] + board[i][2];
    int col_sum = board[0][i] + board[1][i] + board[2][i];

    if (std::abs(row_sum) == 3)
      return (row_sum > 0) ? X_WIN : O_WIN;
    if (std::abs(col_sum) == 3)
      return (col_sum > 0) ? X_WIN : O_WIN;
  }
  int diag1 = board[0][0] + board[1][1] + board[2][2];
  int diag2 = board[0][2] + board[1][1] + board[2][0];
  if (std::abs(diag1) == 3)
    return (diag1 > 0) ? X_WIN : O_WIN;
  if (std::abs(diag2) == 3)
    return (diag2 > 0) ? X_WIN : O_WIN;

  // checking for draw
  bool full = true;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      if (board[i][j] == 0) {
        full = false;
        break;
      }
    }
    if (!full)
      break;
  }

  if (full)
    return DRAW;

  return KEEP;
}

int main() {
  using namespace std;

  int board[3][3];
  constexpr int N_EPISODES = 20000000;
  constexpr bool human_playing = false; // change to true to play as O
  int count_win_x = 0;
  int count_win_o = 0;
  int count_draw = 0;

  // initialize Q table to zero
  // i could also try hgiher values for
  // optimisitic value init strategies as in bandits
  for (int s = 0; s < n_states; ++s)
    for (int a = 0; a < n_actions; ++a)
      q[s][a] = 0.0;

  double eps = 1.0;
  const double gamma = 0.99;
  const double learning_rate = 0.1;

  bool done;
  for (int episode = 0; episode < N_EPISODES; ++episode) {
    vector<tuple<int, int, int, int, int>> episode_memory;
    int player = 1; // X player starts
    reset_board(board);
    eps *= 0.9999999; // decay exploration (tune as needed)
    done = false;
    int action = 0;

    if (episode % (N_EPISODES/10) == 0 || human_playing) {
      cout << "At episode=" << episode << "\n";
      cout << "eps=" << eps << "\n";
      cout << "X wins (recent)=" << count_win_x << "  O wins (recent)=" << count_win_o << "  draws=" << count_draw << "\n";
      cout << "-------------------------------------------\n";
      count_win_o = count_draw = count_win_x = 0; // reset counts for next reporting window
    }

    while (!done) {
      int state = encode_board(board, player);
      if (human_playing && player == -1) {
        print_board(board);
        cin >> action;
      } else {
        action = eps_greedy_action(board, player, eps);
      }

      // take action A and observe S', R
      // we dont commit to the next action as im doing qlearning and not SARSA
      board[action / 3][action % 3] = player;
      int new_state = encode_board(board, player * -1); // encoded from opponent perspective
      int reward = static_cast<int>(is_game_terminal(board));

      episode_memory.emplace_back(state, action, reward, new_state, player);
      done = (reward != KEEP);

      if (done) {
        // tally wins
        switch (reward) {
          case X_WIN:
            if (human_playing) cout << "X wins\n";
            count_win_x++;
            break;
          case O_WIN:
            if (human_playing) cout << "O wins\n";
            count_win_o++;
            break;
          case DRAW:
            if (human_playing) cout << "Draw\n";
            count_draw++;
            break;
        }
        if (human_playing) cin.ignore();
      }

      player *= -1; // switch player for next step
    }

    // updates values offline, for tic tac toe
    // states cannot be repeated in a trajectory 
    // so offline updates are equivalent to online
    for (auto &sars : episode_memory) {
      auto [s, a, r, s_new, pl] = sars;
      double next_q_value = 0.0;
      int real_reward = 0;

      if (r != KEEP) {
        // terminal state, the reward is normalzied wrt the perspective of the player who acted
        real_reward = r * pl;
        next_q_value = 0.0; // in terinal state next q value is 0
      } else {
        // non terminal state, we need to use bootstrapping but the next state
        // is encoded as the next player so we need to take minus the max as 
        // a good value for player X is bad for O and viceversa
        next_q_value = -gamma * max_q(q, s_new, -pl);
        real_reward = 0;
      }

      q[s][a] += learning_rate * (real_reward + next_q_value - q[s][a]);
    }
  }

  cout << "X number of wins: " << count_win_x << endl;
  cout << "O number of wins: " << count_win_o << endl;
  cout << "Number of draws: " << count_draw << endl;

  return 0;
}

