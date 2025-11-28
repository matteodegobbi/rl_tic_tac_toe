
#include <cmath>
#include <complex>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <iterator>
#include <ostream>
#include <random>
#include <tuple>
#include <vector>

// exp>0 is necessary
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

constexpr int n_states = ipow(3, 9);
constexpr int n_actions = 9;
constexpr int SEED = 123;
double q[n_states][n_actions];

void reset_board(int board[3][3]) {
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      board[i][j] = 0;
    }
  }
}

// encodes the board in an int using ternary representation
// normalized to current player's perspective
int encode_board(int board[3][3], int player) {
  int state = 0;
  int n_states_left = n_states / 3;

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      int x = player * board[i][j]; // multiply by player to normalize the state
                                    // to both perspectives
      state += (x + 1) * n_states_left;
      n_states_left /= 3;
    }
  }
  return state;
}

int argmax_q(const double q[][n_actions], int s) {
  int best_a = 0;
  double best_value = -std::numeric_limits<double>::infinity();

  for (int a = 0; a < n_actions; ++a) {
    if (q[s][a] > best_value) {
      best_value = q[s][a];
      best_a = a;
    }
  }
  return best_a;
}

double max_q(const double q[][n_actions], int s) {
  int best_a = 0;
  double best_value = -std::numeric_limits<double>::infinity();

  for (int a = 0; a < n_actions; ++a) {
    if (q[s][a] > best_value) {
      best_value = q[s][a];
      best_a = a;
    }
  }
  return best_value;
}

std::mt19937 rng(time(NULL)); // SEED

int eps_greedy_action(int board[3][3], int player, double eps) {
  int s = encode_board(board, player);
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  double pp = dist(rng);

  // build valid actions
  std::vector<int> valid_actions;
  for (int a = 0; a < n_actions; ++a) {
    if (board[a / 3][a % 3] == 0)
      valid_actions.push_back(a);
  }

  if (valid_actions.empty()) {
    // no valid actions: shouldn't normally happen unless terminal state
    return 0;
  }

  if (pp <= eps) {
    // random exploratory action
    std::uniform_int_distribution<int> uniform(
        0, static_cast<int>(valid_actions.size()) - 1);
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
  constexpr bool human_playing = not true;
  int count_win_x = 0;
  int count_win_o = 0;
  int count_draw = 0;

  for (int s = 0; s < n_states; ++s) {
    for (int a = 0; a < 9; ++a) {
      q[s][a] = 0;
    }
  }

  double eps = 1;
  double gamma = 0.99;
  double learning_rate = 0.1;

  bool done;
  for (int episode = 0; episode < N_EPISODES; ++episode) {
    vector<tuple<int, int, int, int, int>> episode_memory;
    int player = 1; // X player
    reset_board(board);
    eps *= 0.9999999; // decay exploration
    done = false;
    int action;
    if (episode % 100000 == 0 || human_playing) {
      cout << "At episode=" << episode << endl;
      cout << "eps" << eps << endl;
      cout << "X number of wins" << count_win_x << endl;
      cout << "O number of wins" << count_win_o << endl;
      cout << "Number of draws" << count_draw << endl;
      cout << "-------------------------------------------" << endl;
      // reset running count
      count_win_o = count_draw = count_win_x = 0;
    }
    while (!done) {
      int state = encode_board(board, player);
      if (human_playing && player == -1) {
        print_board(board);
        cin >> action;
      } else {
        action = eps_greedy_action(board, player, eps);
      }

      // take action A and observe S',R
      board[action / 3][action % 3] = player;
      int new_state = encode_board(board, player * -1);
      int reward = is_game_terminal(board);

      if (!human_playing) {
        /*cout << "---------------------------" << endl;*/
        /*print_board(board);*/
        /*cin.ignore();*/
      }

      episode_memory.push_back(
          make_tuple(state, action, reward, new_state, player));
      done = (reward != KEEP);

      if (done) {
        switch (reward) {
        case X_WIN:
          if (human_playing)
            cout << "X wins" << endl;
          count_win_x++;
          break;
        case O_WIN:
          if (human_playing)
            cout << "O wins" << endl;
          count_win_o++;
          break;
        case DRAW:
          if (human_playing)
            cout << "Draw" << endl;
          count_draw++;
          break;
        }
        if (human_playing) {
          cin.ignore();
        }
      }
      player *= -1;
    }

    // episode has ended, now i update the q-values
    for (auto sars : episode_memory) {
      auto [s, a, r, s_new, player] = sars;
      double next_q_value = 0.0;
      int real_reward = r;
      if (r == KEEP) {
        real_reward=0;
        // Zero-sum logic: The opponent maximizes their value (max_q),
        // which is a loss for the current agent (hence the - sign).
        next_q_value = -gamma * max_q(q, s_new); // <-- NEW LOGIC
      }
      q[s][a] +=
          learning_rate * (real_reward + gamma * next_q_value - q[s][a]);
    }
  }
  cout << "X number of wins" << count_win_x << endl;
  cout << "O number of wins" << count_win_o << endl;
  cout << "Number of draws" << count_draw << endl;

  return 0;
}
