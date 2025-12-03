#include "env_tic_tac_toe.hpp"
#include <ctime>
#include <iostream>
#include <random>
#include <tuple>
class AgentTicTacToe {
public:
  AgentTicTacToe() : rng(time(NULL)) {
    env = EnvTicTacToe();
    for (int s = 0; s < n_states; ++s)
      for (int a = 0; a < n_actions; ++a)
        q[s][a] = 0.0;
  }
  void learn(int n_episodes, int log_freq) {
    using namespace std;
    double eps = 1.0;
    const double gamma = 0.99;
    const double learning_rate = 0.1;

    bool done;
    for (int episode = 0; episode < n_episodes; ++episode) {
      if (episode % log_freq == 0) {
        cout << "ep:" << episode << endl;
        cout << "X_win=" << (double)x_win_count / log_freq * 100 << "%, ";
        cout << "O_win=" << (double)o_win_count / log_freq * 100 << "%, ";
        cout << "draw" << (double)draw_count / log_freq * 100 << "%\n";

        cout << "EMA draw=" << ema_draw / log_freq * 100 << '\n';
        cout << "-----------------------------------" << endl;
        ema_draw = 0;

        x_win_count = o_win_count = draw_count = 0;
      }
      vector<tuple<int, int, double, int, bool, int>> episode_memory;
      env.reset();
      eps *= 0.9999999; // decay exploration (tune as needed)
      done = false;
      int action = 0;
      int last_r = 0;

      while (!done) {
        int player = env.get_player();
        int state = env.encode_board();
        action = eps_greedy_action(state, eps);

        // take action A and observe S', R
        // we dont commit to the next action as im doing qlearning and not SARSA
        auto [new_state, reward, d] = env.step(action);
        done = d;

        episode_memory.emplace_back(state, action, reward, new_state, done,
                                    player);
        last_r = reward;

        player *= -1; // switch player for next step
      }

      switch (last_r) {
      case 1:
        x_win_count++;
        break;
      case -1:
        o_win_count++;
        break;
      default:
        draw_count++;
      }
      if (episode != 0) {
        double alpha = 0.01;
        ema_draw = (1 - alpha) * ema_draw + (alpha) * (double)draw_count;
      }

      // updates values offline, for tic tac toe
      // states cannot be repeated in a trajectory
      // so offline updates are equivalent to online
      for (auto &sars : episode_memory) {
        auto [s, a, r, s_new, done, pl] = sars;
        double next_q_value = 0.0;
        int normalized_reward = r * pl;

        if (done) {
          next_q_value = 0.0; // in terminal state next q value is 0
        } else {
          // non terminal state, we need to use bootstrapping but the next state
          // is encoded as the next player so we need to take minus the max as
          // a good value for player X is bad for O and viceversa
          next_q_value = -gamma * max_q(s_new);
        }

        q[s][a] += learning_rate * (normalized_reward + next_q_value - q[s][a]);
      }
    }
  }

private:
  static constexpr int n_states = 19683; // 3^9 = 19683
  static constexpr int n_actions = 9;
  EnvTicTacToe env;
  std::mt19937 rng;

  int x_win_count;
  int o_win_count;
  int draw_count;

  double ema_draw;

  double q[n_states][n_actions];

  int eps_greedy_action(int s, double eps) {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double pp = dist(rng);

    // build valid actions
    std::vector<int> valid_actions;
    valid_actions.reserve(9);
    env.get_valid_actions(valid_actions);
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
  // return the maximum Q-value at state s, considering only legal (empty)
  // actions
  // player_of_state is the player perspective used when encoding 's'
  double max_q(int s) {

    std::vector<int> valid_actions;
    valid_actions.reserve(9);
    env.get_valid_actions(valid_actions, s);

    double best_value = -std::numeric_limits<double>::infinity();
    for (int a : valid_actions) {
      best_value = std::max(best_value, q[s][a]);
    }
    return best_value;
  }
};
