#pragma once
#include "env_tic_tac_toe.hpp"                                                                                                                                     
#include <vector> 
#include <array>
#include <tuple>
#include <algorithm>
#include <cmath> 
#include <ctime>
#include <iostream>
#include <limits>
#include <random>

class AgentTicTacToe {
public:
  AgentTicTacToe()
      : env(), rng(static_cast<unsigned int>(time(NULL))),
        q(n_states, std::array<double, n_actions>{}) {}
  void learn(int n_episodes, int log_freq) {
    using namespace std;
    double eps = 1.0;
    const double eps_end = 0.01;
    const double eps_decay = std::pow(eps_end / eps, 1.0 / n_episodes);
    const double gamma = 0.99;
    const double learning_rate = 0.1;

    bool done;
    for (int episode = 0; episode < n_episodes; ++episode) {
      vector<tuple<int, int, double, int, bool, int>> episode_memory;
      env.reset();
      done = false;
      int action = 0;
      double last_r = 0.0;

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
      }

      if (last_r > 0.0) {
        x_win_count++;
      } else if (last_r < 0.0) {
        o_win_count++;
      } else {
        draw_count++;
      }

      double is_draw = (last_r == 0.0) ? 1.0 : 0.0;
      constexpr double alpha = 0.01;
      ema_draw = (episode == 0) ? is_draw
                                : (1.0 - alpha) * ema_draw + alpha * is_draw;

      // forward order q learning, slower convergence but it's equivalent to the version in RL book
      // for (auto it = episode_memory.begin(); it != episode_memory.end();
      //      ++it) {

      // reverse order q learning for faster convergence
      for (auto it = episode_memory.rbegin(); it != episode_memory.rend();
           ++it) {
        auto [s, a, r, s_new, step_done, pl] = *it;
        double next_q_value = 0.0;
        double normalized_reward = r * pl;

        if (step_done) {
          next_q_value = 0.0; // in terminal state next q value is 0
        } else {
          // non terminal state, we need to use bootstrapping but the next state
          // is encoded as the next player so we need to take minus the max as
          // a good value for player X is bad for O and vice versa
          next_q_value = -gamma * max_q(s_new);
        }

        q[s][a] += learning_rate * (normalized_reward + next_q_value - q[s][a]);
      }

      eps *= eps_decay;

      if ((episode + 1) % log_freq == 0) {
        cout << "ep:" << (episode + 1) << endl;
        cout << "X_win=" << static_cast<double>(x_win_count) / log_freq * 100
             << "%, ";
        cout << "O_win=" << static_cast<double>(o_win_count) / log_freq * 100
             << "%, ";
        cout << "draw=" << static_cast<double>(draw_count) / log_freq * 100
             << "%\n";
        cout << "EMA draw=" << ema_draw * 100 << "%\n";
        cout << "-----------------------------------" << endl;

        x_win_count = o_win_count = draw_count = 0;
      }
    }
  }

private:
  static constexpr int n_states = 19683; // 3^9 = 19683
  static constexpr int n_actions = 9;
  EnvTicTacToe env;
  std::mt19937 rng;

  int x_win_count = 0;
  int o_win_count = 0;
  int draw_count = 0;

  double ema_draw = 0.0;

  std::vector<std::array<double, n_actions>> q;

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
