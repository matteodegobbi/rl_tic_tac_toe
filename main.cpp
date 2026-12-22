#include "agent_tic_tac_toe.hpp"


int main() {
  using namespace std;
  AgentTicTacToe agent{};
  agent.learn(500000, 50000);
  return 0;
}

