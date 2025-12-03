#include "agent_tic_tac_toe.hpp"


int main() {
  using namespace std;
  AgentTicTacToe agent{};
  agent.learn(50000000, 500000);



  return 0;
}

