#pragma once 

#include <cassert>
#include <iostream>
#include <tuple>
#include <vector>
#include <cstdlib>

class EnvTicTacToe {

public:
  EnvTicTacToe() { reset(); }
  int get_player() const { return player; }
  void reset() {
    reset_board();
    player = 1;
  };

  std::tuple<int, double, bool> step(int action) {
    int x = action / 3;
    int y = action % 3;
    assert(board[x][y] == 0);
    board[x][y] = player;

    terminal term = is_game_terminal();
    double reward = 0;
    bool done = (term != KEEP);
    if (done) {
      reward = term;
    }
    player *= -1;
    return std::make_tuple(encode_board(), reward, done);
  };
  void render() const {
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

  // encode the board as a base 3 int, normalized to player perspective.
  int encode_board() const {
    int state = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        int x = player * board[i][j]; // -1,0,1 where -1 is other, 0 is empty, 1
                                      // is current player
        int digit = x + 1;            // shift by +1 to {0, 1, 2}
        state = state * 3 + digit;    // base 3 int
      }
    }
    return state;
  }

  // get valid actions of current board
  void get_valid_actions(std::vector<int> &va) const {
    for (int a = 0; a < 9; ++a) {
      if (board[a / 3][a % 3] == 0)
        va.push_back(a);
    }
    // no valid actions its a mistake in the code
    assert(!va.empty());
  }

  // get valid action of encoded board passed as param 
  void get_valid_actions(std::vector<int> &va, int state) const {
    int decoded_board[3][3];
    decode_board(decoded_board, state);
    for (int a = 0; a < 9; ++a) {
      if (decoded_board[a / 3][a % 3] == 0)
        va.push_back(a);
    }
    // no valid actions its a mistake in the code
    assert(!va.empty());
  }

  // from base 3 encoding to array 3x3
  static void decode_board(int decoded_board[][3], int state,
                           int perspective = 1) {
    int tmp[9];
    for (int k = 8; k >= 0; --k) {
      tmp[k] = state % 3;
      state /= 3;
    }
    int idx = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        int digit = tmp[idx++];                // 0, 1, 2
        int x = digit - 1;                     // -1, 0, 1 wrt encoded player
        decoded_board[i][j] = perspective * x; // -1, 0, 1 meaning O, empty, X
      }
    }
  }

private:
  int board[3][3];
  int player;
  enum terminal { X_WIN = 1, O_WIN = -1, DRAW = 0, KEEP = -2 };

  // reset board to all zeros
  void reset_board() {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        board[i][j] = 0;
  }

  // checks terminal status, returns X_WIN/O_WIN/DRAW/KEEP
  terminal is_game_terminal() const {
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
};
