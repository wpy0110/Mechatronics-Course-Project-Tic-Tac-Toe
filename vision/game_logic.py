# -*- coding: utf-8 -*-
"""
game_logic.py —— 井字棋对弈逻辑（与参考仓库 minimax 一致，改为纯逻辑、无界面）

棋盘用长度 9 的 list 表示，逻辑编号行优先：
    0 1 2
    3 4 5
    6 7 8
取值 0=空，1=黑（机器人），2=白（对手）。
"""

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # 行
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # 列
    (0, 4, 8), (2, 4, 6),              # 对角线
]


def winner(board):
    """返回 1/2=某一方获胜，0=平局，-1=未结束。"""
    for a, b, c in WIN_LINES:
        if board[a] == board[b] == board[c] and board[a] != 0:
            return board[a]
    if 0 not in board:
        return 0
    return -1


class TicTacToeAI:
    """带 alpha-beta 剪枝的极小化极大搜索，3x3 可直接搜到底，保证最优。"""

    def __init__(self, me: int = 1):
        self.me = me
        self.opp = 3 - me

    def _minimax(self, board, depth, alpha, beta, is_max):
        # 只以终局为返回值，避免把启发式分数误当成胜负
        w = winner(board)
        if w == self.me:
            return 10 - depth          # 越快获胜分数越高
        if w == self.opp:
            return depth - 10          # 越晚失败越好
        if w == 0:
            return 0                   # 平局

        if is_max:
            best = -float("inf")
            for i in range(9):
                if board[i] == 0:
                    board[i] = self.me
                    best = max(best, self._minimax(board, depth + 1, alpha, beta, False))
                    board[i] = 0
                    alpha = max(alpha, best)
                    if beta <= alpha:
                        break
            return best

        best = float("inf")
        for i in range(9):
            if board[i] == 0:
                board[i] = self.opp
                best = min(best, self._minimax(board, depth + 1, alpha, beta, True))
                board[i] = 0
                beta = min(beta, best)
                if beta <= alpha:
                    break
        return best

    def best_move(self, board):
        """返回本方可下的最优格号；无空位返回 -1。同分时优先中心。"""
        best_val = -float("inf")
        best_move = -1
        for i in range(9):
            if board[i] == 0:
                board[i] = self.me
                val = self._minimax(board, 0, -float("inf"), float("inf"), False)
                board[i] = 0
                if val > best_val or (val == best_val and i == 4):
                    best_val = val
                    best_move = i
        return best_move
