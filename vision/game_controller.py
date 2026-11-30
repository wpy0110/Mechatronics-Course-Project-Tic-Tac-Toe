# -*- coding: utf-8 -*-
"""
game_controller.py —— PC 上位机对弈流程（状态机）

职责：
    1. 把视觉识别结果（相机格号）转换成逻辑棋盘；
    2. 维护对局状态：机器人先行 → 等对手 → 判定 → 循环；
    3. 调 minimax 决策，把落子格号 + 落子/取子坐标通过串口发给下位机；
    4. 检测对手是否落子、是否动过机器人棋子（防作弊）。

坐标约定见 coordinate.py，串口协议见 serial_link.py。
"""

from game_logic import TicTacToeAI, winner as judge_winner


class Phase:
    IDLE = "idle"
    ROBOT_TURN = "robot_turn"
    WAIT_ROBOT = "wait_robot"
    HUMAN_TURN = "human_turn"
    GAME_OVER = "game_over"


PHASE_TEXT = {
    Phase.IDLE: "未开始",
    Phase.ROBOT_TURN: "机器人思考中",
    Phase.WAIT_ROBOT: "等待机器人执行",
    Phase.HUMAN_TURN: "等待对手落子",
    Phase.GAME_OVER: "对局结束",
}


class GameController:
    def __init__(self, cfg, serial_link):
        self.cfg = cfg
        self.serial = serial_link
        self.ai = TicTacToeAI(cfg.robot_color)
        self.robot_color = cfg.robot_color
        self.human_color = cfg.human_color

        self.board = [0] * 9          # 逻辑对局状态（我方权威）
        self.detected = [0] * 9       # 视觉识别到的逻辑棋盘
        self.geometry = None
        self.mapping = list(range(9))
        self.pick_mm = None           # 当前取子点（机器人坐标 mm）

        self.phase = Phase.IDLE
        self.message = "未开始：请先识别到棋盘，再点“开始对局”"
        self.last_robot_move = -1
        self.cheat = False

        self._human_candidate = None
        self._human_stable = 0

    # ------------------------------------------------------------------ #
    # 外部输入
    # ------------------------------------------------------------------ #
    def set_geometry(self, geometry):
        if geometry is not None:
            self.geometry = geometry
            self.mapping = geometry.mapping

    def camera_to_logical(self, camera_labels):
        logical = [0] * 9
        for camera_index, logical_index in enumerate(self.mapping):
            logical[logical_index] = camera_labels[camera_index]
        return logical

    def on_vision(self, camera_labels, geometry, pick_mm):
        """每帧调用：更新识别结果，并在需要时推进状态机。"""
        self.set_geometry(geometry)
        self.detected = self.camera_to_logical(camera_labels)
        if pick_mm is not None:
            self.pick_mm = pick_mm

        if self.phase != Phase.HUMAN_TURN:
            return

        # 机器人棋子被替换成对方棋子 → 作弊
        for i in range(9):
            if self.board[i] == self.robot_color and self.detected[i] == self.human_color:
                self.cheat = True
                self.message = "检测到机器人棋子被移动/替换（作弊）"
                return

        if not self.cfg.auto_human_done:
            return

        new_cells = [i for i in range(9)
                     if self.detected[i] == self.human_color and self.board[i] == 0]
        if len(new_cells) == 1:
            cell = new_cells[0]
            if cell == self._human_candidate:
                self._human_stable += 1
            else:
                self._human_candidate = cell
                self._human_stable = 1
            if self._human_stable >= 2:      # 连续两帧稳定即认可
                self._apply_human_move(cell)
        else:
            self._human_candidate = None
            self._human_stable = 0
            if len(new_cells) > 1:
                self.message = "检测到多个新白子，请检查棋盘或手动确认"

    def on_serial_line(self, line):
        text = line.strip().upper()
        if not text:
            return
        if text == "DONE" and self.phase == Phase.WAIT_ROBOT:
            self._after_robot_done()
        elif text in ("OK", "ACK"):
            self.message = "下位机已接收指令"
        elif text.startswith("ERR"):
            self.message = "下位机报错: " + line

    # ------------------------------------------------------------------ #
    # 对局控制
    # ------------------------------------------------------------------ #
    def start(self):
        if self.geometry is None:
            self.message = "未识别到棋盘，无法开始"
            return False
        self.board = [0] * 9
        self.cheat = False
        self.last_robot_move = -1
        self._human_candidate = None
        self._human_stable = 0
        self.phase = Phase.ROBOT_TURN
        self.message = "开始对局：机器人执黑先行"
        if self.serial is not None and self.serial.is_connected:
            self.serial.send("RESET")
        self._robot_step()
        return True

    def reset(self):
        self.board = [0] * 9
        self.detected = [0] * 9
        self.phase = Phase.IDLE
        self.last_robot_move = -1
        self.cheat = False
        self._human_candidate = None
        self._human_stable = 0
        self.message = "已重置，点“开始对局”重新开始"

    def manual_human_done(self):
        """无自动检测时，由操作者点“对手已下完”。"""
        if self.phase != Phase.HUMAN_TURN:
            return
        new_cells = [i for i in range(9)
                     if self.detected[i] == self.human_color and self.board[i] == 0]
        if len(new_cells) == 1:
            self._apply_human_move(new_cells[0])
        elif self._human_candidate is not None:
            self._apply_human_move(self._human_candidate)
        else:
            self.message = "未识别到对手新落的棋子，请把白子放稳后重试"

    def manual_robot_done(self):
        """调试用：不等下位机 DONE，直接模拟动作完成。"""
        if self.phase == Phase.WAIT_ROBOT:
            self._after_robot_done()

    # ------------------------------------------------------------------ #
    # 内部流程
    # ------------------------------------------------------------------ #
    def _robot_step(self):
        if self.geometry is None:
            self.phase = Phase.IDLE
            self.message = "未识别到棋盘，无法决策"
            return

        result = judge_winner(self.board)
        if result != -1:
            self._finish(result)
            return

        cell = self.ai.best_move(self.board)
        if cell < 0:
            self._finish(0)
            return

        self.board[cell] = self.robot_color
        self.last_robot_move = cell

        place_x, place_y = self.geometry.logical_cell_robot(cell)
        pick_x, pick_y = self.pick_mm if self.pick_mm is not None else (0.0, 0.0)

        command = "MOVE,%d,%.1f,%.1f,%.1f,%.1f" % (
            cell + 1, place_x, place_y, pick_x, pick_y)

        self.phase = Phase.WAIT_ROBOT
        if self.serial is not None and self.serial.is_connected:
            ok = self.serial.send(command)
            self.message = ("已发送: " + command) if ok else "串口发送失败: " + command
        else:
            self.message = "未连接串口，待发送: " + command

    def _after_robot_done(self):
        result = judge_winner(self.board)
        if result != -1:
            self._finish(result)
            return
        self.phase = Phase.HUMAN_TURN
        self._human_candidate = None
        self._human_stable = 0
        self.message = "机器人已落子，等待对手落子"

    def _apply_human_move(self, cell):
        if self.board[cell] != 0:
            return
        self.board[cell] = self.human_color
        self._human_candidate = None
        self._human_stable = 0
        result = judge_winner(self.board)
        if result != -1:
            self._finish(result)
            return
        self.phase = Phase.ROBOT_TURN
        self._robot_step()

    def _finish(self, result):
        self.phase = Phase.GAME_OVER
        if result == self.robot_color:
            self.message = "对局结束：机器人（黑）获胜"
        elif result == self.human_color:
            self.message = "对局结束：对手（白）获胜"
        elif result == 0:
            self.message = "对局结束：平局"
        else:
            self.message = "对局结束"

    # ------------------------------------------------------------------ #
    # 供界面显示
    # ------------------------------------------------------------------ #
    @property
    def phase_text(self):
        text = PHASE_TEXT.get(self.phase, "未知")
        if self.cheat:
            text += "（疑似作弊）"
        return text
