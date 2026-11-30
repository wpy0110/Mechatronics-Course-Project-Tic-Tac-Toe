# -*- coding: utf-8 -*-
"""
ui_main.py —— PC 上位机主界面（PyQt5）

界面沿用参考仓库 sanqi.py 的组织方式：左侧实时视频，右侧九宫格 + 状态 + 调试按钮。
PC 端新增：串口连接、开始/重置对局、对手落子确认、阈值采集与标定保存。
"""

import os

import cv2
import numpy as np

from qt_env import prepare_qt
prepare_qt()   # 必须在导入 PyQt5 之前修复 Qt 插件搜索路径

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QPushButton, QVBoxLayout, QWidget,
)

from config import Config
from game_controller import GameController
from serial_link import SerialLink
from vision_core import (
    BoardDetector, PieceClassifier, StorageDetector, VoteFilter,
    calibrate_thresholds, draw_overlay,
)

VIDEO_W, VIDEO_H = 720, 540


class BoardWidget(QWidget):
    """右侧虚拟棋盘：显示逻辑棋盘（0 空 / 1 黑 / 2 白）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.labels = [0] * 9
        self.last_move = -1
        self.setFixedSize(300, 300)

    def set_state(self, labels, last_move=-1):
        self.labels = list(labels)
        self.last_move = last_move
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        width, height = self.width(), self.height()
        cell = width / 3.0

        painter.fillRect(0, 0, width, height, QColor(232, 210, 165))
        painter.setPen(QPen(QColor(70, 70, 70), 2))
        for i in range(1, 3):
            painter.drawLine(int(i * cell), 0, int(i * cell), height)
            painter.drawLine(0, int(i * cell), width, int(i * cell))

        for i, value in enumerate(self.labels):
            row, col = divmod(i, 3)
            cx = int((col + 0.5) * cell)
            cy = int((row + 0.5) * cell)
            radius = int(cell * 0.38)
            if value == 1:
                fill = QColor(25, 25, 25)
            elif value == 2:
                fill = QColor(250, 250, 250)
            else:
                fill = None
            if fill is not None:
                painter.setPen(QPen(QColor(40, 40, 40), 2))
                painter.setBrush(QBrush(fill))
                painter.drawEllipse(cx - radius, cy - radius, radius * 2, radius * 2)
            if i == self.last_move:
                painter.setPen(QPen(QColor(220, 40, 40), 3))
                painter.setBrush(Qt.NoBrush)
                painter.drawRect(int(col * cell) + 4, int(row * cell) + 4,
                                 int(cell) - 8, int(cell) - 8)
        painter.end()


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.cfg = Config.load()
        self.serial = SerialLink()
        self.detector = BoardDetector(self.cfg)
        self.classifier = PieceClassifier(self.cfg)
        self.storage = StorageDetector(self.cfg, self.classifier)
        self.vote = VoteFilter(self.cfg.vote_frames)
        self.controller = GameController(self.cfg, self.serial)

        self.capture = self._open_camera()
        self.last_frame = None
        self.last_detection = None
        self.last_storage = None
        self.last_cell_colors = []
        self.stable_labels = [0] * 9

        self.debug_states = [0] * 9
        self.debug_buttons = []

        self._build_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.on_timer)
        self.timer.start(max(10, int(1000 / max(1, self.cfg.fps))))

    # ------------------------------------------------------------------ #
    # 界面
    # ------------------------------------------------------------------ #
    def _build_ui(self):
        self.setWindowTitle("井字棋机器人 · PC 视觉上位机")
        self.resize(1300, 820)

        self.video_label = QLabel()
        self.video_label.setFixedSize(VIDEO_W, VIDEO_H)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background:#111; color:#ddd;")
        self.video_label.setText("等待摄像头画面…")

        left = QVBoxLayout()
        left.addWidget(self.video_label)

        self.board_widget = BoardWidget()
        board_box = QHBoxLayout()
        board_box.addStretch(1)
        board_box.addWidget(self.board_widget)
        board_box.addStretch(1)

        self.phase_label = QLabel("未开始")
        self.phase_label.setFont(QFont("Microsoft YaHei", 18, QFont.Bold))
        self.phase_label.setAlignment(Qt.AlignCenter)

        self.message_label = QLabel(self.controller.message)
        self.message_label.setWordWrap(True)
        self.message_label.setStyleSheet("background:#f4f4f4; padding:6px;")

        self.plan_label = QLabel("落子格号：-    取子坐标：-")
        self.plan_label.setWordWrap(True)

        # 串口
        serial_group = QGroupBox("串口（下位机）")
        self.port_combo = QComboBox()
        self.port_combo.setEditable(True)
        self._refresh_ports()
        self.refresh_btn = QPushButton("刷新")
        self.connect_btn = QPushButton("连接")
        self.refresh_btn.clicked.connect(self._refresh_ports)
        self.connect_btn.clicked.connect(self._toggle_serial)
        serial_row = QHBoxLayout()
        serial_row.addWidget(self.port_combo, 1)
        serial_row.addWidget(self.refresh_btn)
        serial_row.addWidget(self.connect_btn)
        self.serial_status = QLabel("未连接")
        serial_layout = QVBoxLayout()
        serial_layout.addLayout(serial_row)
        serial_layout.addWidget(self.serial_status)
        serial_group.setLayout(serial_layout)

        # 对局按钮
        self.start_btn = QPushButton("开始对局")
        self.reset_btn = QPushButton("重置")
        self.human_done_btn = QPushButton("对手已下完")
        self.robot_done_btn = QPushButton("模拟完成")
        self.start_btn.clicked.connect(self._start_game)
        self.reset_btn.clicked.connect(self._reset_game)
        self.human_done_btn.clicked.connect(self._human_done)
        self.robot_done_btn.clicked.connect(self._robot_done)
        game_row = QGridLayout()
        game_row.addWidget(self.start_btn, 0, 0)
        game_row.addWidget(self.reset_btn, 0, 1)
        game_row.addWidget(self.human_done_btn, 1, 0)
        game_row.addWidget(self.robot_done_btn, 1, 1)

        # 阈值标定
        calib_group = QGroupBox("阈值标定（按相机格号 1~9 点击切换 空/黑/白）")
        grid = QGridLayout()
        for i in range(9):
            button = QPushButton("空")
            button.setFixedSize(64, 34)
            button.clicked.connect(lambda _, idx=i: self._cycle_debug(idx))
            self.debug_buttons.append(button)
            grid.addWidget(button, i // 3, i % 3)
        self.sample_btn = QPushButton("采集阈值")
        self.save_btn = QPushButton("保存标定")
        self.sample_btn.clicked.connect(self._sample_thresholds)
        self.save_btn.clicked.connect(self._save_calibration)
        calib_layout = QVBoxLayout()
        calib_layout.addLayout(grid)
        calib_row = QHBoxLayout()
        calib_row.addWidget(self.sample_btn)
        calib_row.addWidget(self.save_btn)
        calib_layout.addLayout(calib_row)
        calib_group.setLayout(calib_layout)

        right = QVBoxLayout()
        right.addLayout(board_box)
        right.addWidget(self.phase_label)
        right.addWidget(self.message_label)
        right.addWidget(self.plan_label)
        right.addWidget(serial_group)
        right.addLayout(game_row)
        right.addWidget(calib_group)
        right.addStretch(1)

        layout = QHBoxLayout()
        layout.addLayout(left)
        layout.addLayout(right, 1)
        self.setLayout(layout)

    # ------------------------------------------------------------------ #
    # 摄像头
    # ------------------------------------------------------------------ #
    def _open_camera(self):
        index = self.cfg.camera_index
        cap = None
        if self.cfg.use_dshow and os.name == "nt":
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)
        return cap

    # ------------------------------------------------------------------ #
    # 主循环
    # ------------------------------------------------------------------ #
    def on_timer(self):
        self._poll_serial()

        if self.capture is None or not self.capture.isOpened():
            self.video_label.setText("无法打开摄像头，请检查 config.py 的 camera_index")
            self._refresh_status()
            return

        ok, frame = self.capture.read()
        if not ok or frame is None:
            self._refresh_status()
            return

        self.last_frame = frame
        detection = self.detector.detect(frame)
        storage = None

        if detection is not None:
            self.last_detection = detection
            self.controller.set_geometry(detection.geometry)

            colors, raw = self.classifier.classify_cells(
                frame, detection.cell_centers_px, detection.sample_radius_px)
            self.last_cell_colors = colors
            self.stable_labels = self.vote.update(raw)

            storage = self.storage.detect(frame, detection.corners, detection.board_corners)
            self.last_storage = storage

            pick_mm = None
            if storage.pick_px is not None:
                pick_mm = detection.geometry.pixel_to_robot(storage.pick_px)

            self.controller.on_vision(self.stable_labels, detection.geometry, pick_mm)
        else:
            self.last_detection = None
            self.last_cell_colors = []

        draw_overlay(frame, detection, self.stable_labels if detection is not None else None,
                     storage)
        self._show_frame(frame)

        self.board_widget.set_state(self.controller.board, self.controller.last_robot_move)
        self._refresh_status()

    def _show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            VIDEO_W, VIDEO_H, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)

    def _poll_serial(self):
        for line in self.serial.poll():
            self.controller.on_serial_line(line)

    def _refresh_status(self):
        self.phase_label.setText(self.controller.phase_text)
        self.message_label.setText(self.controller.message)

        if self.controller.phase == "wait_robot" and self.controller.last_robot_move >= 0:
            cell = self.controller.last_robot_move + 1
            plan = "机器人落子：第 %d 格" % cell
            if self.controller.pick_mm is not None:
                plan += "    取子坐标：(%.1f, %.1f) mm" % self.controller.pick_mm
            self.plan_label.setText(plan)
        else:
            self.plan_label.setText("落子格号：-    取子坐标：-")

    # ------------------------------------------------------------------ #
    # 串口/对局/标定
    # ------------------------------------------------------------------ #
    def _refresh_ports(self):
        current = self.port_combo.currentText() if hasattr(self, "port_combo") else ""
        self.port_combo.blockSignals(True)
        self.port_combo.clear()
        ports = SerialLink.available_ports()
        if ports:
            self.port_combo.addItems(ports)
        target = current or self.cfg.serial_port
        self.port_combo.setCurrentText(target)
        self.port_combo.blockSignals(False)

    def _toggle_serial(self):
        if self.serial.is_connected:
            self.serial.disconnect()
            self.connect_btn.setText("连接")
            self.serial_status.setText("未连接")
            return
        port = self.port_combo.currentText().strip()
        ok, message = self.serial.connect(port, self.cfg.serial_baud)
        self.serial_status.setText(message)
        if ok:
            self.connect_btn.setText("断开")
            self.cfg.serial_port = port
            self.cfg.save()

    def _start_game(self):
        self.vote.reset()
        self.controller.start()

    def _reset_game(self):
        self.vote.reset()
        self.controller.reset()

    def _human_done(self):
        self.controller.manual_human_done()

    def _robot_done(self):
        self.controller.manual_robot_done()

    def _cycle_debug(self, index):
        self.debug_states[index] = (self.debug_states[index] + 1) % 3
        text = {0: "空", 1: "黑", 2: "白"}[self.debug_states[index]]
        self.debug_buttons[index].setText(text)

    def _sample_thresholds(self):
        if not self.last_cell_colors:
            self.message_label.setText("当前没有识别到棋盘，无法采集")
            return
        samples = {0: [], 1: [], 2: []}
        for i, state in enumerate(self.debug_states):
            if i < len(self.last_cell_colors):
                samples[state].append(self.last_cell_colors[i])
        if not samples[1] and not samples[2]:
            self.message_label.setText("请先把至少一个格子标成黑或白，再采集阈值")
            return
        calibrate_thresholds(self.cfg, samples)
        self.cfg.save()
        self.message_label.setText(
            "阈值已更新并保存：黑 V<%d；白 V>%d 且 S<%d" % (
                self.cfg.black_v_thr, self.cfg.white_v_thr, self.cfg.white_s_thr))

    def _save_calibration(self):
        self.cfg.save()
        self.message_label.setText("标定已保存到 calibration.json")

    def closeEvent(self, event):
        self.timer.stop()
        if self.capture is not None:
            self.capture.release()
        self.serial.disconnect()
        event.accept()
