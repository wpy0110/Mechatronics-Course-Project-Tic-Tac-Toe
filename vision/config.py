# -*- coding: utf-8 -*-
"""
config.py —— PC 上位机视觉系统全局配置

本文件只放"可调参数"，与识别算法、界面解耦。
标定得到的阈值会保存到同目录的 calibration.json，下次启动自动加载。

棋盘/棋子约定（与 game_logic.py、game_controller.py 一致）：
    棋盘格号 0~8，逻辑编号为行优先：
        0 1 2
        3 4 5
        6 7 8
    棋子值：0=空  1=黑棋（机器人）  2=白棋（对手）
    课设要求机器人执黑先行，因此 robot_color=1。
"""

import json
import os
from dataclasses import dataclass, asdict, fields

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(BASE_DIR, "calibration.json")


@dataclass
class Config:
    # ---------------- 摄像头（PC 端 USB 摄像头） ----------------
    camera_index: int = 0          # PC 上一般 0，笔记本外接摄像头可能是 1
    frame_width: int = 640
    frame_height: int = 480
    fps: int = 30                  # 界面刷新/处理帧率
    use_dshow: bool = True         # Windows 下用 DirectShow 打开更快

    # ---------------- 棋盘检测 ----------------
    board_size_mm: float = 240.0   # 3x3 对弈网格的实际边长，单位 mm，用于像素→毫米换算
    board_area_ratio: float = 0.06 # 最大轮廓面积 / 图像面积 超过该比例才认为找到棋盘
    crop_x_margin: float = 0.125   # 左右各裁掉 1/8，与参考仓库一致，减少干扰
    cell_radius_ratio: float = 0.42  # 画内接圆的半径 / 小格边长
    sample_radius_ratio: float = 0.28  # 取色圆半径 / 小格边长（小于棋子半径，避免混入底色）

    # 实际木色棋盘外框内还包含上下两排取子圆位，3x3 网格是内嵌正方形。
    # 先自动找内嵌正方形；找不到时按下面的比例从外框内缩。
    grid_is_inset: bool = True
    grid_area_min_ratio: float = 0.12   # 内嵌网格面积 / 外框面积 的下限
    grid_area_max_ratio: float = 0.85   # 上限（太接近外框说明看到的就是网格本身）
    grid_aspect_max: float = 1.20       # 内嵌网格长宽比上限
    grid_left_ratio: float = 0.13       # 找不到内嵌正方形时，网格相对外框的位置
    grid_right_ratio: float = 0.885
    grid_top_ratio: float = 0.20
    grid_bottom_ratio: float = 0.80

    # 相机装法不同会导致九宫格方向不一致，用下面 4 个参数把"相机看到的格子"
    # 对齐到"逻辑格号"（0~8 行优先）。现场调试时改这里即可。
    grid_rotation: int = 0         # 0 / 90 / 180 / 270
    grid_flip_x: bool = False      # 左右镜像
    grid_flip_y: bool = False      # 上下镜像

    # 棋盘坐标 → 机器人坐标（课设"坐标转换"环节）
    # robot = board_mm * scale + origin
    robot_origin_x_mm: float = 0.0
    robot_origin_y_mm: float = 0.0
    robot_mm_scale_x: float = 1.0
    robot_mm_scale_y: float = 1.0

    # ---------------- 棋子颜色阈值（HSV） ----------------
    # 浅木色棋盘的特点是"很亮但饱和度低"，白棋同样亮且更低饱和，
    # 因此用亮度 V 区分空/白，用饱和 S 排除彩色干扰，比 BGR 稳。
    #   黑棋：V < black_v_thr
    #   白棋：V > white_v_thr 且 S < white_s_thr
    #   其余：空（木色棋盘）
    # 可用界面上的"采集阈值"按钮根据现场样本自动重算
    black_v_thr: int = 80
    white_v_thr: int = 215
    white_s_thr: int = 60

    # ---------------- 右侧棋子区（取子区） ----------------
    # 归一化坐标 (x0, y0, x1, y1)，相对整帧；默认取画面右侧
    storage_roi: tuple = (0.70, 0.05, 0.995, 0.95)
    storage_pick_color: int = 1    # 机器人取黑棋
    storage_min_radius: int = 12
    storage_max_radius: int = 60
    storage_hough_param2: int = 22

    # ---------------- 盘内棋子圆检测（用于统计剩余棋子） ----------------
    hough_param2: int = 20
    hough_min_radius: int = 15
    hough_max_radius: int = 55

    # ---------------- 防抖 ----------------
    vote_frames: int = 8           # 多帧投票窗口长度

    # ---------------- 串口（PC → 下位机） ----------------
    serial_port: str = "COM3"
    serial_baud: int = 115200

    # ---------------- 对局 ----------------
    robot_color: int = 1           # 机器人执黑
    human_color: int = 2           # 对手执白
    auto_human_done: bool = True   # 自动检测对手落子；关闭后需点"对手已下完"

    # ---------------- 持久化 ----------------
    @classmethod
    def load(cls, path: str = CALIB_PATH) -> "Config":
        cfg = cls()
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                valid = {f.name for f in fields(cls)}
                for k, v in data.items():
                    if k in valid:
                        setattr(cfg, k, v)
                cfg.storage_roi = tuple(cfg.storage_roi)
            except Exception as exc:  # 标定文件损坏时退回默认值，不阻塞启动
                print("[config] 读取标定文件失败，使用默认值:", exc)
        return cfg

    def save(self, path: str = CALIB_PATH) -> None:
        data = asdict(self)
        data["storage_roi"] = list(self.storage_roi)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
