# -*- coding: utf-8 -*-
"""
coordinate.py —— 棋盘四角定位、九宫格坐标、像素↔毫米坐标变换

参考仓库用"旋转矩阵 + 角度正负互换"计算 9 个格心，容易出错；
这里改为：先对棋盘四角统一排序，再用双线性插值求 9 个格心，
天然支持棋盘平移/旋转/透视，代码更短也更稳。

像素 → 棋盘毫米：用四点透视变换（cv2.getPerspectiveTransform），
即课设"坐标转换"部分要求的把图像坐标换成以棋盘为基准的坐标。
"""

import cv2
import numpy as np


def order_corners(points):
    """把任意顺序的 4 个角点排成 左上、右上、右下、左下。"""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    top_left = pts[np.argmin(s)]
    bottom_right = pts[np.argmax(s)]
    top_right = pts[np.argmax(d)]
    bottom_left = pts[np.argmin(d)]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def build_index_mapping(rotation: int = 0, flip_x: bool = False, flip_y: bool = False):
    """
    生成"相机格号 → 逻辑格号"的映射表。

    相机格号：按画面从上到下、从左到右 0~8。
    逻辑格号：对局/机器人使用的 0~8。
    通过 rotation(0/90/180/270) 与 flip_x/flip_y 把两者对齐。
    返回长度为 9 的列表 mapping，满足 logical = mapping[camera_index]。
    """
    rotation = int(rotation) % 360

    def logical_to_camera(idx):
        r, c = divmod(idx, 3)
        if flip_x:
            c = 2 - c
        if flip_y:
            r = 2 - r
        if rotation == 90:      # 顺时针 90°
            r, c = c, 2 - r
        elif rotation == 180:
            r, c = 2 - r, 2 - c
        elif rotation == 270:   # 逆时针 90°
            r, c = 2 - c, r
        return r * 3 + c

    cam_to_logical = [0] * 9
    for logical in range(9):
        cam_to_logical[logical_to_camera(logical)] = logical
    return cam_to_logical


class BoardGeometry:
    """由棋盘四角得到：9 个格心（像素/毫米）以及任意像素点的毫米坐标。"""

    def __init__(self, corners, board_size_mm=240.0, mapping=None,
                 origin_x=0.0, origin_y=0.0, scale_x=1.0, scale_y=1.0):
        self.corners = order_corners(corners)
        self.size_mm = float(board_size_mm)
        self.mapping = list(mapping) if mapping is not None else list(range(9))
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.scale_x = float(scale_x)
        self.scale_y = float(scale_y)

        s = self.size_mm
        dst = np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float32)
        self._h = cv2.getPerspectiveTransform(self.corners, dst)

    # ---------- 像素坐标 ----------
    def _bilinear(self, u, v):
        """u 为列方向比例(0~1)，v 为行方向比例(0~1)，返回像素坐标。"""
        tl, tr, br, bl = self.corners
        return (tl * (1 - u) * (1 - v) + tr * u * (1 - v)
                + br * u * v + bl * (1 - u) * v)

    def cell_center_px(self, camera_index):
        """相机格号 0~8 的格心像素坐标。"""
        r, c = divmod(camera_index, 3)
        return self._bilinear((c + 0.5) / 3.0, (r + 0.5) / 3.0)

    def logical_cell_px(self, logical_index):
        """逻辑格号 0~8 的格心像素坐标。"""
        camera_index = self.mapping.index(logical_index)
        return self.cell_center_px(camera_index)

    def cell_corners_px(self, camera_index):
        """某个小格的 4 个角点像素坐标，用于画格子。"""
        r, c = divmod(camera_index, 3)
        u0, u1 = c / 3.0, (c + 1) / 3.0
        v0, v1 = r / 3.0, (r + 1) / 3.0
        return np.array([
            self._bilinear(u0, v0), self._bilinear(u1, v0),
            self._bilinear(u1, v1), self._bilinear(u0, v1),
        ])

    # ---------- 毫米坐标 ----------
    def pixel_to_board_mm(self, point):
        """像素点 → 棋盘毫米坐标（棋盘左上角为原点）。"""
        p = np.array([[[float(point[0]), float(point[1])]]], dtype=np.float32)
        out = cv2.perspectiveTransform(p, self._h)[0, 0]
        return float(out[0]), float(out[1])

    def board_mm_to_robot(self, mm_point):
        """棋盘毫米 → 机器人坐标（按 config 的 origin/scale 换算）。"""
        x = mm_point[0] * self.scale_x + self.origin_x
        y = mm_point[1] * self.scale_y + self.origin_y
        return float(x), float(y)

    def pixel_to_robot(self, point):
        return self.board_mm_to_robot(self.pixel_to_board_mm(point))

    def logical_cell_robot(self, logical_index):
        """逻辑格号 → 机器人落子坐标（mm）。"""
        return self.pixel_to_robot(self.logical_cell_px(logical_index))

    def logical_cell_mm(self, logical_index):
        """逻辑格号 → 棋盘毫米坐标。"""
        return self.pixel_to_board_mm(self.logical_cell_px(logical_index))
