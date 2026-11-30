# -*- coding: utf-8 -*-
"""
vision_core.py —— 视觉识别核心（与界面完全解耦，便于单独测试）

流程沿用 2024-NUEDC-E 的 sanqi.py：
    取帧 → 高斯模糊 → Canny 边缘 → 最大轮廓（整块棋盘）
    → 自动寻找内嵌的 3x3 网格正方形 → 九宫格格心
    → 格心 HSV 颜色判 空/黑/白 → HoughCircles 找盘外（取子区）棋子
→ 多帧投票防抖。

针对本项目木色棋盘的改动：
    1. 木色很亮但饱和度低，改用 HSV 的 V/S 判色，避免把木色误判成白棋；
    2. 实际棋盘外框内还有上下两排取子圆位，3x3 网格是内嵌正方形，
       因此先找内嵌正方形，找不到再按比例内缩；
    3. 取子区搜索整块外框内部、排除九宫格内部的棋子。
"""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from coordinate import BoardGeometry, build_index_mapping, order_corners


@dataclass
class BoardDetection:
    corners: np.ndarray          # 3x3 网格四角（左上/右上/右下/左下），用于格心与坐标
    board_corners: np.ndarray    # 整块棋盘外框四角，用于取子区搜索
    geometry: BoardGeometry
    cell_centers_px: list        # 9 个格心（相机格号顺序）
    cell_radius_px: float        # 画内接圆半径
    sample_radius_px: float      # 取色圆半径（比棋子小，避免混入棋盘底色）
    area: float


@dataclass
class StorageDetection:
    circles: list                # [(center_px, radius, color), ...]
    pick_px: tuple               # 下一个可取棋子的像素坐标，None 表示没有
    pick_color: int


def _bgr_to_hsv(bgr):
    pixel = np.uint8([[bgr]])
    return cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]


class BoardDetector:
    def __init__(self, cfg):
        self.cfg = cfg

    def _inset_corners(self, board_corners):
        """按配置比例把外框四角内缩成 3x3 网格四角。"""
        cfg = self.cfg
        top_left, top_right, bottom_right, bottom_left = board_corners

        def point(u, v):
            return (top_left * (1 - u) * (1 - v) + top_right * u * (1 - v)
                    + bottom_right * u * v + bottom_left * (1 - u) * v)

        left, right = cfg.grid_left_ratio, cfg.grid_right_ratio
        top, bottom = cfg.grid_top_ratio, cfg.grid_bottom_ratio
        return np.array([
            point(left, top), point(right, top),
            point(right, bottom), point(left, bottom),
        ], dtype=np.float32)

    def detect(self, frame):
        """检测棋盘与 3x3 网格；失败返回 None。"""
        cfg = self.cfg
        height, width = frame.shape[:2]
        left = int(width * cfg.crop_x_margin)
        right = width - left
        if right <= left:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        roi = gray[:, left:right]

        edges = cv2.Canny(roi, 50, 150, apertureSize=3)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        # 整块棋盘 = 面积最大的轮廓
        board_contour = max(contours, key=cv2.contourArea)
        board_area = cv2.contourArea(board_contour)
        if board_area < cfg.board_area_ratio * roi.shape[0] * roi.shape[1]:
            return None

        board_box = cv2.boxPoints(cv2.minAreaRect(board_contour))
        board_box[:, 0] += left
        board_corners = order_corners(board_box)

        # 内嵌的 3x3 网格 = 面积适中、接近正方形的最大轮廓
        grid_corners = None
        grid_area = 0.0
        if cfg.grid_is_inset:
            for contour in contours:
                if contour is board_contour:
                    continue
                area = cv2.contourArea(contour)
                if area < board_area * cfg.grid_area_min_ratio:
                    continue
                if area > board_area * cfg.grid_area_max_ratio:
                    continue
                rect = cv2.minAreaRect(contour)
                side_w, side_h = rect[1]
                if side_w <= 1 or side_h <= 1:
                    continue
                if max(side_w, side_h) / min(side_w, side_h) > cfg.grid_aspect_max:
                    continue
                if area > grid_area:
                    grid_area = area
                    box = cv2.boxPoints(rect)
                    box[:, 0] += left
                    grid_corners = order_corners(box)

        if grid_corners is None:
            if cfg.grid_is_inset:
                grid_corners = self._inset_corners(board_corners)
            else:
                grid_corners = board_corners.copy()
            grid_area = board_area

        mapping = build_index_mapping(cfg.grid_rotation, cfg.grid_flip_x, cfg.grid_flip_y)
        geometry = BoardGeometry(
            grid_corners,
            board_size_mm=cfg.board_size_mm,
            mapping=mapping,
            origin_x=cfg.robot_origin_x_mm,
            origin_y=cfg.robot_origin_y_mm,
            scale_x=cfg.robot_mm_scale_x,
            scale_y=cfg.robot_mm_scale_y,
        )

        top_left, top_right, bottom_right, bottom_left = grid_corners
        width_px = max(np.linalg.norm(top_right - top_left),
                       np.linalg.norm(bottom_right - bottom_left))
        height_px = max(np.linalg.norm(bottom_left - top_left),
                        np.linalg.norm(top_right - bottom_right))
        cell_side = min(width_px, height_px) / 3.0
        cell_radius_px = cell_side * cfg.cell_radius_ratio
        sample_radius_px = cell_side * cfg.sample_radius_ratio

        centers = [geometry.cell_center_px(i) for i in range(9)]
        return BoardDetection(grid_corners, board_corners, geometry, centers,
                              cell_radius_px, sample_radius_px, grid_area)


# --------------------------------------------------------------------------- #
# 棋子颜色判定
# --------------------------------------------------------------------------- #
class PieceClassifier:
    """用格心取色圆的 HSV 判定：0 空 / 1 黑 / 2 白。"""

    def __init__(self, cfg):
        self.cfg = cfg

    def classify_hsv(self, h, s, v):
        if v < self.cfg.black_v_thr:
            return 1
        if v > self.cfg.white_v_thr and s < self.cfg.white_s_thr:
            return 2
        return 0

    def classify_bgr(self, bgr):
        h, s, v = _bgr_to_hsv(bgr)
        return self.classify_hsv(int(h), int(s), int(v))

    @staticmethod
    def mean_color(frame, center, radius):
        """取色圆的平均颜色 (B, G, R)。"""
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (int(round(center[0])), int(round(center[1]))),
                   max(1, int(radius)), 255, thickness=-1)
        mean = cv2.mean(frame, mask=mask)
        return float(mean[0]), float(mean[1]), float(mean[2])

    def classify_cells(self, frame, centers, radius):
        """返回 9 个格子的平均颜色与判定值。"""
        colors = []
        labels = []
        for center in centers:
            color = self.mean_color(frame, center, radius)
            colors.append(color)
            labels.append(self.classify_bgr(color))
        return colors, labels


def calibrate_thresholds(cfg, samples, margin=20):
    """
    根据现场采集的样本自动重算 HSV 阈值。

    samples: {0: [空格样本BGR...], 1: [黑棋样本...], 2: [白棋样本...]}
    有空格样本时取"空格与棋子"的亮度中点作为阈值，最稳。
    """
    empty = [tuple(int(v) for v in _bgr_to_hsv(c)) for c in samples.get(0, [])]
    black = [tuple(int(v) for v in _bgr_to_hsv(c)) for c in samples.get(1, [])]
    white = [tuple(int(v) for v in _bgr_to_hsv(c)) for c in samples.get(2, [])]

    # H,S,V -> 下标 2 是 V
    if black and empty:
        cfg.black_v_thr = int((max(c[2] for c in black) + min(c[2] for c in empty)) / 2)
    elif black:
        cfg.black_v_thr = min(200, int(max(c[2] for c in black) + margin))

    if white and empty:
        cfg.white_v_thr = int((max(c[2] for c in empty) + min(c[2] for c in white)) / 2)
    elif white:
        cfg.white_v_thr = int(min(c[2] for c in white) - margin)

    if white:
        cfg.white_s_thr = min(255, int(max(c[1] for c in white) + margin))

    if cfg.white_v_thr <= cfg.black_v_thr + 10:
        cfg.white_v_thr = min(255, cfg.black_v_thr + 30)
    return cfg


# --------------------------------------------------------------------------- #
# 多帧投票防抖
# --------------------------------------------------------------------------- #
class VoteFilter:
    def __init__(self, frames=8, cells=9):
        self.frames = max(1, int(frames))
        self.buffers = [deque(maxlen=self.frames) for _ in range(cells)]

    def reset(self):
        for buffer in self.buffers:
            buffer.clear()

    def update(self, labels):
        result = []
        for i in range(9):
            self.buffers[i].append(int(labels[i]))
            counts = {}
            for value in self.buffers[i]:
                counts[value] = counts.get(value, 0) + 1
            result.append(max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0])
        return result


# --------------------------------------------------------------------------- #
# 取子区（棋盘的上下两排圆位）检测
# --------------------------------------------------------------------------- #
class StorageDetector:
    def __init__(self, cfg, classifier):
        self.cfg = cfg
        self.classifier = classifier

    def detect(self, frame, grid_corners=None, board_corners=None):
        """
        在整块棋盘外框内找黑棋（取子区），排除九宫格内部的棋子。
        grid_corners / board_corners 为空时退回 config.storage_roi 的固定区域。
        """
        cfg = self.cfg
        height, width = frame.shape[:2]

        if board_corners is not None:
            xs = board_corners[:, 0]
            ys = board_corners[:, 1]
            x0 = max(0, int(xs.min()))
            x1 = min(width, int(xs.max()))
            y0 = max(0, int(ys.min()))
            y1 = min(height, int(ys.max()))
        else:
            x0 = int(cfg.storage_roi[0] * width)
            y0 = int(cfg.storage_roi[1] * height)
            x1 = int(cfg.storage_roi[2] * width)
            y1 = int(cfg.storage_roi[3] * height)

        result = StorageDetection([], None, cfg.storage_pick_color)
        if x1 - x0 < 10 or y1 - y0 < 10:
            return result

        sub = frame[y0:y1, x0:x1]
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)

        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=max(10, cfg.storage_min_radius * 1.5),
            param1=60, param2=cfg.storage_hough_param2,
            minRadius=cfg.storage_min_radius, maxRadius=cfg.storage_max_radius,
        )
        if circles is None:
            return result

        polygon = None
        if grid_corners is not None:
            polygon = grid_corners.reshape(-1, 1, 2).astype(np.int32)

        candidates = []
        for cx, cy, radius in np.round(circles[0]).astype(int):
            center = (int(cx + x0), int(cy + y0))
            if polygon is not None:
                if cv2.pointPolygonTest(polygon, (float(center[0]), float(center[1])), False) >= 0:
                    continue  # 在九宫格内，不属取子区
            radius = int(radius)
            color = self.classifier.classify_bgr(
                PieceClassifier.mean_color(frame, center, max(1, radius * 0.6)))
            result.circles.append((center, radius, color))
            if color == cfg.storage_pick_color:
                candidates.append(center)

        if candidates:
            if board_corners is not None:
                board_center = tuple(np.mean(board_corners, axis=0))
                result.pick_px = min(
                    candidates,
                    key=lambda p: (p[0] - board_center[0]) ** 2 + (p[1] - board_center[1]) ** 2)
            else:
                result.pick_px = min(candidates, key=lambda p: p[1])
        return result


# --------------------------------------------------------------------------- #
# 可视化
# --------------------------------------------------------------------------- #
_PIECE_TEXT = {0: "", 1: "B", 2: "W"}
_PIECE_COLOR = {0: (160, 160, 160), 1: (0, 0, 0), 2: (255, 255, 255)}


def draw_overlay(frame, detection, labels, storage=None):
    """在帧上画外框、九宫格、格心、棋子判定与取子区。labels 为相机格号顺序。"""
    if detection is not None:
        cv2.polylines(frame, [detection.board_corners.astype(int).reshape(-1, 1, 2)],
                      True, (120, 120, 120), 1)
        cv2.polylines(frame, [detection.corners.astype(int).reshape(-1, 1, 2)],
                      True, (0, 255, 0), 2)
        for i, center in enumerate(detection.cell_centers_px):
            center_i = (int(center[0]), int(center[1]))
            radius = int(detection.cell_radius_px)
            cv2.circle(frame, center_i, radius, (255, 0, 0), 1)
            cv2.putText(frame, str(i + 1), (center_i[0] - 6, center_i[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            value = labels[i] if labels is not None and i < len(labels) else 0
            if value != 0:
                cv2.circle(frame, center_i, max(3, radius // 2), _PIECE_COLOR[value], -1)
                cv2.putText(frame, _PIECE_TEXT[value],
                            (center_i[0] - 8, center_i[1] + 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    if storage is not None and storage.pick_px is not None:
        cv2.circle(frame, tuple(int(v) for v in storage.pick_px), 18, (0, 255, 255), 2)
        cv2.putText(frame, "PICK", (int(storage.pick_px[0]) - 20, int(storage.pick_px[1]) - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
