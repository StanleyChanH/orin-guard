"""
Orin-Guard 安防系统 - 深度感知模块（简化版）

本模块在单目模式下仅提供占位实现，所有深度计算方法返回 None。
保留此模块以保持接口兼容性。
"""

import cv2
import logging
import numpy as np
from typing import Tuple, Optional
from src.config import depth as depth_config

logger = logging.getLogger(__name__)

# 常量定义
DANGER_DISTANCE_CM = 60  # 危险距离阈值
WARNING_DISTANCE_CM = 90  # 警告距离阈值


class StereoDepth:
    """
    深度计算器（单目模式简化版）

    在单目模式下，所有深度计算方法返回 None。
    保留此类以保持接口兼容性。
    """

    def __init__(
        self,
        baseline_cm: float = 6.0,
        focal_length: float = 600.0,
        num_disparities: int = 96,
        block_size: int = 11,
        min_disparity: float = 2.0
    ):
        """
        初始化深度计算器（单目模式）

        Args:
            baseline_cm: 双目基线距离 (厘米) - 单目模式不使用
            focal_length: 焦距 (像素) - 单目模式不使用
            num_disparities: 视差范围 - 单目模式不使用
            block_size: SGBM 匹配块大小 - 单目模式不使用
            min_disparity: 最小视差阈值 - 单目模式不使用
        """
        logger.info("深度计算器初始化（单目模式：距离计算不可用）")

    def get_distance_at_box(
        self,
        left_frame: np.ndarray,
        right_frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        window_size: int = 10
    ) -> Optional[float]:
        """
        计算指定 bbox 区域的物理距离（单目模式返回 None）

        Args:
            left_frame: 左眼图像 (BGR)
            right_frame: 右眼图像 (BGR)，单目模式下为 None
            bbox: 人脸边界框 (x1, y1, x2, y2)
            window_size: 中心采样窗口大小 (像素)

        Returns:
            Optional[float]: 距离 (厘米)，单目模式返回 None
        """
        # 单目模式：无法计算距离
        return None

    def get_distance_at_point(
        self,
        left_frame: np.ndarray,
        right_frame: np.ndarray,
        x: int,
        y: int,
        window_size: int = 10
    ) -> Optional[float]:
        """
        计算指定点的物理距离（单目模式返回 None）

        Args:
            left_frame: 左眼图像 (BGR)
            right_frame: 右眼图像 (BGR)，单目模式下为 None
            x: X 坐标
            y: Y 坐标
            window_size: 采样窗口大小

        Returns:
            Optional[float]: 距离 (厘米)，单目模式返回 None
        """
        # 单目模式：无法计算距离
        return None

    def annotate_distance(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        distance_cm: float,
        label: str = ""
    ) -> np.ndarray:
        """
        在帧上标注距离信息

        Args:
            frame: 输入帧
            bbox: 边界框 (x1, y1, x2, y2)
            distance_cm: 距离 (厘米)
            label: 附加标签

        Returns:
            np.ndarray: 标注后的帧
        """
        x1, y1, x2, y2 = bbox

        # 根据距离选择颜色
        if distance_cm < DANGER_DISTANCE_CM:
            color = (0, 0, 255)  # 红色 (危险)
        elif distance_cm < WARNING_DISTANCE_CM:
            color = (0, 165, 255)  # 橙色 (警告)
        else:
            color = (0, 255, 0)  # 绿色 (安全)

        # 绘制边界框
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # 绘制距离标签
        text = f"{distance_cm:.1f}cm"
        if label:
            text = f"{label} | {text}"

        # 标签背景
        (text_w, text_h), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
        )
        cv2.rectangle(
            frame,
            (x1, y1 - text_h - 10),
            (x1 + text_w + 10, y1),
            color,
            -1
        )

        # 标签文字
        cv2.putText(
            frame, text, (x1 + 5, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )

        return frame


def create_stereo_depth() -> StereoDepth:
    """
    工厂函数: 创建深度计算器（单目模式）

    Returns:
        StereoDepth: 深度计算器实例
    """
    return StereoDepth()

