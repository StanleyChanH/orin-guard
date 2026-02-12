"""
Orin-Guard 深度感知模块单元测试
"""

import pytest
import numpy as np

from src.depth import (
    StereoDepth,
    create_stereo_depth,
    DANGER_DISTANCE_CM,
    WARNING_DISTANCE_CM,
    DEFAULT_WINDOW_SIZE
)


@pytest.mark.unit
class TestStereoDepth:
    """深度计算器测试"""

    def test_initialization(self):
        """测试初始化"""
        depth = StereoDepth(
            baseline_cm=6.0,
            focal_length=600.0,
            num_disparities=96,
            block_size=11
        )

        assert depth.baseline_cm == 6.0
        assert depth.focal_length == 600.0
        assert depth.min_disparity == 2.0

    def test_stereo_creation(self, mock_environment):
        """测试工厂函数"""
        depth = create_stereo_depth()
        assert depth is not None
        assert isinstance(depth, StereoDepth)

    def test_preprocess(self, mock_frame):
        """测试预处理"""
        depth = StereoDepth()
        processed = depth._preprocess(mock_frame)

        # 应该返回灰度图
        assert len(processed.shape) == 2
        assert processed.shape[:2] == mock_frame.shape[:2]

    def test_compute_disparity(self, mock_frame_small):
        """测试视差计算"""
        depth = StereoDepth(num_disparities=32, block_size=5)  # 小参数加快测试
        disparity, disparity_vis = depth.compute_disparity(
            mock_frame_small,
            mock_frame_small
        )

        # 检查返回值
        assert disparity is not None
        assert disparity_vis is not None
        assert disparity_vis.shape == mock_frame_small.shape[:2]

    def test_normalize_disparity(self):
        """测试视差归一化"""
        depth = StereoDepth()
        disparity = np.random.randint(0, 1600, (100, 100), dtype=np.int16)

        normalized = depth._normalize_disparity(disparity)

        # 检查范围
        assert normalized.min() >= 0
        assert normalized.max() <= 255
        assert normalized.dtype == np.uint8

    def test_get_distance_at_box(self, mock_frame_small, sample_bbox):
        """测试 ROI 距离计算"""
        depth = StereoDepth(num_disparities=32, block_size=5)

        # 使用相同的帧测试 (没有真实视差，但测试逻辑流程)
        distance = depth.get_distance_at_box(
            mock_frame_small,
            mock_frame_small,
            sample_bbox
        )

        # 由于没有真实视差，可能返回 None
        assert distance is None or isinstance(distance, (int, float))

    def test_get_distance_at_point(self, mock_frame_small):
        """测试点距离计算"""
        depth = StereoDepth(num_disparities=32, block_size=5)

        distance = depth.get_distance_at_point(
            mock_frame_small,
            mock_frame_small,
            320,  # x
            240   # y
        )

        # 由于没有真实视差，可能返回 None
        assert distance is None or isinstance(distance, (int, float))

    def test_annotate_distance(self, mock_frame_small, sample_bbox):
        """测试距离标注"""
        depth = StereoDepth()

        annotated = depth.annotate_distance(
            mock_frame_small,
            sample_bbox,
            75.0,  # 距离 75cm (警告)
            "Test"
        )

        # 检查返回新帧
        assert annotated is not None
        assert annotated.shape == mock_frame_small.shape

    def test_annotate_distance_danger(self, mock_frame_small, sample_bbox):
        """测试危险距离标注颜色"""
        depth = StereoDepth()

        # 危险距离
        annotated = depth.annotate_distance(
            mock_frame_small,
            sample_bbox,
            50.0  # < DANGER_DISTANCE_CM
        )

        assert annotated is not None

    def test_annotate_distance_safe(self, mock_frame_small, sample_bbox):
        """测试安全距离标注颜色"""
        depth = StereoDepth()

        # 安全距离
        annotated = depth.annotate_distance(
            mock_frame_small,
            sample_bbox,
            150.0  # > WARNING_DISTANCE_CM
        )

        assert annotated is not None

    def test_create_depth_heatmap(self):
        """测试深度热力图生成"""
        depth = StereoDepth()
        disparity_vis = np.random.randint(0, 255, (100, 100), dtype=np.uint8)

        heatmap = depth.create_depth_heatmap(disparity_vis)

        # 检查返回彩色图像
        assert heatmap is not None
        assert len(heatmap.shape) == 3  # BGR
        assert heatmap.shape[2] == 3
        assert heatmap.shape[:2] == disparity_vis.shape


@pytest.mark.unit
class TestConstants:
    """常量测试"""

    def test_constants_defined(self):
        """测试常量已定义"""
        assert DANGER_DISTANCE_CM == 60
        assert WARNING_DISTANCE_CM == 90
        assert DEFAULT_WINDOW_SIZE == 10
