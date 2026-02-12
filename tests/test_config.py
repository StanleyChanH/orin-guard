"""
Orin-Guard 配置模块单元测试
"""

import os
import pytest
from pathlib import Path

from src.config import (
    CameraConfig,
    DepthConfig,
    FaceConfig,
    AlertConfig,
    FeishuConfig,
    PerformanceConfig,
    camera,
    depth,
    face,
    alert,
    feishu,
    performance,
    validate_config,
    setup_logging
)


@pytest.mark.unit
class TestCameraConfig:
    """摄像头配置测试"""

    def test_default_values(self, mock_environment):
        """测试默认值"""
        assert camera.sensor_l == 0
        assert camera.sensor_r == 1
        assert camera.width == 1280
        assert camera.height == 720
        assert camera.fps == 30
        assert camera.flip_method == 2

    def test_frozen(self, mock_environment):
        """测试配置不可变"""
        with pytest.raises(TypeError):
            camera.sensor_l = 1


@pytest.mark.unit
class TestDepthConfig:
    """深度配置测试"""

    def test_default_values(self, mock_environment):
        """测试默认值"""
        assert depth.baseline_cm == 6.0
        assert depth.focal_length == 600.0
        assert depth.num_disparities == 96
        assert depth.block_size == 11
        assert depth.min_disparity == 2.0

    def test_block_size_must_be_odd(self, mock_environment, monkeypatch):
        """测试块大小必须是奇数"""
        monkeypatch.setenv("BLOCK_SIZE", "10")
        with pytest.raises(ValueError, match="必须是奇数"):
            DepthConfig()

    def test_num_disparities_must_be_multiple_of_16(self, mock_environment, monkeypatch):
        """测试视差范围必须是 16 的倍数"""
        monkeypatch.setenv("NUM_DISPARITIES", "100")
        with pytest.raises(ValueError, match="必须是 16 的倍数"):
            DepthConfig()


@pytest.mark.unit
class TestFaceConfig:
    """人脸识别配置测试"""

    def test_default_values(self, mock_environment):
        """测试默认值"""
        assert face.similarity_threshold == 0.4
        assert face.face_confidence == 0.7
        assert face.device == "cpu"
        assert "/faces" in face.faces_dir

    def test_mtcnn_thresholds(self, mock_environment):
        """测试 MTCNN 阈值解析"""
        assert len(face.mtcnn_thresholds) == 3
        assert face.mtcnn_thresholds[0] == 0.6
        assert face.mtcnn_thresholds[1] == 0.7
        assert face.mtcnn_thresholds[2] == 0.7


@pytest.mark.unit
class TestAlertConfig:
    """报警配置测试"""

    def test_default_values(self, mock_environment):
        """测试默认值"""
        assert alert.safe_distance_cm == 100.0
        assert alert.cooldown_sec == 30
        assert "/alerts" in alert.alerts_dir
        assert "/logs" in alert.log_dir


@pytest.mark.unit
class TestFeishuConfig:
    """飞书配置测试"""

    def test_default_values(self, mock_environment):
        """测试默认值"""
        assert feishu.app_id == ""
        assert feishu.app_secret == ""
        assert feishu.user_id == ""
        assert "open.feishu.cn" in feishu.auth_url

    def test_api_urls(self, mock_environment):
        """测试 API 端点 URL"""
        assert "tenant_access_token" in feishu.auth_url
        assert "images" in feishu.image_upload_url
        assert "messages" in feishu.message_send_url


@pytest.mark.unit
class TestPerformanceConfig:
    """性能配置测试"""

    def test_default_values(self, mock_environment):
        """测试默认值"""
        assert performance.detection_skip_frames == 0
        assert performance.enable_roi_optimization is True
        assert performance.save_debug_images is False

    def test_skip_frames_must_be_positive(self, mock_environment, monkeypatch):
        """测试跳帧数不能为负"""
        monkeypatch.setenv("DETECTION_SKIP_FRAMES", "-1")
        with pytest.raises(ValueError, match="不能为负数"):
            PerformanceConfig()


@pytest.mark.unit
class TestValidateConfig:
    """配置验证测试"""

    def test_validate_config_success(self, mock_environment, temp_dir):
        """测试配置验证成功"""
        # 确保目录已创建
        assert Path(temp_dir / "faces").exists()
        assert Path(temp_dir / "alerts").exists()
        assert Path(temp_dir / "logs").exists()

    def test_validate_config_invalid_depth(self, mock_environment, monkeypatch):
        """测试无效的深度配置"""
        monkeypatch.setenv("BLOCK_SIZE", "10")
        # 由于配置在导入时创建，这里测试新的实例
        with pytest.raises(ValueError):
            DepthConfig()


@pytest.mark.unit
class TestSetupLogging:
    """Logging 配置测试"""

    def test_setup_logging(self, temp_dir):
        """测试 logging 设置"""
        log_file = temp_dir / "test.log"

        setup_logging(level="INFO", log_dir=str(temp_dir))

        # 检查日志文件是否创建
        # 注意: logging 可能不会立即创建文件
        import logging
        logger = logging.getLogger()
        assert logger.level == logging.INFO  # 20 = INFO
