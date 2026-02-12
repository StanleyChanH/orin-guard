"""
Orin-Guard 测试配置和共享 fixtures

提供 pytest 配置和各模块测试所需的共享 fixtures。
"""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
import numpy as np

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def temp_dir():
    """临时目录 fixture"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_frame():
    """模拟视频帧 (1280x720 BGR)"""
    return np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)


@pytest.fixture
def mock_frame_small():
    """模拟小尺寸视频帧 (640x480 BGR)"""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def mock_disparity_map():
    """模拟视差图"""
    return np.random.randint(0, 96, (480, 640), dtype=np.int16)


@pytest.fixture
def sample_bbox():
    """示例人脸边界框 (x1, y1, x2, y2)"""
    return (100, 100, 200, 200)


@pytest.fixture
def mock_environment(temp_dir, monkeypatch):
    """模拟环境变量配置"""
    monkeypatch.setenv("SENSOR_L", "0")
    monkeypatch.setenv("SENSOR_R", "1")
    monkeypatch.setenv("CAMERA_WIDTH", "1280")
    monkeypatch.setenv("CAMERA_HEIGHT", "720")
    monkeypatch.setenv("CAMERA_FPS", "30")
    monkeypatch.setenv("FLIP_METHOD", "2")
    monkeypatch.setenv("BASELINE_CM", "6.0")
    monkeypatch.setenv("FOCAL_LENGTH", "600.0")
    monkeypatch.setenv("NUM_DISPARITIES", "96")
    monkeypatch.setenv("BLOCK_SIZE", "11")
    monkeypatch.setenv("MIN_DISPARITY", "2.0")
    monkeypatch.setenv("MTCNN_THRESHOLDS", "0.6,0.7,0.7")
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.4")
    monkeypatch.setenv("FACE_CONFIDENCE", "0.7")
    monkeypatch.setenv("DEVICE", "cpu")  # 使用 CPU 避免 CUDA 依赖
    monkeypatch.setenv("SAFE_DISTANCE_CM", "100.0")
    monkeypatch.setenv("ALERT_COOLDOWN_SEC", "30")
    monkeypatch.setenv("DETECTION_SKIP_FRAMES", "0")
    monkeypatch.setenv("ENABLE_ROI_OPTIMIZATION", "true")
    monkeypatch.setenv("FACES_DIR", str(temp_dir / "faces"))
    monkeypatch.setenv("ALERTS_DIR", str(temp_dir / "alerts"))
    monkeypatch.setenv("LOG_DIR", str(temp_dir / "logs"))
    monkeypatch.setenv("FEISHU_APP_ID", "")
    monkeypatch.setenv("FEISHU_APP_SECRET", "")
    monkeypatch.setenv("FEISHU_USER_ID", "")


@pytest.fixture
def mock_torch_device(monkeypatch):
    """模拟 PyTorch 设备 (使用 CPU)"""
    # 模拟 torch.cuda.is_available() 返回 False
    import torch
    monkeypatch.setattr(torch, "cuda", MagicMock(is_available=lambda: False))


@pytest.fixture
def mock_camera(mock_frame):
    """模拟摄像头"""
    camera = MagicMock()
    camera.read.return_value = (True, mock_frame)
    camera.get_timestamp.return_value = 1234567890.0
    return camera


@pytest.fixture
def mock_mtcnn():
    """模拟 MTCNN 人脸检测器"""
    mtcnn = MagicMock()
    # 模拟检测到一个人脸
    mtcnn.detect.return_value = (
        np.array([[100, 100, 200, 200]], dtype=float),
        np.array([0.95])
    )
    # 模拟人脸对齐
    mtcnn.return_value = MagicMock()
    return mtcnn


@pytest.fixture
def mock_resnet():
    """模拟 InceptionResnetV1 特征提取器"""
    resnet = MagicMock()
    # 模拟返回特征向量
    resnet.return_value.cpu.return_value.numpy.return_value = np.zeros((1, 512))
    resnet.eval = MagicMock()
    return resnet


@pytest.fixture
def mock_requests():
    """模拟 requests 模块"""
    requests_mock = MagicMock()

    # 模拟成功的 token 响应
    token_response = MagicMock()
    token_response.json.return_value = {
        "code": 0,
        "tenant_access_token": "test_token",
        "expire": 7200
    }
    requests_mock.post.return_value = token_response

    return requests_mock


# Pytest 配置
def pytest_configure(config):
    """Pytest 配置"""
    config.addinivalue_line(
        "markers",
        "unit: 单元测试"
    )
    config.addinivalue_line(
        "markers",
        "integration: 集成测试"
    )
    config.addinivalue_line(
        "markers",
        "slow: 慢速测试"
    )
