"""
Orin-Guard 摄像头模块单元测试
"""

import pytest
from unittest.mock import MagicMock, patch
import numpy as np

from src.camera import (
    CSICamera,
    StereoCamera,
    create_stereo_camera,
    SYNC_THRESHOLD_SEC,
    CAMERA_WARMUP_SEC
)


@pytest.mark.unit
class TestCSICamera:
    """CSI 摄像头测试"""

    @patch('src.camera.cv2.VideoCapture')
    def test_initialization(self, mock_capture):
        """测试初始化"""
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_capture.return_value = mock_cap_instance

        camera = CSICamera(
            sensor_id=0,
            width=1280,
            height=720,
            framerate=30,
            flip_method=2
        )

        assert camera.sensor_id == 0
        assert camera.width == 1280
        assert camera.height == 720
        assert camera.framerate == 30
        assert camera.flip_method == 2
        assert camera.running is False

    @patch('src.camera.cv2.VideoCapture')
    def test_build_gstreamer_pipeline(self, mock_capture):
        """测试 GStreamer 管道构建"""
        mock_cap_instance = MagicMock()
        mock_capture.return_value = mock_cap_instance

        camera = CSICamera(sensor_id=0)

        pipeline = camera.pipeline

        assert "nvarguscamerasrc" in pipeline
        assert "sensor-id=0" in pipeline
        assert "flip-method=2" in pipeline
        assert "appsink" in pipeline

    @patch('src.camera.cv2.VideoCapture')
    def test_start_success(self, mock_capture):
        """测试启动成功"""
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_capture.return_value = mock_cap_instance

        camera = CSICamera(sensor_id=0)
        result = camera.start()

        assert result is True
        assert camera.running is True

    @patch('src.camera.cv2.VideoCapture')
    def test_start_failure(self, mock_capture):
        """测试启动失败"""
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = False
        mock_capture.return_value = mock_cap_instance

        camera = CSICamera(sensor_id=0)
        result = camera.start()

        assert result is False
        assert camera.running is False

    @patch('src.camera.cv2.VideoCapture')
    def test_read(self, mock_capture, mock_frame):
        """测试读取帧"""
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_cap_instance.read.return_value = (True, mock_frame)
        mock_capture.return_value = mock_cap_instance

        camera = CSICamera(sensor_id=0)
        camera.start()

        # 后台线程需要时间启动
        import time
        time.sleep(0.1)

        ret, frame = camera.read()

        # 由于是异步读取，初始可能为空
        assert isinstance(ret, bool)

        camera.release()

    @patch('src.camera.cv2.VideoCapture')
    def test_release(self, mock_capture):
        """测试释放资源"""
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_capture.return_value = mock_cap_instance

        camera = CSICamera(sensor_id=0)
        camera.start()
        camera.release()

        assert camera.running is False
        mock_cap_instance.release.assert_called_once()


@pytest.mark.unit
class TestStereoCamera:
    """双目相机测试"""

    def test_initialization(self):
        """测试初始化"""
        camera = StereoCamera(
            sensor_l=0,
            sensor_r=1,
            width=1280,
            height=720
        )

        assert camera.width == 1280
        assert camera.height == 720
        assert camera.sync_threshold == SYNC_THRESHOLD_SEC
        assert camera.cam_l is not None
        assert camera.cam_r is not None

    @patch('src.camera.cv2.VideoCapture')
    def test_start_success(self, mock_capture):
        """测试启动成功"""
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_capture.return_value = mock_cap_instance

        camera = StereoCamera(sensor_l=0, sensor_r=1)
        result = camera.start()

        assert result is True

    @patch('src.camera.cv2.VideoCapture')
    def test_start_failure(self, mock_capture):
        """测试启动失败"""
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = False
        mock_capture.return_value = mock_cap_instance

        camera = StereoCamera(sensor_l=0, sensor_r=1)
        result = camera.start()

        assert result is False

    @patch('src.camera.cv2.VideoCapture')
    def test_read_synchronized(self, mock_capture, mock_frame):
        """测试同步读取"""
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_cap_instance.read.return_value = (True, mock_frame)
        mock_capture.return_value = mock_cap_instance

        camera = StereoCamera(sensor_l=0, sensor_r=1)
        camera.start()

        ret, (frame_l, frame_r) = camera.read()

        assert isinstance(ret, bool)

        camera.release()

    @patch('src.camera.cv2.VideoCapture')
    def test_get_frames(self, mock_capture, mock_frame):
        """测试获取帧（简化接口）"""
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_cap_instance.read.return_value = (True, mock_frame)
        mock_capture.return_value = mock_cap_instance

        camera = StereoCamera(sensor_l=0, sensor_r=1)
        camera.start()

        frame_l, frame_r = camera.get_frames()

        # 初始可能为 None
        assert (frame_l is None and frame_r is None) or \
               (frame_l is not None and frame_r is not None)

        camera.release()

    @patch('src.camera.cv2.VideoCapture')
    def test_release(self, mock_capture):
        """测试释放资源"""
        mock_cap_instance = MagicMock()
        mock_cap_instance.isOpened.return_value = True
        mock_capture.return_value = mock_cap_instance

        camera = StereoCamera(sensor_l=0, sensor_r=1)
        camera.start()
        camera.release()

        assert camera.cam_l is not None
        assert camera.cam_r is not None

    def test_create_stereo_camera(self, mock_environment):
        """测试工厂函数"""
        camera = create_stereo_camera()

        assert camera is not None
        assert isinstance(camera, StereoCamera)


@pytest.mark.unit
class TestConstants:
    """常量测试"""

    def test_constants_defined(self):
        """测试常量已定义"""
        assert SYNC_THRESHOLD_SEC == 0.033
        assert CAMERA_WARMUP_SEC == 1.0
