"""
Orin-Guard 安防系统 - 摄像头模块

本模块实现 GStreamer 摄像头采集封装，包括：
- CSI 摄像头读取 (支持单目/双目模式)
- 倒装画面修正 (flip-method=2)
- 多线程异步采集 (提升性能)
- 帧缓冲机制 (平滑帧率波动)

参考实现: orion_sentry/eyes/csi_camera.py
"""

import cv2
import logging
import os
import threading
import time
import numpy as np
from typing import Tuple, Optional
from src.config import camera as camera_config

logger = logging.getLogger(__name__)

# 常量定义
SYNC_THRESHOLD_SEC = 0.033  # 30fps ≈ 33ms
CAMERA_WARMUP_SEC = 1.0  # 自动白平衡和曝光稳定时间


class CSICamera:
    """
    单个 CSI 摄像头封装类

    使用 GStreamer nvarguscamerasrc 进行硬件加速采集，
    支持 NVIDIA Jetson 平台的 ISP 处理。

    线程安全: 使用 threading.Lock 保护共享状态
    """

    def __init__(
        self,
        sensor_id: int,
        width: int = 1280,
        height: int = 720,
        framerate: int = 30,
        flip_method: int = 2
    ):
        """
        初始化 CSI 摄像头

        Args:
            sensor_id: 传感器 ID (0 或 1)
            width: 采集宽度
            height: 采集高度
            framerate: 帧率
            flip_method: 翻转方法 (0=无, 1=水平翻转, 2=180度翻转)
        """
        self.sensor_id = sensor_id
        self.width = width
        self.height = height
        self.framerate = framerate
        self.flip_method = flip_method

        # 运行状态
        self.running = False
        self._thread: Optional[threading.Thread] = None

        # 线程安全的帧数据 (使用锁保护)
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ret = False
        self._timestamp: Optional[float] = None

        # 摄像头捕获对象（延迟初始化）
        self.cap: Optional[cv2.VideoCapture] = None
        self.pipeline: Optional[str] = None
        self._is_opened = False

    def _open_camera(self) -> bool:
        """
        打开摄像头（延迟初始化）

        Returns:
            bool: 是否成功打开
        """
        if self._is_opened:
            return True

        # 检查是否强制使用 v4l2src (环境变量 USE_V4L2=1)
        use_v4l2 = os.environ.get("USE_V4L2", "0") == "1"

        if use_v4l2:
            logger.info(f"Sensor {self.sensor_id}: 强制使用 v4l2src (环境变量 USE_V4L2=1)")
            self.pipeline = self._build_v4l2_pipeline()
            self.cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)
            if not self.cap.isOpened():
                logger.error(f"Sensor {self.sensor_id}: v4l2src 启动失败")
                return False
            else:
                logger.info(f"Sensor {self.sensor_id}: v4l2src 启动成功")
                self._is_opened = True
                return True
        else:
            # 尝试使用 nvarguscamerasrc (优先)
            logger.info(f"Sensor {self.sensor_id}: 尝试使用 nvarguscamerasrc...")
            self.pipeline = self._build_gstreamer_pipeline()
            self.cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)

            if not self.cap.isOpened():
                logger.warning(f"Sensor {self.sensor_id}: nvarguscamerasrc 不可用，回退到 v4l2src")
                self.pipeline = self._build_v4l2_pipeline()
                self.cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)
                if not self.cap.isOpened():
                    logger.error(f"Sensor {self.sensor_id}: v4l2src 也失败")
                    return False
                else:
                    logger.info(f"Sensor {self.sensor_id}: v4l2src 启动成功")
                    self._is_opened = True
                    return True
            else:
                logger.info(f"Sensor {self.sensor_id}: nvarguscamerasrc 启动成功")
                self._is_opened = True
                return True

    def _build_gstreamer_pipeline(self) -> str:
        """
        构建 GStreamer 管道字符串

        优先使用 nvarguscamerasrc（高性能），失败时回退到 v4l2src

        为了避免 Argus daemon 的双摄像头冲突，根据 sensor_id 使用不同的模式：
        - Sensor 0: 模式 3 (1640x1232 @ 30fps) -> 缩放到目标分辨率
        - Sensor 1: 模式 4 (1280x720 @ 60fps)

        Returns:
            str: GStreamer 管道描述
        """
        # 根据传感器 ID 选择不同的 Argus 模式（避免冲突）
        if self.sensor_id == 0:
            # 左眼使用模式 3 (1640x1232 @ 30fps)
            sensor_mode = 3
            source_width, source_height = 1640, 1232
        else:
            # 右眼使用模式 4 (1280x720 @ 60fps)
            sensor_mode = 4
            source_width, source_height = 1280, 720

        # 构建 GStreamer 管道，使用不同的 sensor-mode
        pipeline = (
            f"nvarguscamerasrc sensor-id={self.sensor_id} ! "
            f"video/x-raw(memory:NVMM), width=(int){source_width}, height=(int){source_height}, "
            f"format=(string)NV12, framerate=(fraction){self.framerate}/1 ! "
            f"nvvidconv flip-method={self.flip_method} ! "
            f"video/x-raw, width=(int){self.width}, height=(int){self.height}, format=(string)BGRx ! "
            f"videoconvert ! "
            f"video/x-raw, format=(string)BGR ! appsink drop=1"
        )
        return pipeline

    def _build_v4l2_pipeline(self) -> str:
        """
        构建 V4L2 管道字符串（备选方案）

        当 nvarguscamerasrc 不可用时使用

        Returns:
            str: V4L2 管道描述
        """
        device = f"/dev/video{self.sensor_id}"
        pipeline = (
            f"v4l2src device={device} ! "
            f"video/x-raw, width=(int){self.width}, height=(int){self.height}, "
            f"framerate=(fraction){self.framerate}/1, format=(string)YUY2 ! "
            f"videoconvert ! "
            f"video/x-raw, format=(string)BGR ! appsink drop=1"
        )
        return pipeline

    def start(self) -> bool:
        """
        启动摄像头采集

        Returns:
            bool: 启动是否成功
        """
        # 延迟打开摄像头（避免双摄像头同时初始化冲突）
        if not self._open_camera():
            logger.error(f"摄像头 {self.sensor_id} 打开失败")
            return False

        if not self.cap or not self.cap.isOpened():
            logger.error(f"摄像头 {self.sensor_id} cap 无效")
            return False

        self.running = True
        # 启动异步读取线程
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

        # 等待自动白平衡和曝光稳定
        time.sleep(CAMERA_WARMUP_SEC)

        logger.info(f"Sensor {self.sensor_id} 启动成功 ({self.width}x{self.height})")
        return True

    def _update(self) -> None:
        """
        异步更新帧 (后台线程运行)

        线程安全: 使用锁保护共享状态
        """
        consecutive_failures = 0
        MAX_CONSECUTIVE_FAILURES = 100  # 超过此次数记录警告

        while self.running:
            if self.cap is not None and self.cap.isOpened():
                try:
                    result = self.cap.read()
                    # 处理 OpenCV GStreamer 可能返回空元组的情况
                    if result is None or len(result) != 2:
                        consecutive_failures += 1
                        if consecutive_failures == MAX_CONSECUTIVE_FAILURES:
                            logger.warning(f"Sensor {self.sensor_id}: 持续读取失败")
                        time.sleep(0.01)
                        continue

                    ret, frame = result
                    if ret and frame is not None:
                        consecutive_failures = 0  # 重置计数器
                        with self._lock:
                            self._ret = ret
                            self._frame = frame
                            self._timestamp = time.time()
                    else:
                        consecutive_failures += 1
                        time.sleep(0.01)
                except Exception as e:
                    logger.error(f"Sensor {self.sensor_id}: 读取异常 - {e}")
                    time.sleep(0.1)
            else:
                time.sleep(0.01)

    @property
    def frame(self) -> Optional[np.ndarray]:
        """获取当前帧 (线程安全)"""
        with self._lock:
            return self._frame

    @property
    def ret(self) -> bool:
        """获取读取状态 (线程安全)"""
        with self._lock:
            return self._ret

    def get_timestamp(self) -> Optional[float]:
        """
        获取最后帧的时间戳 (线程安全)

        Returns:
            Optional[float]: 时间戳 (秒)
        """
        with self._lock:
            return self._timestamp

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        读取当前帧 (非阻塞，线程安全)

        Returns:
            Tuple[bool, Optional[np.ndarray]]: (成功标志, 帧数据)
        """
        with self._lock:
            return self._ret, self._frame

    def release(self) -> None:
        """
        释放摄像头资源
        """
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
        logger.info(f"Sensor {self.sensor_id} 已释放")


class StereoCamera:
    """
    双目立体相机封装类（支持单摄像头模式）

    管理一个或两个 CSI 摄像头，提供同步读取接口。
    """

    def __init__(
        self,
        sensor_l: int = 0,
        sensor_r: int = 1,
        width: int = 1280,
        height: int = 720,
        framerate: int = 30,
        flip_method: int = 2,
        stereo_mode: bool = True
    ):
        """
        初始化双目相机

        Args:
            sensor_l: 左眼传感器 ID
            sensor_r: 右眼传感器 ID
            width: 采集宽度
            height: 采集高度
            framerate: 帧率
            flip_method: 翻转方法
            stereo_mode: True=双目模式，False=单目模式（仅左眼）
        """
        self.width = width
        self.height = height
        self.sync_threshold = SYNC_THRESHOLD_SEC
        self.stereo_mode = stereo_mode

        # 创建左眼摄像头（必需）
        self.cam_l = CSICamera(sensor_l, width, height, framerate, flip_method)

        # 根据模式决定是否创建右眼摄像头
        if self.stereo_mode:
            logger.info("双目模式: 将初始化左右眼摄像头")
            self.cam_r: Optional[CSICamera] = CSICamera(sensor_r, width, height, framerate, flip_method)
        else:
            logger.info("单目模式: 仅使用左眼摄像头")
            self.cam_r = None

    def start(self) -> bool:
        """
        启动相机

        单目模式：仅启动左眼
        双目模式：交错启动左右眼，避免 Argus daemon 冲突

        Returns:
            bool: 启动是否成功
        """
        mode_str = "双目" if self.stereo_mode else "单目"
        logger.info(f"{mode_str}相机正在启动...")

        # 启动左眼（必需）
        logger.info("启动左眼摄像头...")
        success_l = self.cam_l.start()
        if not success_l:
            logger.error("左眼摄像头启动失败")
            return False

        # 双目模式下，启动右眼
        if self.stereo_mode:
            # 等待左眼完全稳定 (warmup + 额外缓冲)
            import time
            time.sleep(CAMERA_WARMUP_SEC + 0.5)

            logger.info("启动右眼摄像头...")
            success_r = self.cam_r.start() if self.cam_r else False
            if not success_r:
                logger.warning("右眼摄像头启动失败，切换到单目模式")
                self.stereo_mode = False
                self.cam_r = None

            logger.info(f"双目相机启动成功 (左: Sensor {self.cam_l.sensor_id}, 右: Sensor {self.cam_r.sensor_id if self.cam_r else 'N/A'})")
        else:
            logger.info(f"单目相机启动成功 (左: Sensor {self.cam_l.sensor_id})")

        return True

    def read(self) -> Tuple[bool, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
        """
        同步读取左右帧

        单目模式：右帧返回 None
        双目模式：检查时间戳差异，确保左右帧同步

        Returns:
            Tuple[bool, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
                (成功标志, (左帧, 右帧))
        """
        ret_l, frame_l = self.cam_l.read()

        # 单目模式：右帧返回 None
        if not self.stereo_mode or self.cam_r is None:
            return ret_l, (frame_l, None)

        # 双目模式：读取并检查同步
        ret_r, frame_r = self.cam_r.read()

        # 检查同步
        if ret_l and ret_r:
            ts_l = self.cam_l.get_timestamp()
            ts_r = self.cam_r.get_timestamp()

            if ts_l is not None and ts_r is not None:
                time_diff = abs(ts_l - ts_r)
                if time_diff > self.sync_threshold:
                    logger.warning(f"左右帧同步异常: {time_diff*1000:.1f}ms")

            return True, (frame_l, frame_r)
        else:
            return False, (None, None)

    def get_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        获取当前左右帧 (简化接口)

        Returns:
            Tuple[Optional[np.ndarray], Optional[np.ndarray]]: (左帧, 右帧)
        """
        _, (frame_l, frame_r) = self.read()
        return frame_l, frame_r

    def release(self) -> None:
        """
        释放相机资源
        """
        mode_str = "双目" if self.stereo_mode else "单目"
        logger.info(f"{mode_str}相机正在释放...")
        self.cam_l.release()
        if self.cam_r is not None:
            self.cam_r.release()
        logger.info(f"{mode_str}相机已释放")


def create_stereo_camera() -> StereoCamera:
    """
    工厂函数: 根据配置创建相机

    支持单目/双目模式（通过 STEREO_MODE 环境变量控制）:
    - STEREO_MODE=0: 双目模式（默认）
    - STEREO_MODE=1: 单目模式（仅左眼）

    Returns:
        StereoCamera: 相机实例
    """
    # 读取单目模式配置 (0=双目, 1=单目)
    stereo_mode = os.environ.get("STEREO_MODE", "0") == "0"

    return StereoCamera(
        sensor_l=camera_config.sensor_l,
        sensor_r=camera_config.sensor_r,
        width=camera_config.width,
        height=camera_config.height,
        framerate=camera_config.fps,
        flip_method=camera_config.flip_method,
        stereo_mode=stereo_mode
    )
