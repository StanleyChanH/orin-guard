"""
Orin-Guard 安防系统 - 主程序

本模块实现完整的安防监控流程：
1. 相机采集（单目模式）
2. 人脸检测与识别
3. 报警判断与推送
4. Web 监控界面

注册说明:
- 发送 USR1 信号触发注册: kill -USR1 <pid>
- 或使用 register-face.sh 脚本

环境变量:
- STEREO_MODE=1: 单目模式（仅左眼摄像头）
- HEADLESS=1: 无头模式（不显示窗口，适用于服务器/容器）
- ENABLE_WEB=1: 启用 Web 监控界面
"""

import asyncio
import cv2
import logging
import os
import signal
import threading
import time
import traceback
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional, List

from src.config import (
    camera, face, alert, feishu, performance,
    validate_config
)
from src.camera import create_stereo_camera
from src.depth import create_stereo_depth
from src.face import create_face_recognizer, FaceResult
from src.notifier import create_feishu_notifier

logger = logging.getLogger(__name__)

# 常量定义
ALERT_DISPLAY_DURATION_SEC = 5  # 报警显示持续时间
STATUS_BAR_HEIGHT = 80  # 状态栏高度
MASTER_FACE_NAME = "Master"  # 默认注册的人脸名称

# 检查是否为无头模式
HEADLESS = os.environ.get("HEADLESS", "0") == "1"

# 检查是否启用 Web 界面
ENABLE_WEB = os.environ.get("ENABLE_WEB", "1") == "1"


class OrinGuardApp:
    """Orin-Guard 主应用程序"""

    def __init__(self):
        """初始化应用程序"""
        # 初始化组件
        self.stereo_camera = None
        self.depth_processor = None
        self.face_recognizer = None
        self.feishu_notifier = None

        # 报警状态
        self.last_alert_time = 0
        self.alert_cooldown = alert.cooldown_sec
        self.alert_count = 0  # 报警次数统计

        # 帧计数
        self.frame_count = 0
        self.fps = 0
        self.last_fps_time = time.time()

        # 运行状态
        self.running = False

        # 注册请求标志（通过信号触发）
        self.register_requested = False

        # Web 服务器相关
        self.web_server = None
        self.current_frame = None
        self.current_face_results = []
        self.frame_lock = threading.Lock()

    def get_current_frame(self):
        """获取当前帧（线程安全）"""
        with self.frame_lock:
            return self.current_frame

    def get_current_face_results(self):
        """获取当前人脸识别结果（线程安全）"""
        with self.frame_lock:
            return self.current_face_results

    def get_fps(self):
        """获取当前 FPS"""
        return self.fps

    def get_alert_count(self):
        """获取报警次数（线程安全）"""
        with self.frame_lock:
            return self.alert_count

    def _signal_handler(self, signum, frame) -> None:
        """信号处理器：触发注册"""
        logger.info("收到注册信号（USR1）")
        self.register_requested = True

    def initialize(self) -> bool:
        """
        初始化所有组件

        Returns:
            bool: 初始化是否成功
        """
        logger.info("=" * 50)
        logger.info("Orin-Guard 双目立体安防系统")
        logger.info("=" * 50)

        # 验证配置
        if not validate_config():
            return False

        logger.info("正在启动组件...")

        # 创建双目相机
        logger.info("[1/4] 初始化双目相机...")
        self.stereo_camera = create_stereo_camera()
        if not self.stereo_camera.start():
            logger.error("相机启动失败")
            return False

        # 创建深度处理器
        logger.info("[2/4] 初始化深度处理器...")
        self.depth_processor = create_stereo_depth()

        # 创建人脸识别器
        logger.info("[3/4] 初始化人脸识别器...")
        self.face_recognizer = create_face_recognizer()

        # 创建飞书通知器
        logger.info("[4/4] 初始化飞书通知器...")
        self.feishu_notifier = create_feishu_notifier()
        if self.feishu_notifier is None:
            logger.info("飞书通知未配置")

        logger.info("所有组件初始化完成")
        logger.info(f"已注册人脸: {self.face_recognizer.get_known_names()}")
        logger.info(f"安全距离: {alert.safe_distance_cm}cm")
        logger.info(f"报警冷却: {self.alert_cooldown}秒")

        # 注册信号处理器（通过 kill -USR1 触发注册）
        signal.signal(signal.SIGUSR1, self._signal_handler)
        logger.info("注册信号处理器已设置 (使用: kill -USR1 $(pgrep -f 'python3 src/main.py'))")

        return True

    def _check_alert(self, face_name: str, distance_cm: float = None) -> bool:
        """
        检查是否需要报警

        Args:
            face_name: 人脸名称
            distance_cm: 距离 (厘米)，单目模式下为 None

        Returns:
            bool: 是否需要报警
        """
        # 检查是否为陌生人
        if face_name != "Unknown":
            return False

        # 单目模式：没有距离数据，直接报警陌生人
        if distance_cm is None:
            current_time = time.time()
            if current_time - self.last_alert_time < self.alert_cooldown:
                return False
            return True

        # 双目模式：检查距离是否小于安全距离
        if distance_cm >= alert.safe_distance_cm:
            return False

        # 检查冷却时间
        current_time = time.time()
        if current_time - self.last_alert_time < self.alert_cooldown:
            return False

        return True

    def _trigger_alert(
        self,
        frame: np.ndarray,
        distance_cm: float,
        bbox: tuple
    ) -> bool:
        """
        触发报警

        Args:
            frame: 当前帧
            distance_cm: 距离 (厘米)，单目模式下为 None
            bbox: 人脸边界框

        Returns:
            bool: 报警是否成功
        """
        # 增加报警计数
        with self.frame_lock:
            self.alert_count += 1

        current_time = time.time()
        self.last_alert_time = current_time

        # 生成报警文件名
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        alert_filename = f"alert_{timestamp_str}.jpg"
        alert_path = Path(alert.alerts_dir) / alert_filename

        # 保存报警图片
        alert_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(alert_path), frame)

        # 记录日志（支持单目模式）
        if distance_cm is not None:
            logger.warning(f"陌生人检测! 距离: {distance_cm:.1f}cm")
        else:
            logger.warning("陌生人检测! (单目模式)")

        logger.info(f"报警图片: {alert_path}")

        # 发送飞书通知
        if self.feishu_notifier is not None:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if self.feishu_notifier.send_alert(
                str(alert_path),
                distance_cm,
                timestamp
            ):
                logger.info("飞书通知已发送")
            else:
                logger.warning("飞书通知发送失败")

        return True

    def _register_face(self, frame: np.ndarray) -> bool:
        """
        注册当前帧的人脸

        Args:
            frame: 当前帧

        Returns:
            bool: 注册是否成功
        """
        logger.info("正在注册人脸...")

        # 检测人脸
        faces = self.face_recognizer.detect(frame)

        if len(faces) == 0:
            logger.warning("未检测到人脸")
            return False

        if len(faces) > 1:
            logger.warning(f"检测到 {len(faces)} 张人脸，请保持单人")
            return False

        # 注册为 "Master"
        name = MASTER_FACE_NAME
        if self.face_recognizer.register(frame, name):
            logger.info(f"注册成功: {name}")
            return True
        else:
            logger.error("注册失败")
            return False

    def _process_frame(self, frame_l: np.ndarray, frame_r: np.ndarray) -> None:
        """
        处理单帧图像

        Args:
            frame_l: 左眼图像
            frame_r: 右眼图像
        """
        # 跳帧检测 (性能优化)
        should_detect = (
            self.frame_count % (performance.detection_skip_frames + 1) == 0
        )

        if not should_detect:
            return

        # 人脸识别 (仅左眼)
        faces: List[FaceResult] = self.face_recognizer.recognize(frame_l)

        # 输出检测日志（每10帧输出一次，避免刷屏）
        if self.frame_count % 10 == 0:
            if len(faces) > 0:
                names = [f.name for f in faces]
                logger.info(f"检测到 {len(faces)} 个人脸: {names}")
            else:
                logger.debug("未检测到人脸")

        # 处理每个检测到的人脸
        for face_result in faces:
            bbox = face_result.bbox

            # 计算距离
            distance_cm = None
            if performance.enable_roi_optimization:
                # ROI-based 距离计算
                distance_cm = self.depth_processor.get_distance_at_box(
                    frame_l, frame_r, bbox
                )
            else:
                # 使用边界框中心点
                x1, y1, x2, y2 = bbox
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                distance_cm = self.depth_processor.get_distance_at_point(
                    frame_l, frame_r, cx, cy
                )

            # 更新人脸结果
            face_result.distance_cm = distance_cm

            # 检查报警（单目和双目模式都支持）
            if self._check_alert(face_result.name, distance_cm):
                self._trigger_alert(frame_l, distance_cm, bbox)

        # 标注人脸
        annotated = self.face_recognizer.annotate_faces(frame_l, faces)

        # 标注距离
        for face_result in faces:
            if face_result.distance_cm is not None:
                annotated = self.depth_processor.annotate_distance(
                    annotated,
                    face_result.bbox,
                    face_result.distance_cm,
                    face_result.name
                )

        # 绘制系统状态 (返回新帧)
        annotated = self._draw_status(annotated)

        # 更新当前帧和人脸结果（用于 Web 服务器）
        with self.frame_lock:
            self.current_frame = annotated
            self.current_face_results = faces

        # 显示画面（仅在非无头模式下）
        if not HEADLESS:
            cv2.imshow("Orin-Guard - Left Camera", annotated)

    def _draw_status(self, frame: np.ndarray) -> np.ndarray:
        """
        在帧上绘制系统状态（仅在非 Web 模式下绘制完整状态栏）

        Args:
            frame: 输入帧

        Returns:
            np.ndarray: 绘制后的新帧 (不可变原则)
        """
        h, w = frame.shape[:2]

        # 创建副本 (遵循不可变原则)
        result = frame.copy()

        # Web 模式：只绘制报警状态，不绘制状态栏
        if ENABLE_WEB:
            # 报警状态
            if time.time() - self.last_alert_time < ALERT_DISPLAY_DURATION_SEC:
                cv2.putText(
                    result, "ALERT!", (w // 2 - 80, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3
                )
            return result

        # 非 Web 模式：绘制完整状态栏
        # 背景半透明
        overlay = result.copy()
        cv2.rectangle(overlay, (0, 0), (w, STATUS_BAR_HEIGHT), (0, 0, 0), -1)
        result = cv2.addWeighted(overlay, 0.5, result, 0.5, 0)

        # 状态信息
        status_lines = [
            f"Orin-Guard | FPS: {self.fps:.1f}",
            f"安全距离: {alert.safe_distance_cm}cm | 冷却: {self.alert_cooldown}s",
            f"已注册: {len(self.face_recognizer.get_known_names())} 人",
        ]

        for i, line in enumerate(status_lines):
            cv2.putText(
                result, line, (10, 25 + i * 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )

        # 报警状态
        if time.time() - self.last_alert_time < ALERT_DISPLAY_DURATION_SEC:
            cv2.putText(
                result, "ALERT!", (w // 2 - 80, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3
            )

        return result

    def _start_web_server(self):
        """启动 Web 服务器（在单独的线程中）"""
        try:
            from src.web_server import set_providers, start_web_server

            # 设置数据提供者
            set_providers(self, self)

            # 在单独的线程中启动 Web 服务器
            web_thread = threading.Thread(
                target=start_web_server,
                kwargs={"host": "0.0.0.0", "port": 8000},
                daemon=True
            )
            web_thread.start()
            logger.info("Web 服务器已启动: http://0.0.0.0:8000")
        except ImportError as e:
            logger.warning(f"无法启动 Web 服务器: {e}")
        except Exception as e:
            logger.error(f"启动 Web 服务器失败: {e}")

    def run(self) -> None:
        """主循环"""
        self.running = True

        logger.info("按 'q' 退出，按 'r' 注册人脸")

        # 启动 Web 服务器（如果启用）
        if ENABLE_WEB:
            self._start_web_server()

        try:
            while self.running:
                # 读取帧（单目模式时 frame_r 为 None）
                ret, (frame_l, frame_r) = self.stereo_camera.read()

                # 只检查左帧，单目模式下右帧为 None 是正常的
                if not ret or frame_l is None:
                    logger.warning("读取帧失败")
                    time.sleep(0.1)
                    continue

                # 处理帧
                self._process_frame(frame_l, frame_r)

                # 更新 FPS
                self.frame_count += 1
                current_time = time.time()
                if current_time - self.last_fps_time >= 1.0:
                    self.fps = self.frame_count / (current_time - self.last_fps_time)
                    self.frame_count = 0
                    self.last_fps_time = current_time
                    # 定期输出状态日志（每秒一次）
                    logger.info(f"系统运行中 | FPS: {self.fps:.1f} | 已注册: {len(self.face_recognizer.get_known_names())} 人")

                # 检查注册请求（通过信号触发）
                if self.register_requested:
                    logger.info("处理注册请求...")
                    self._register_face(frame_l)
                    self.register_requested = False

        except KeyboardInterrupt:
            logger.info("用户中断")

        finally:
            self.cleanup()

    def cleanup(self) -> None:
        """清理资源"""
        logger.info("正在释放资源...")

        self.running = False

        if self.stereo_camera:
            self.stereo_camera.release()

        # 仅在非无头模式下销毁 OpenCV 窗口
        if not HEADLESS:
            cv2.destroyAllWindows()

        logger.info("资源已释放")


def main() -> int:
    """主函数"""
    app = OrinGuardApp()

    if not app.initialize():
        logger.error("初始化失败")
        return 1

    try:
        app.run()
    except Exception as e:
        logger.error(f"运行时异常: {e}")
        logger.error(f"堆栈信息:\n{traceback.format_exc()}")
        return 1

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
