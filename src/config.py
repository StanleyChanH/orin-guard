"""
Orin-Guard 安防系统 - 全局配置管理模块

本模块负责加载和管理所有系统配置参数，包括：
- 摄像头配置（支持单目/双目模式）
- 深度感知配置（仅双目模式使用）
- 人脸识别配置
- 报警配置
- 飞书通知配置
- Logging 日志系统
"""

import os
import logging
from dataclasses import dataclass
from typing import Tuple, Optional
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()


def setup_logging(level: str = "INFO", log_dir: Optional[str] = None) -> None:
    """
    配置应用日志系统

    Args:
        level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: 日志文件目录 (None 表示不写文件)
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    format_str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

    handlers: list[logging.Handler] = [logging.StreamHandler()]

    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path / 'orin_guard.log'))

    logging.basicConfig(
        level=log_level,
        format=format_str,
        handlers=handlers
    )


@dataclass(frozen=True)
class CameraConfig:
    """摄像头配置"""
    sensor_l: int = int(os.getenv("SENSOR_L", "0"))
    sensor_r: int = int(os.getenv("SENSOR_R", "1"))
    width: int = int(os.getenv("CAMERA_WIDTH", "1280"))
    height: int = int(os.getenv("CAMERA_HEIGHT", "720"))
    fps: int = int(os.getenv("CAMERA_FPS", "30"))
    flip_method: int = int(os.getenv("FLIP_METHOD", "2"))


@dataclass(frozen=True)
class DepthConfig:
    """深度感知配置"""
    baseline_cm: float = float(os.getenv("BASELINE_CM", "6.0"))
    focal_length: float = float(os.getenv("FOCAL_LENGTH", "600.0"))
    num_disparities: int = int(os.getenv("NUM_DISPARITIES", "96"))
    block_size: int = int(os.getenv("BLOCK_SIZE", "11"))
    min_disparity: float = float(os.getenv("MIN_DISPARITY", "2.0"))

    # 视差范围必须是 16 的倍数
    def __post_init__(self):
        # 确保是有效的块大小 (奇数)
        if self.block_size % 2 == 0:
            raise ValueError(f"BLOCK_SIZE 必须是奇数，当前值: {self.block_size}")
        # 确保视差范围是 16 的倍数
        if self.num_disparities % 16 != 0:
            raise ValueError(f"NUM_DISPARITIES 必须是 16 的倍数，当前值: {self.num_disparities}")


@dataclass(frozen=True)
class FaceConfig:
    """人脸识别配置"""
    # MTCNN 阈值 [PNet, RNet, ONet]
    mtcnn_thresholds: Tuple[float, float, float] = tuple(
        float(x) for x in os.getenv("MTCNN_THRESHOLDS", "0.6,0.7,0.7").split(",")
    )
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.4"))
    face_confidence: float = float(os.getenv("FACE_CONFIDENCE", "0.7"))
    device: str = os.getenv("DEVICE", "cuda:0")
    faces_dir: str = os.getenv("FACES_DIR", "/app/data/faces")


@dataclass(frozen=True)
class AlertConfig:
    """报警配置"""
    safe_distance_cm: float = float(os.getenv("SAFE_DISTANCE_CM", "100.0"))
    cooldown_sec: int = int(os.getenv("ALERT_COOLDOWN_SEC", "30"))
    alerts_dir: str = os.getenv("ALERTS_DIR", "/app/data/alerts")
    log_dir: str = os.getenv("LOG_DIR", "/app/logs")


@dataclass(frozen=True)
class FeishuConfig:
    """飞书通知配置"""
    app_id: str = os.getenv("FEISHU_APP_ID", "")
    app_secret: str = os.getenv("FEISHU_APP_SECRET", "")
    user_id: str = os.getenv("FEISHU_USER_ID", "")

    # API 端点
    auth_url: str = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"
    image_upload_url: str = "https://open.feishu.cn/open-apis/im/v1/images"
    message_send_url: str = "https://open.feishu.cn/open-apis/im/v1/messages"

    def __post_init__(self):
        # 检查必要的配置是否存在
        if not self.app_id or not self.app_secret:
            import warnings
            warnings.warn("FEISHU_APP_ID 或 FEISHU_APP_SECRET 未配置，飞书通知功能将不可用")


@dataclass(frozen=True)
class PerformanceConfig:
    """性能优化配置"""
    detection_skip_frames: int = int(os.getenv("DETECTION_SKIP_FRAMES", "0"))
    enable_roi_optimization: bool = os.getenv("ENABLE_ROI_OPTIMIZATION", "true").lower() == "true"
    save_debug_images: bool = os.getenv("SAVE_DEBUG_IMAGES", "false").lower() == "true"

    def __post_init__(self):
        # 验证跳帧数不能为负
        if self.detection_skip_frames < 0:
            raise ValueError(f"DETECTION_SKIP_FRAMES 不能为负数: {self.detection_skip_frames}")


# 全局配置实例
camera = CameraConfig()
depth = DepthConfig()
face = FaceConfig()
alert = AlertConfig()
feishu = FeishuConfig()
performance = PerformanceConfig()


# 验证配置完整性
def validate_config() -> bool:
    """
    验证配置是否完整有效

    Returns:
        bool: 配置是否有效
    """
    logger = logging.getLogger(__name__)

    try:
        # 验证深度配置
        _ = DepthConfig()

        # 验证性能配置
        _ = PerformanceConfig()

        # 验证必要的目录是否存在
        os.makedirs(face.faces_dir, exist_ok=True)
        os.makedirs(alert.alerts_dir, exist_ok=True)
        os.makedirs(alert.log_dir, exist_ok=True)

        # 配置日志系统
        setup_logging(log_dir=alert.log_dir)

        logger.info(f"摄像头: {camera.width}x{camera.height} @ {camera.fps}fps")
        logger.info(f"深度: 基线={depth.baseline_cm}cm, 焦距={depth.focal_length}px")
        logger.info(f"报警: 安全距离={alert.safe_distance_cm}cm, 冷却={alert.cooldown_sec}s")
        logger.info(f"设备: {face.device}")
        logger.info(f"已注册人脸: {len(list(Path(face.faces_dir).glob('*.pkl')))}")

        # 飞书配置警告
        if not feishu.app_id or not feishu.app_secret:
            logger.warning("飞书配置未完成，通知功能将不可用")

        return True

    except ValueError as e:
        logger.error(f"配置验证失败: {e}")
        return False


if __name__ == "__main__":
    # 配置验证测试
    setup_logging()
    if validate_config():
        logging.info("所有配置项验证通过")
    else:
        logging.error("配置验证失败，请检查 .env 文件")
