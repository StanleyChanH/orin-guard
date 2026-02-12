"""
Orin-Guard 双目立体安防系统 - 飞书通知模块

本模块实现飞书 (Feishu/Lark) API 封装，包括：
- 获取 tenant_access_token
- 上传图片到飞书
- 发送富文本卡片消息
- 报警推送功能

飞书开放平台文档: https://open.feishu.cn/document/
"""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict

import requests
from requests.exceptions import RequestException, Timeout, ConnectionError
from requests_toolbelt.multipart.encoder import MultipartEncoder

from src.config import feishu as feishu_config, alert as alert_config

logger = logging.getLogger(__name__)

# 常量定义
TOKEN_EXPIRE_BUFFER_SEC = 300  # Token 提前过期时间 (5分钟)
DEFAULT_TIMEOUT_SEC = 10
UPLOAD_TIMEOUT_SEC = 30
MAX_DISTANCE_CM = 1000  # 最大有效距离 (10米)
DANGER_DISTANCE_CM = 60
WARNING_DISTANCE_CM = 90

# 允许的图片格式
VALID_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


class FeishuNotifier:
    """
    飞书通知器

    负责发送报警消息到飞书，包括图片上传和富文本卡片推送。
    """

    def __init__(
        self,
        app_id: str,
        app_secret: str,
        user_id: str
    ):
        """
        初始化飞书通知器

        Args:
            app_id: 飞书应用 ID
            app_secret: 飞书应用密钥
            user_id: 接收消息的用户 ID
        """
        self.app_id = app_id
        self.app_secret = app_secret
        self.user_id = user_id

        # Token 缓存
        self.tenant_access_token: Optional[str] = None
        self.token_expire_time: float = 0

        # API 端点
        self.auth_url = feishu_config.auth_url
        self.image_upload_url = feishu_config.image_upload_url
        self.message_send_url = feishu_config.message_send_url

        # 验证配置
        if not self.app_id or not self.app_secret:
            logger.warning("飞书配置不完整，通知功能将不可用")
            logger.info("请在 .env 文件中设置 FEISHU_APP_ID 和 FEISHU_APP_SECRET")

    def _validate_image_path(self, image_path: str) -> bool:
        """
        验证图片路径是否有效且安全

        Args:
            image_path: 图片路径

        Returns:
            bool: 路径是否有效
        """
        # 检查文件是否存在
        if not os.path.exists(image_path):
            logger.error(f"图片文件不存在: {image_path}")
            return False

        # 验证路径在允许的目录内 (防止路径遍历攻击)
        image_path_obj = Path(image_path).resolve()
        allowed_dir = Path(alert_config.alerts_dir).resolve()

        try:
            image_path_obj.relative_to(allowed_dir)
        except ValueError:
            logger.error(f"路径遍历尝试: {image_path}")
            return False

        # 验证文件扩展名
        if image_path_obj.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
            logger.error(f"无效的图片格式: {image_path_obj.suffix}")
            return False

        return True

    def _validate_distance(self, distance_cm: float) -> bool:
        """
        验证距离值是否在合理范围内

        Args:
            distance_cm: 距离值 (厘米)

        Returns:
            bool: 距离是否有效
        """
        if not isinstance(distance_cm, (int, float)):
            logger.error(f"距离类型错误: {type(distance_cm)}")
            return False

        if not 0 < distance_cm < MAX_DISTANCE_CM:
            logger.error(f"距离值超出范围: {distance_cm}cm")
            return False

        return True

    def _refresh_token(self) -> bool:
        """
        刷新 tenant_access_token

        Token 有效期为 2 小时，这里实现自动刷新机制。

        Returns:
            bool: 刷新是否成功
        """
        # 检查是否需要刷新
        current_time = time.time()
        if self.tenant_access_token and current_time < self.token_expire_time:
            return True

        # 请求新 token
        payload = {
            "app_id": self.app_id,
            "app_secret": self.app_secret
        }

        try:
            response = requests.post(
                self.auth_url,
                json=payload,
                timeout=DEFAULT_TIMEOUT_SEC
            )
            response.raise_for_status()

            data = response.json()

            if data.get("code") != 0:
                logger.error(f"获取飞书 token 失败: {data.get('msg')}")
                return False

            self.tenant_access_token = data.get("tenant_access_token")
            expire = data.get("expire", 7200)

            # 提前过期
            self.token_expire_time = current_time + expire - TOKEN_EXPIRE_BUFFER_SEC

            logger.info("Token 刷新成功")
            return True

        except Timeout:
            logger.error("飞书认证超时")
            return False
        except ConnectionError:
            logger.error("飞书认证网络连接失败")
            return False
        except RequestException as e:
            logger.error(f"飞书认证网络错误: {e}")
            return False
        except (ValueError, KeyError) as e:
            logger.error(f"飞书响应解析失败: {e}")
            return False

    def _upload_image(self, image_path: str) -> Optional[str]:
        """
        上传图片到飞书

        Args:
            image_path: 本地图片路径

        Returns:
            Optional[str]: image_key，失败返回 None
        """
        # 验证路径
        if not self._validate_image_path(image_path):
            return None

        # 读取图片
        try:
            with open(image_path, 'rb') as image_file:
                image_bytes = image_file.read()

                # 使用 MultipartEncoder 构建符合飞书 API 要求的请求体
                multipart_data = MultipartEncoder(
                    fields={
                        'image_type': 'message',
                        'image': ('image.jpg', image_bytes, 'image/jpeg')
                    }
                )

                # 请求头
                headers = {
                    "Authorization": f"Bearer {self.tenant_access_token}",
                    "Content-Type": multipart_data.content_type
                }

                response = requests.post(
                    self.image_upload_url,
                    headers=headers,
                    data=multipart_data,
                    timeout=UPLOAD_TIMEOUT_SEC
                )

                # 记录响应
                logger.info(f"飞书上传响应状态: {response.status_code}")

                # 检查 HTTP 状态码
                if response.status_code != 200:
                    logger.error(f"飞书 API 错误响应: {response.text}")
                    return None

                result = response.json()

                # 检查业务状态码
                if result.get("code") != 0:
                    logger.error(f"上传图片失败: {result.get('msg')}")
                    return None

                image_key = result.get("data", {}).get("image_key")
                logger.info(f"图片上传成功: {image_key}")
                return image_key

        except Timeout:
            logger.error("上传图片超时")
            return None
        except ConnectionError:
            logger.error("上传图片网络连接失败")
            return None
        except RequestException as e:
            logger.error(f"上传图片异常: {e}")
            return None
        except IOError as e:
            logger.error(f"读取图片失败: {e}")
            return None

    def _send_card(self, card: Dict) -> bool:
        """
        发送富文本卡片消息

        Args:
            card: 卡片内容字典

        Returns:
            bool: 发送是否成功
        """
        headers = {
            "Authorization": f"Bearer {self.tenant_access_token}",
            "Content-Type": "application/json"
        }

        # content 必须是 JSON 字符串
        payload = {
            "receive_id": self.user_id,
            "msg_type": "interactive",
            "content": json.dumps(card)
        }

        # receive_id_type 作为 URL 查询参数
        params = {
            "receive_id_type": "open_id"
        }

        try:
            response = requests.post(
                self.message_send_url,
                headers=headers,
                params=params,
                json=payload,
                timeout=DEFAULT_TIMEOUT_SEC
            )

            logger.info(f"飞书消息响应状态: {response.status_code}")

            if response.status_code != 200:
                logger.error(f"飞书消息 API 错误响应: {response.text}")
                return False

            data = response.json()

            if data.get("code") != 0:
                logger.error(f"发送消息失败: {data.get('msg')}")
                return False

            logger.info("消息发送成功")
            return True

        except Timeout:
            logger.error("发送消息超时")
            return False
        except ConnectionError:
            logger.error("发送消息网络连接失败")
            return False
        except RequestException as e:
            logger.error(f"发送消息异常: {e}")
            return False

    def send_alert(
        self,
        image_path: str,
        distance_cm: float,
        timestamp: Optional[str] = None
    ) -> bool:
        """
        发送报警消息（支持单目模式）

        Args:
            image_path: 报警图片路径
            distance_cm: 距离 (厘米)，单目模式下为 None
            timestamp: 时间戳 (可选)

        Returns:
            bool: 发送是否成功
        """
        # 检查配置
        if not self.app_id or not self.app_secret or not self.user_id:
            logger.info("飞书未配置，跳过通知")
            return False

        # 验证输入
        if not self._validate_image_path(image_path):
            return False

        # 单目模式：跳过距离验证
        if distance_cm is not None:
            if not self._validate_distance(distance_cm):
                return False

        # 刷新 token
        if not self._refresh_token():
            return False

        # 上传图片
        image_key = self._upload_image(image_path)
        if image_key is None:
            return False

        # 格式化时间
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 确定状态文本（单目模式使用默认值）
        if distance_cm is None:
            status_text = "检测到陌生人"
            distance_text = "单目模式（无距离数据）"
        elif distance_cm < DANGER_DISTANCE_CM:
            status_text = "危险"
            distance_text = f"{distance_cm:.1f} cm"
        elif distance_cm < WARNING_DISTANCE_CM:
            status_text = "警告"
            distance_text = f"{distance_cm:.1f} cm"
        else:
            status_text = "注意"
            distance_text = f"{distance_cm:.1f} cm"

        # 构建卡片
        card = {
            "config": {
                "wide_screen_mode": True
            },
            "header": {
                "title": {
                    "tag": "plain_text",
                    "content": "安防报警 - 陌生人检测"
                },
                "template": "red"
            },
            "elements": [
                {
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": f"**检测时间**: {timestamp}"
                    }
                },
                {
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": f"**距离**: {distance_text}"
                    }
                },
                {
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": f"**状态**: {status_text}"
                    }
                },
                {
                    "tag": "hr"
                },
                {
                    "tag": "img",
                    "img_key": image_key,
                    "alt": {
                        "tag": "plain_text",
                        "content": "现场抓拍"
                    }
                },
                {
                    "tag": "div",
                    "text": {
                        "tag": "plain_text",
                        "content": "Orin-Guard 安防系统",
                        "style": "gray"
                    }
                }
            ]
        }

        # 发送卡片
        return self._send_card(card)

    def send_test_message(self) -> bool:
        """
        发送测试消息

        Returns:
            bool: 发送是否成功
        """
        # 检查配置
        if not self.app_id or not self.app_secret or not self.user_id:
            logger.info("飞书未配置，跳过测试")
            return False

        # 刷新 token
        if not self._refresh_token():
            return False

        # 构建测试卡片
        card = {
            "config": {
                "wide_screen_mode": True
            },
            "header": {
                "title": {
                    "tag": "plain_text",
                    "content": "飞书通知测试"
                },
                "template": "green"
            },
            "elements": [
                {
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": f"**时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                    }
                },
                {
                    "tag": "div",
                    "text": {
                        "tag": "plain_text",
                        "content": "Orin-Guard 双目立体安防系统已就绪",
                        "style": "gray"
                    }
                }
            ]
        }

        # 发送卡片
        return self._send_card(card)


def create_feishu_notifier() -> Optional[FeishuNotifier]:
    """
    工厂函数: 根据配置创建飞书通知器

    Returns:
        Optional[FeishuNotifier]: 飞书通知器实例，配置不完整时返回 None
    """
    if not feishu_config.app_id or not feishu_config.app_secret:
        return None

    return FeishuNotifier(
        app_id=feishu_config.app_id,
        app_secret=feishu_config.app_secret,
        user_id=feishu_config.user_id
    )
