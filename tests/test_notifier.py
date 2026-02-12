"""
Orin-Guard 飞书通知模块单元测试
"""

import pytest
from unittest.mock import MagicMock, patch, mock_open
from pathlib import Path

from src.notifier import (
    FeishuNotifier,
    create_feishu_notifier,
    VALID_IMAGE_EXTENSIONS,
    MAX_DISTANCE_CM,
    DANGER_DISTANCE_CM,
    WARNING_DISTANCE_CM
)


@pytest.mark.unit
class TestFeishuNotifier:
    """飞书通知器测试"""

    def test_initialization(self):
        """测试初始化"""
        notifier = FeishuNotifier(
            app_id="test_app_id",
            app_secret="test_secret",
            user_id="test_user_id"
        )

        assert notifier.app_id == "test_app_id"
        assert notifier.app_secret == "test_secret"
        assert notifier.user_id == "test_user_id"
        assert notifier.tenant_access_token is None

    def test_initialization_empty_config(self, caplog):
        """测试空配置初始化"""
        notifier = FeishuNotifier(
            app_id="",
            app_secret="",
            user_id=""
        )

        # 不应抛出异常，但应有警告日志
        assert notifier.app_id == ""

    def test_validate_image_path_success(self, temp_dir):
        """测试图片路径验证成功"""
        notifier = FeishuNotifier("app", "secret", "user")

        # 创建测试图片文件
        test_image = temp_dir / "test_alerts" / "test.jpg"
        test_image.parent.mkdir(parents=True, exist_ok=True)
        test_image.write_bytes(b"fake image data")

        # 需要模拟 alert_config.alerts_dir
        with patch('src.notifier.alert_config') as mock_alert_config:
            mock_alert_config.alerts_dir = str(temp_dir / "test_alerts")

            result = notifier._validate_image_path(str(test_image))

        assert result is True

    def test_validate_image_path_not_exists(self):
        """测试图片路径验证 - 文件不存在"""
        notifier = FeishuNotifier("app", "secret", "user")

        result = notifier._validate_image_path("/nonexistent/file.jpg")

        assert result is False

    def test_validate_image_path_invalid_extension(self, temp_dir):
        """测试图片路径验证 - 无效扩展名"""
        notifier = FeishuNotifier("app", "secret", "user")

        # 创建非图片文件
        test_file = temp_dir / "test_alerts" / "test.txt"
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text("not an image")

        with patch('src.notifier.alert_config') as mock_alert_config:
            mock_alert_config.alerts_dir = str(temp_dir / "test_alerts")

            result = notifier._validate_image_path(str(test_file))

        assert result is False

    def test_validate_distance_valid(self):
        """测试距离验证 - 有效值"""
        notifier = FeishuNotifier("app", "secret", "user")

        assert notifier._validate_distance(50.0) is True
        assert notifier._validate_distance(100.0) is True
        assert notifier._validate_distance(500.0) is True

    def test_validate_distance_invalid_type(self):
        """测试距离验证 - 无效类型"""
        notifier = FeishuNotifier("app", "secret", "user")

        assert notifier._validate_distance("50") is False
        assert notifier._validate_distance(None) is False

    def test_validate_distance_out_of_range(self):
        """测试距离验证 - 超出范围"""
        notifier = FeishuNotifier("app", "secret", "user")

        assert notifier._validate_distance(0) is False
        assert notifier._validate_distance(-10) is False
        assert notifier._validate_distance(2000) is False

    @patch('src.notifier.requests.post')
    def test_refresh_token_success(self, mock_post):
        """测试 Token 刷新成功"""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "code": 0,
            "tenant_access_token": "test_token",
            "expire": 7200
        }
        mock_post.return_value = mock_response

        notifier = FeishuNotifier("app", "secret", "user")
        result = notifier._refresh_token()

        assert result is True
        assert notifier.tenant_access_token == "test_token"

    @patch('src.notifier.requests.post')
    def test_refresh_token_api_error(self, mock_post):
        """测试 Token 刷新 - API 错误"""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "code": -1,
            "msg": "Invalid app_id"
        }
        mock_post.return_value = mock_response

        notifier = FeishuNotifier("app", "secret", "user")
        result = notifier._refresh_token()

        assert result is False

    @patch('src.notifier.requests.post')
    def test_refresh_token_timeout(self, mock_post):
        """测试 Token 刷新 - 超时"""
        from requests.exceptions import Timeout
        mock_post.side_effect = Timeout()

        notifier = FeishuNotifier("app", "secret", "user")
        result = notifier._refresh_token()

        assert result is False

    @patch('builtins.open', mock_open(read_data=b"fake image"))
    @patch('src.notifier.requests.post')
    def test_upload_image_success(self, mock_post, mock_file):
        """测试图片上传成功"""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "code": 0,
            "data": {"image_key": "test_img_key"}
        }
        mock_post.return_value = mock_response

        notifier = FeishuNotifier("app", "secret", "user")
        notifier.tenant_access_token = "test_token"

        with patch('src.notifier.alert_config') as mock_alert_config:
            mock_alert_config.alerts_dir = "/app/data/alerts"

            with patch('pathlib.Path.resolve') as mock_resolve:
                mock_path = MagicMock()
                mock_path.exists.return_value = True
                mock_path.suffix = ".jpg"
                mock_path.resolve.return_value = mock_path
                mock_path.relative_to.return_value = MagicMock()

                result = notifier._upload_image("/app/data/alerts/test.jpg")

        assert result == "test_img_key"

    def test_send_alert_no_config(self):
        """测试发送报警 - 无配置"""
        notifier = FeishuNotifier("", "", "")

        result = notifier.send_alert("/path/to/image.jpg", 50.0)

        assert result is False

    @patch('src.notifier.Path')
    def test_send_alert_invalid_distance(self, mock_path):
        """测试发送报警 - 无效距离"""
        notifier = FeishuNotifier("app", "secret", "user")
        mock_path_instance = MagicMock()
        mock_path_instance.exists.return_value = True
        mock_path_instance.suffix = ".jpg"
        mock_path_instance.resolve.return_value = mock_path_instance
        mock_path.return_value = mock_path_instance

        with patch('src.notifier.alert_config') as mock_alert_config:
            mock_alert_config.alerts_dir = "/app/data/alerts"
            mock_path_instance.relative_to.return_value = MagicMock()

            result = notifier.send_alert("/path/to/image.jpg", 2000)

        assert result is False

    @patch('src.notifier.requests.post')
    def test_send_card_success(self, mock_post):
        """测试发送卡片成功"""
        mock_response = MagicMock()
        mock_response.json.return_value = {"code": 0}
        mock_post.return_value = mock_response

        notifier = FeishuNotifier("app", "secret", "user")
        notifier.tenant_access_token = "test_token"

        card = {"test": "card"}
        result = notifier._send_card(card)

        assert result is True

    def test_create_feishu_notifier_no_config(self, mock_environment, monkeypatch):
        """测试工厂函数 - 无配置"""
        monkeypatch.setenv("FEISHU_APP_ID", "")
        monkeypatch.setenv("FEISHU_APP_SECRET", "")

        # 重新导入以获取新配置
        from importlib import reload
        import src.config
        reload(src.config)
        from src.notifier import create_feishu_notifier

        notifier = create_feishu_notifier()

        assert notifier is None


@pytest.mark.unit
class TestConstants:
    """常量测试"""

    def test_constants_defined(self):
        """测试常量已定义"""
        assert MAX_DISTANCE_CM == 1000
        assert DANGER_DISTANCE_CM == 60
        assert WARNING_DISTANCE_CM == 90
        assert ".jpg" in VALID_IMAGE_EXTENSIONS
        assert ".png" in VALID_IMAGE_EXTENSIONS
