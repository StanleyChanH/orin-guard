# Orin-Guard 安防系统

> 基于 NVIDIA Jetson Orin Nano 的智能人脸识别安防监控系统，支持多角度人脸注册、陌生人检测报警、飞书通知和 Web 实时监控。

[![Jetson](https://img.shields.io/badge/NVIDIA-Jetson-Orin-762B8F?logo=jetson&label=Orin%20Nano&style=for-the-badge)
[![Python](https://img.shields.io/badge/Python-3.10%20-blue?logo=python&style=for-the-badge)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%20EE4C34?logo=pytorch&style=for-the-badge)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

## ✨ 特性

- 🎯 **智能人脸识别** - 基于 FaceNet (MTCNN + InceptionResnetV1)，支持多角度照片注册
- ⚠️ **陌生人报警** - 检测到陌生人时自动保存现场照片并发送飞书通知
- 🌐 **Web 监控界面** - Apple 风格设计，实时视频流、人脸列表、系统状态
- 📊 **统计数据** - 实时 FPS、当前人脸数、已注册用户、报警次数
- 🔐 **无头模式** - 适用于服务器/容器环境，无需显示器
- 💾 **报警存档** - 所有陌生人检测照片自动保存到本地
- 🔔 **信号注册** - 通过 SIGUSR1 信号远程触发人脸注册

## 📋 系统要求

### 硬件

- **设备**: NVIDIA Jetson Orin Nano Super 8G (或更高)
- **摄像头**: IMX219 CSI 摄像头 × 1
- **存储**: 至少 8GB 可用空间（用于模型和报警图片）
- **网络**: 飞书 API 访问（可选）

### 软件

- **操作系统**: Ubuntu 22.04 / JetPack 6.2 (L4T 36.4.0)
- **Docker**: Docker 24.0+
- **Docker Compose**: v2.20+

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/StanleyChanH/orin-guard.git
cd orin-guard
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env` 并编辑配置：

```bash
cp .env.example .env
nano .env
```

**必需配置**（飞书通知功能）：

```bash
# 飞书应用配置
FEISHU_APP_ID=cli_xxxxxxxxxxxxx        # 飞书 App ID
FEISHU_APP_SECRET=xxxxxxxxxxxxxxxxxx    # 飞书 App Secret
FEISHU_USER_ID=ou_xxxxxxxxxxxxxxxx     # 用户 Open ID（获取方式见下方）
```

**可选配置**（性能调优）：

```bash
# 摄像头配置（建议 640x480 平衡性能与清晰度）
CAMERA_WIDTH=640
CAMERA_HEIGHT=480

# 跳帧检测（每 N 帧检测一次，降低 CPU 占用）
# 0=每帧检测，3=每 4 帧检测 1 次（推荐）
DETECTION_SKIP_FRAMES=3

# 人脸相似度阈值（0-1，越小越严格）
# 余弦距离越小越相似，建议 0.6-0.8
# 0.75 = 较宽松（减少误判但可能漏识别）
# 0.5 = 较严格（更严格但可能误判为陌生人）
SIMILARITY_THRESHOLD=0.75

# 单目模式（1=单摄像头，0=双摄像头）
STEREO_MODE=1

# 无头模式（1=不显示窗口，适用于服务器）
HEADLESS=1

# 启用 Web 监控界面
ENABLE_WEB=1

# 时区设置
TZ=Asia/Shanghai
```

**获取飞书 Open ID**：

1. 访问 [飞书开放平台](https://open.feishu.cn/)
2. 进入你的应用 → 权限管理 → 获取权限
3. 复制 `open_id`（格式：`ou_xxxxxxxxxxxxxxxx`）

### 3. 启动系统

```bash
docker compose up -d
```

查看运行日志：

```bash
docker compose logs -f orin_guard
```

### 4. 注册人脸

**方法 1：使用注册脚本（推荐）**

```bash
./register-face.sh
```

注册时请：
- 📷 从多个角度拍摄照片（正面、左侧、右侧、仰头、低头）
- 🎯 建议 5-10 张照片以提高识别准确率
- 📸 照片会自动保存为 `姓名_序号.jpg`

**方法 2：手动触发信号**

```bash
# 获取主进程 PID
docker exec orin_guard pgrep -f "python3 src/main.py"

# 发送注册信号（假设 PID 为 1）
docker exec orin_guard kill -USR1 1
```

### 5. 访问 Web 界面

启动后访问：**http://你的设备IP:8000**

界面功能：
- 📹 实时视频流（~10 FPS）
- 👥 人脸检测框和姓名标注
- 📊 系统状态面板（FPS、当前人脸、已注册用户、报警次数）
- 👥 检测到的人脸列表
- 🛡️ 安全状态指示器（安全区/检测到陌生人/等待检测）

## 📁 项目结构

```
orin-guard/
├── docker-compose.yml      # Docker Compose 配置
├── Dockerfile            # 容器镜像构建
├── .env.example         # 环境变量模板
├── .env                 # 环境变量配置（需自行创建）
├── register-face.sh      # 人脸注册脚本
├── README.md            # 项目文档（本文件）
├── REGISTER.md          # 人脸注册详细指南
├── .gitignore          # Git 忽略文件配置
├── src/
│   ├── main.py         # 主程序入口
│   ├── config.py       # 配置管理模块
│   ├── camera.py       # CSI 摄像头驱动
│   ├── face.py         # FaceNet 人脸识别
│   ├── depth.py        # 深度感知（单目模式禁用）
│   ├── notifier.py     # 飞书通知模块
│   └── web_server.py   # FastAPI Web 服务器
├── web/
│   └── index.html      # Apple 风格 Web 监控界面
└── tests/              # 测试套件
```

## ⚙️ 配置说明

### 摄像头配置

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `STEREO_MODE` | 1 | 1=单目模式，0=双目模式 |
| `CAMERA_WIDTH` | 640 | 采集宽度（像素）|
| `CAMERA_HEIGHT` | 480 | 采集高度（像素）|
| `CAMERA_FPS` | 30 | 帧率 |

### 性能优化

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `DETECTION_SKIP_FRAMES` | 3 | 跳帧数（0=每帧，3=每4帧检测1次）|
| `HEADLESS` | 1 | 1=无头模式（不显示窗口）|
| `ENABLE_WEB` | 1 | 1=启用 Web 监控界面|

### 人脸识别配置

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `SIMILARITY_THRESHOLD` | 0.75 | 余弦距离阈值（0-1）<br>建议 0.6-0.8，值越小越严格 |
| `FACE_CONFIDENCE` | 0.7 | MTCNN 人脸检测置信度 |

### 报警配置

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `SAFE_DISTANCE_CM` | 100.0 | 安全距离（厘米，单目模式禁用）|
| `ALERT_COOLDOWN_SEC` | 30 | 报警冷却时间（秒）|
| `ALERTS_DIR` | /app/data/alerts | 报警图片保存目录|

## 📊 性能指标

### 推荐配置

| 配置 | FPS | 性能 | 适用场景 |
|------|-----|------|----------|
| 1280×720, 跳帧=0 | 3-5 | 低性能/调试 |
| 640×480, 跳帧=3 | 16-21 | **推荐配置**（性能提升 400%）|
| 640×480, 跳帧=5 | 20-26 | 最高性能 |

实测性能（Jetson Orin Nano 8G）：
- ✅ **FPS**: 16-21 帧/秒
- ✅ **CPU 占用**: 约 40-50%
- ✅ **内存占用**: 约 1.5-2GB / 8GB

## 🔧 使用说明

### 查看实时日志

```bash
docker compose logs -f orin_guard
```

日志示例：
```
2026-02-11 19:13:49 - src.camera - INFO - Sensor 0 启动成功 (640x480)
2026-02-11 19:13:50 - src.face - INFO - 识别为 Master，相似度距离: 0.512 (阈值: 0.750)
2026-02-11 19:13:51 - __main__ - WARNING - 陌生人检测! (单目模式)
2026-02-11 19:13:52 - __main__ - INFO - 飞书通知已发送
```

### 重置人脸数据

```bash
# 删除所有人脸数据
docker exec orin_guard rm /app/data/faces/known_faces.pkl

# 重启容器
docker compose restart
```

### 备份报警图片

报警图片保存在容器的 `/app/data/alerts/` 目录，通过 Docker 卷映射到宿主机：

```bash
# 进入数据目录
cd data/alerts

# 查看最近的报警图片
ls -lth | head -10
```

## 🛠️ 故障排查

### 问题 1: FPS 较低

**症状**: FPS 低于 10

**解决方案**:
```bash
# 降低分辨率或增加跳帧数
# .env
CAMERA_WIDTH=640
CAMERA_HEIGHT=480
DETECTION_SKIP_FRAMES=5
```

### 问题 2: 识别为陌生人（本人）

**症状**: 已注册用户被识别为 Unknown

**解决方案**:
```bash
# 调整相似度阈值（更宽松）
# .env
SIMILARITY_THRESHOLD=0.8  # 从 0.75 增加到 0.8
```

### 问题 3: 飞书通知失败

**症状**: 日志显示 `飞书通知发送失败`

**解决方案**:

1. 检查 `.env` 中的飞书凭证是否正确
2. 确认已在飞书开放平台开通以下权限：
   - `im:resource:upload`（图片上传）
   - `im:message:send`（消息发送）
3. 确认 `FEISHU_USER_ID` 格式为 `ou_` 开头（Open ID）

### 问题 4: Web 界面无法访问

**症状**: 浏览器无法打开 http://设备IP:8000

**解决方案**:

```bash
# 检查容器是否运行
docker ps | grep orin_guard

# 检查端口是否正确
docker exec orin_guard netstat -tuln | grep 8000

# 检查防火墙
sudo ufw allow 8000/tcp
```

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                     Orin-Guard 安防系统                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌────────────┐    ┌──────────────┐    ┌─────────────┐│
│  │ CSI Camera  │───▶│    GStreamer   │───▶│   OpenCV    ││
│  │  (IMX219)  │    │    (nvargus... │    │   (读取帧)  ││
│  └────────────┘    └──────────────┘    └──────┬─────┘│
│                                      ▼                │         │
│                               ┌────────────────┴──────┐│    ┌────────────────┐│
│                               │                       │    │                 ││
│                    ┌──────────────┴────────┐    │    │  ┌────────────┐ ││
│                    │   FaceNet (MTCNN+    │    │  │  │ Inception  │ ││
│                    │   InceptionResnetV1)   │    │  │  │ ResnetV1   │ ││
│                    └──────────────┬─────────┘    │    │  └────────────┘ ││
│                                   ▼              │    │        ▼        ││
│                    ┌──────────────────────────────┴───┐│    │  ┌────────────────┴──┐│
│                    │                               ││    │  │                    ││
│                    │    余弦距离计算 & 阈值判断     ││    │  │  报警触发 & 冷却  ││
│                    └──────────────────────────────┬───┘│    │  └───────────────────┘│
│                                               ▼              │           ▼          │
│  ┌────────────────────────────────────────────────────────┴───────────┐│    │  ┌─────────────────────────────────────────┴───────┐│
│  │                                                           ││    │  │                                         ││
│  │  飞书通知器 (FeishuNotifier)                      ││    │  │  图片上传 + 富文本消息                      ││
│  │                                                           ││    │  └─────────────────────────────────────────────────┘│
│  └──────────────────────────────────────────────────────────────────┘│    │                                                  │
│                                                               │    └──────────────────────────────────────────────────────────┘│
│                                                                │                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┴┐│    │
│  │                                                            ││    │
│  │                   FastAPI Web 服务器 (WebSocket)                  ││    │
│  │                   实时视频流 + 人脸识别结果                          ││    │
│  └────────────────────────────────────────────────────────────────────────┘│    │
│                                                                │                                                  │
└────────────────────────────────────────────────────────────────────────┘│    │
                                                            └──────────────────────────┘
```

## 📚 部署

### Docker 部署（推荐）

```bash
git clone https://github.com/StanleyChanH/orin-guard.git
cd orin-guard

cp .env.example .env
# 编辑 .env 文件配置飞书凭证等

docker compose up -d
```

### 生产环境建议

1. **使用外部数据库**（可选）: 当前人脸数据存储在文件中，可扩展为 PostgreSQL/MySQL
2. **HTTPS 代理**: 在 Nginx/反向代理后部署 HTTPS 访问
3. **日志轮转**: 配置 logrotate 防止日志文件过大
4. **监控报警**: 配置 Prometheus + Grafana 监控系统状态

## 🧪 测试

```bash
cd orin-guard

# 运行测试套件
pytest tests/

# 运行测试并生成覆盖率报告
pytest --cov=src --cov-report=html
```

## 📝 开发

```bash
# 进入容器进行开发调试
docker exec -it orin_guard bash

# 安装新的 Python 依赖
pip3 install package-name

# 运行特定的测试
pytest tests/test_camera.py -v
```

## 📄 许可证

本项目采用 **MIT 许可证** - 详见 [LICENSE](LICENSE) 文件

## 🙏 致谢

- [FaceNet-PyTorch](https://github.com/timesler/FaceNet) - FaceNet 实现
- [NVIDIA Jetson Project](https://github.com/dusty-nv/jetson-inference) - 基础 Docker 镜像
- [FastAPI](https://fastapi.tiangolo.com/) - Web 框架
- [Feishu Open Platform](https://open.feishu.cn/) - 飞书开放平台

## 📮 贡献

欢迎提交 Issue 和 Pull Request！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建 Pull Request

---

**作者**: Stanley Chan
**项目地址**: https://github.com/StanleyChanH/orin-guard

⭐ 如果这个项目对你有帮助，请给个 Star！
