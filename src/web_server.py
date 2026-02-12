"""
Orin-Guard Web 服务器

提供实时监控视频和人脸识别结果的 Web 界面。
使用 FastAPI + WebSocket 实现实时数据推送。
"""

import asyncio
import base64
import cv2
import json
import logging
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from typing import Dict, Set
import uvicorn

logger = logging.getLogger(__name__)

# 创建 FastAPI 应用
app = FastAPI(title="Orin-Guard Web Monitor")

# 全局变量（由 main.py 设置）
frame_provider = None
face_results_provider = None


def set_providers(frame_func, face_func):
    """设置数据提供者"""
    global frame_provider, face_results_provider
    frame_provider = frame_func
    face_results_provider = face_func


class ConnectionManager:
    """WebSocket 连接管理器"""

    def __init__(self):
        self.active_connections: Set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        logger.info(f"客户端已连接，当前连接数: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
        logger.info(f"客户端已断开，当前连接数: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        """广播消息给所有连接的客户端"""
        if not self.active_connections:
            return

        disconnected = set()
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                logger.warning(f"发送消息失败: {e}")
                disconnected.add(connection)

        # 清理断开的连接
        for conn in disconnected:
            self.disconnect(conn)


manager = ConnectionManager()


@app.get("/")
async def get_web_interface():
    """返回 Web 监控界面"""
    html_path = Path(__file__).parent.parent / "web" / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    else:
        return HTMLResponse(content="""
        <html>
        <head><title>Orin-Guard Monitor</title></head>
        <body>
            <h1>Orin-Guard Web Monitor</h1>
            <p>Web 界面文件未找到，请检查 web/index.html</p>
        </body>
        </html>
        """)


@app.get("/api/status")
async def get_status():
    """获取系统状态"""
    # 获取已注册用户数量
    registered_users = 0
    alert_count = 0
    try:
        # frame_provider 是 OrinGuardApp 实例
        if frame_provider:
            if hasattr(frame_provider, 'face_recognizer') and frame_provider.face_recognizer:
                registered_users = len(frame_provider.face_recognizer.get_known_names())
            if hasattr(frame_provider, 'get_alert_count'):
                alert_count = frame_provider.get_alert_count()
    except Exception as e:
        logger.warning(f"获取系统状态失败: {e}")

    return {
        "status": "running",
        "fps": frame_provider.get_fps() if frame_provider and hasattr(frame_provider, 'get_fps') else 0,
        "connected_clients": len(manager.active_connections),
        "registered_users": registered_users,
        "alert_count": alert_count
    }


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """WebSocket 流：推送实时视频和人脸识别结果"""
    await manager.connect(websocket)

    # 帧率控制：每 N 帧发送一次
    frame_skip = 0
    frame_skip_threshold = 2  # 每 3 帧发送 1 帧 (~10fps)

    try:
        while True:
            # 获取当前帧
            if frame_provider is None:
                await asyncio.sleep(0.1)
                continue

            # 获取帧和人脸结果
            frame = None
            face_results = []

            if hasattr(frame_provider, 'get_current_frame'):
                frame = frame_provider.get_current_frame()

            if face_results_provider and hasattr(face_results_provider, 'get_current_face_results'):
                face_results = face_results_provider.get_current_face_results()

            if frame is None:
                await asyncio.sleep(0.05)  # ~20fps
                continue

            # 跳帧控制
            frame_skip += 1
            if frame_skip < frame_skip_threshold:
                await asyncio.sleep(0.01)
                continue
            frame_skip = 0

            # 缩小帧尺寸以减少传输量（可选）
            # 如果原始帧太大，先缩小
            h, w = frame.shape[:2]
            if w > 640:
                scale = 640 / w
                new_h = int(h * scale)
                frame = cv2.resize(frame, (640, new_h), interpolation=cv2.INTER_AREA)

            # 编码帧为 JPEG（降低质量以减少数据量）
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')

            # 检查数据大小（如果太大则跳过此帧）
            if len(frame_base64) > 300000:  # 大于 300KB 则跳过
                logger.warning(f"帧数据过大: {len(frame_base64)} 字节，跳过")
                await asyncio.sleep(0.01)
                continue

            # 构建人脸结果数据
            faces_data = []
            for face in face_results:
                faces_data.append({
                    "bbox": face.bbox,
                    "name": face.name,
                    "confidence": face.confidence,
                    "distance": face.distance
                })

            # 发送数据
            await websocket.send_json({
                "frame": frame_base64,
                "faces": faces_data,
                "timestamp": asyncio.get_event_loop().time()
            })

            # 控制帧率
            await asyncio.sleep(0.05)  # ~20fps

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket 错误: {e}")
        manager.disconnect(websocket)


def start_web_server(host: str = "0.0.0.0", port: int = 8000):
    """启动 Web 服务器"""
    logger.info(f"启动 Web 服务器: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    start_web_server()
