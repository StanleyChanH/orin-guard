# Orin-Guard 双目立体安防系统 Docker 配置
# 基于 dustynv/l4t-pytorch:r36.4.0 (JetPack 6.2 / L4T 36.4.0)
# 已预装: CUDA 12.6, PyTorch 2.8 (GPU), TensorRT, OpenCV (GStreamer)

FROM dustynv/l4t-pytorch:r36.4.0

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    python3-opencv \
    libgles2 \
    libglvnd0 \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    libgstreamer1.0-0 \
    libgstreamer-plugins-base1.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖 (使用 --no-deps 策略防止覆盖预装的 PyTorch/OpenCV)
# 关键: facenet-pytorch 和 ultralytics 必须使用 --no-deps
RUN pip3 install --no-cache-dir \
    --no-deps \
    facenet-pytorch \
    ultralytics \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# 手动安装所有传递依赖 (避免因缺少依赖导致运行时错误)
RUN pip3 install --no-cache-dir \
    'numpy<2' \
    pandas \
    scipy \
    matplotlib \
    requests \
    pyyaml \
    pillow \
    tqdm \
    python-dotenv \
    fastapi \
    uvicorn[standard] \
    websockets \
    pytest \
    pytest-cov \
    pytest-mock \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# 复制项目文件
COPY src/ /app/src/
COPY tests/ /app/tests/
COPY requirements_safe.txt /app/
# .env 文件是可选的，由用户通过 docker-compose 或环境变量提供
COPY .env.example /app/.env.example

# 设置 PYTHONPATH
ENV PYTHONPATH=/app

# 创建必要的目录
RUN mkdir -p /app/data/faces /app/data/alerts /app/logs

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python3 -c "import torch; import cv2; import facenet_pytorch" || exit 1

# 设置 PYTHONPATH
ENV PYTHONPATH=/app:$PYTHONPATH

# 默认命令
CMD ["python3", "-m", "src.main"]
