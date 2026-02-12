#!/bin/bash
# Orin-Guard 人脸注册脚本（通过信号触发）

echo "======================================"
echo "  Orin-Guard 人脸注册"
echo "======================================"
echo ""

# 获取主进程 PID
MAIN_PID=$(docker exec orin_guard pgrep -f "python3 src/main.py" | head -1)

if [ -z "$MAIN_PID" ]; then
    echo "❌ 错误: 无法找到主进程"
    echo "请确保容器正在运行: docker compose ps"
    exit 1
fi

echo "📋 主进程 PID: $MAIN_PID"
echo ""
echo "📋 多角度注册说明："
echo "-----------------------------"
echo "为了提高识别准确率，建议从多个角度注册人脸："
echo "  • 正面：直视摄像头"
echo "  • 左侧：头部向左转约 30°"
echo "  • 右侧：头部向右转约 30°"
echo "  • 仰视：稍微抬头"
echo "  • 俯视：稍微低头"
echo ""
echo "每个角度注册一次，共 5-10 张照片效果最佳"
echo ""
echo "📋 当前注册步骤："
echo "1. 正对摄像头（唯一的人脸）"
echo "2. 保持光线充足"
echo "3. 等待 2-3 秒让系统检测人脸"
echo "4. 按回车发送注册信号"
echo "5. 换个角度，重复以上步骤"
echo ""
read -p "准备好后按回车继续..."

echo ""
echo "📸 发送注册信号..."
docker exec orin_guard kill -USR1 $MAIN_PID

if [ $? -eq 0 ]; then
    echo "✅ 注册信号已发送"
    echo ""
    echo "📋 查看注册结果："
    sleep 3
    docker compose logs --tail=10 2>&1 | grep -E "(注册|照片|成功|失败)"
    echo ""
    echo "💡 提示：可以继续从不同角度注册同一个人"
else
    echo "❌ 发送信号失败"
fi
