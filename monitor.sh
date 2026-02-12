#!/bin/bash
# Orin-Guard 系统监控脚本

echo "======================================"
echo "  Orin-Guard 系统状态监控"
echo "======================================"
echo ""

# 检查容器状态
echo "📦 容器状态:"
docker compose ps
echo ""

# 检查进程状态
echo "🔧 进程状态:"
docker exec orin_guard ps aux | grep python | grep -v grep
echo ""

# 显示最近的日志（最后20行）
echo "📋 最近日志 (最后20行):"
docker compose logs --tail=20 2>&1 | grep -E "(INFO|ERROR|WARNING|FPS|检测到)" | tail -20
echo ""

# 实时日志（可选）
if [ "$1" == "--follow" ]; then
    echo "🔄 实时日志监控 (按 Ctrl+C 退出)..."
    echo ""
    docker compose logs -f 2>&1 | grep --line-buffered -E "(INFO|ERROR|WARNING|FPS|检测到)"
fi
