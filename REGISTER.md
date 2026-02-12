# Orin-Guard 人脸注册指南

## 🎯 多角度注册说明

为了提高识别准确率，强烈建议**从多个角度**注册人脸：

### 推荐角度：
- ✅ **正面**：直视摄像头
- ✅ **左侧**：头部向左转约 30°
- ✅ **右侧**：头部向右转约 30°
- ✅ **仰视**：稍微抬头
- ✅ **俯视**：稍微低头

### 最佳实践：
- 每个角度注册 1-2 次
- 总共 5-10 张照片效果最佳
- 保持光线充足且均匀
- 面部表情自然放松

### 技术原理：
系统会保存同一人的多张照片特征向量，识别时与所有照片比对，取最相似的结果，大幅提高不同角度下的识别准确率。

---

## 方法 1: 使用注册脚本（推荐）

```bash
# 运行注册脚本
./register-face.sh
```

### 步骤：
1. 选择一个角度（如正面）
2. 正对摄像头（确保只有你一个人）
3. 保持光线充足
4. 按回车发送注册信号
5. 等待 3 秒查看结果
6. **换一个角度，重复以上步骤**（推荐 5-10 次）

---

## 方法 2: 手动触发信号

```bash
# 1. 查看主进程 PID
docker exec orin_guard pgrep -f "python3 src/main.py"

# 2. 发送注册信号（假设 PID 是 1）
docker exec orin_guard kill -USR1 1
```

---

## 方法 3: 临时启用显示模式

```bash
# 1. 停止容器
docker compose down

# 2. 修改 docker-compose.yml，注释掉 HEADLESS=1
# environment:
#   - HEADLESS=1

# 3. 重新启动并连接显示器
docker compose up

# 4. 在显示器窗口中按 'r' 键注册

# 5. 注册完成后，恢复无头模式
docker compose down
# 修改 docker-compose.yml，恢复 HEADLESS=1
docker compose up
```

---

## 验证注册结果

### 查看已注册用户：

```bash
docker compose logs 2>&1 | grep "注册成功\|第.*张照片"
```

### 预期输出：

```
INFO - 注册成功: Master (第 1 张照片)
INFO - 注册成功: Master (第 2 张照片)
INFO - 注册成功: Master (第 3 张照片)
```

### 查看已注册照片文件：

```bash
docker exec orin_guard ls -lh /app/data/faces/
```

输出示例：
```
-rw-r--r-- 1 root root  15K Master_1.jpg
-rw-r--r-- 1 root root  14K Master_2.jpg
-rw-r--r-- 1 root root  16K Master_3.jpg
```

---

## 当前状态

查看系统运行状态：

```bash
# 使用监控脚本
./monitor.sh

# 或直接查看日志
docker compose logs -f 2>&1 | grep --line-buffered -E "(INFO|FPS|检测到)"
```

### 日志含义：

| 日志 | 含义 |
|------|------|
| `检测到 1 个人脸: ['Master']` | 识别成功，是已注册用户 |
| `检测到 1 个人脸: ['Unknown']` | 识别失败，是陌生人，会触发报警 |
| `系统运行中 \| FPS: 16.0` | 系统正常，每秒处理 16 帧 |

---

## 💡 常见问题

### Q: 为什么要注册多张照片？
A: 单张照片只能覆盖一个角度，多张照片可以从不同角度识别，大幅提高准确率。

### Q: 最多可以注册多少张照片？
A: 没有严格限制，建议 5-10 张不同角度的照片即可达到最佳效果。

### Q: 如何删除已注册的人脸？
A: 删除人脸需要编写脚本清除 `known_faces.pkl` 文件和对应的照片文件。

### Q: 识别准确率还是不理想？
A: 确保：
1. 光线充足且均匀
2. 从多个角度注册（至少正面、左右两侧）
3. 相机分辨率设置合适（当前 640x480）

