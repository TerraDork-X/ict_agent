# VisionGuide

使用项目现有的 Python 3.11 虚拟环境和两份本地权重，在 CPU 上运行盲道分割与障碍物检测。请从项目目录执行命令。

## 无素材自检

- `.venv/bin/python main.py` 使用内存中的空白数组验证模型加载和推理。
- `.venv/bin/python main.py --analyze` 输出检测及场景分析 JSON。
- `.venv/bin/python -B -m unittest discover -s tests -v` 运行合成视频回归测试。

## 视频分析

```bash
.venv/bin/python main.py --video "/视频路径/示例.mp4" > video-results.jsonl
```

加上 `--save-video` 可在 `results/` 下生成双模型并排标注的 MP4，左侧为盲道分割及中心线，右侧为障碍物检测及跟踪 ID，红框标记疑似占用。同一目录还会保存 `events.json`，汇总连续发生的风险事件及其起止帧与时间。逐帧 JSON 仍可重定向保存。

每行对应一帧，帧编号从 0 开始，时间戳按视频报告的帧率估算。同一视频共用一个跟踪器，按类别和相邻帧检测框的重叠关联目标。盲道方向按画面坐标估算，遮挡、断点和占用是由掩膜与检测框推算的候选事件。真实场景准确率和遮挡后重新出现时的跟踪效果仍待验证。

如需处理单张图片，可传入图片路径。标注分别保存到 `results/` 下自动创建的目录。

## 方向 02、03 交接

- `.venv/bin/python tactile_demo.py --video input.mp4 --save-video` 仅运行盲道分割与状态分析。
- `.venv/bin/python obstacle_detect.py --video input.mp4 --tracker bytetrack --save-video` 仅运行障碍检测与跟踪。
- `.venv/bin/python main.py --video input.mp4 --tracker bytetrack --save-video` 运行两方向融合。
- `.venv/bin/python main.py --camera 0 --max-frames 1` 验证已授权且可访问的摄像头。省略帧数限制可持续运行。
- ByteTrack 使用可选的 `requirements-bytetrack.txt`。运行 `.venv/bin/python -m pip install -r requirements-bytetrack.txt` 后可启用；默认 `iou` 跟踪可独立运行。

后端可以从 `main` 导入 `VisionSession`。每路有序视频创建一个会话，用 `session.process(frame, timestamp_ms)` 接收 OpenCV BGR 数组，返回可序列化的记录和可选标注图。每个会话逐帧串行使用，模型会在初始化时加载一次。方向 05 和 AgentArts 消费 `scene.events`，方向及盲道状态读取 `scene.tactile`。处理录像时，`observed_at` 是分析时间，原始相对位置使用 `timestamp_ms`。来自模型的 `confidence` 是检测分数。

接口样例见 [0203-interface-example.json](docs/0203-interface-example.json)，验收及待测事项见 [0203 验收记录](docs/0203-acceptance.md)。

### 录像人工验收

将融合模式输出重定向为 `predictions.jsonl`。人工标注另存 CSV，表头为
`frame,tactile_state,occupancy`。帧号从 0 开始。留空的字段不计分。
盲道状态可填 `normal`、`turning`、`branching`、`interrupted`、
`occluded` 或 `unknown`。占用按整帧最相关目标标注，可填
`beside`、`outside`、`possible_partial_occupation`、`possible_blockage`、
`unknown` 或 `no_detection`。这些标签只用于回放验收。

```bash
.venv/bin/python evaluate_video.py predictions.jsonl labels.csv > evaluation.json
```

报告逐字段列出人工标签与模型结果的混淆计数。占用评估是帧级比较，尚未评估逐目标匹配或跟踪准确率。

每个类别还单独给出正确检出数、误报数、漏报数、精确率和召回率。分母为零时输出 `null`。

## 斑马线定位与占道提醒

[斑马线模块说明](crosswalk/README.md)包含推理、训练和分组评估方法，以及与 02/03 融合的运行入口。
