# 手机视频辅助演示

手机用浏览器采集后置摄像头，Mac 用现有三个模型分析画面，中文提醒由手机朗读。每次只传一张 JPEG，等上次识别结束再取新画面。结束或切到后台会释放摄像头。演示服务一次连接一部手机。

## 安卓手机用 USB 演示

1. Mac 终端进入含 main.py 和 models 的 vision 项目目录，运行下面的命令，保持终端打开。

   ```sh
   .venv/bin/python mobile/server.py
   ```

2. 手机启用 USB 调试，用数据线连接 Mac，允许这台电脑调试。Mac 如已安装 Android 平台工具，运行 `adb reverse tcp:8765 tcp:8765`。也可以在 Mac 的 Chrome 打开 `chrome://inspect/#devices`，在 Port forwarding 把设备端口 8765 映射到 localhost:8765 并启用。
3. 手机 Chrome 打开终端显示的完整链接，保留末尾的配对码。选择“盲道与障碍物”或“斑马线与占道提醒”，点“开始视频辅助”并允许摄像头。斑马线模式用于已确认有斑马线的场景。
4. 现场检查帧数是否持续增加、是否能听见中文提醒。点“结束视频辅助”后，确认摄像头指示灯熄灭。

## iPhone 或同一 Wi-Fi 下的手机

需要手机信任的 HTTPS 证书，证书须覆盖手机实际访问的主机名或 IP。若证书覆盖 Mac 的局域网 IP，在 Mac 上用实际地址和文件路径运行：

```sh
.venv/bin/python mobile/server.py --host 192.168.1.20 --cert /path/fullchain.pem --key /path/privkey.pem
```

手机连接同一 Wi-Fi，用 Safari 或支持摄像头的浏览器打开终端显示的完整 HTTPS 链接。若采用已有 HTTPS 反向代理，服务可保持默认本机监听，代理转发至 127.0.0.1:8765，手机访问代理域名并保留链接的配对码。普通局域网 HTTP 地址无法满足手机网页的摄像头权限要求。

## 复测

沿用现有 Python 环境、models/yolo11n_tactile.pt、models/yolo11n.pt 和 crosswalk 内权重。运行 `.venv/bin/python mobile/smoke.py`，会用项目样图验证两种模式各两帧，以及错误配对、重复连接、无效图片和结束后的请求。真机摄像头、声音和移动网络延迟需在演示手机上验收。本程序输出画面中的候选风险，无法判断路口是否允许通行。
