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

## iPhone 通过移动网络访问

项目组准备一台 Linux 主机、已解析至该主机的域名和公网 80/443 端口。下列路径对应本目录 deploy 中的部署配置。手机只需要 Safari。一次支持一部手机识别。

1. 管理员建立 visionguide 服务用户和它可写的主目录，从 main 分支部署完整仓库，例如放到 /opt/ict_agent，使 visionguide、mxy 和三个网页保留原有相对路径。把本地 models 中的两个 YOLO 权重放在服务器同名目录，保留 crosswalk 中的权重。在服务器用 Python 3.11 创建 .venv，安装仓库 requirements.txt，先运行 .venv/bin/python mobile/smoke.py 复测两种模式。Linux 上 OpenCV 如缺少 libGL.so.1，安装系统的 libgl1。
2. 用 openssl rand -hex 32 生成随机配对码。在仅管理员可读的 /etc/visionguide.env 中写入 VISIONGUIDE_PAIRING_TOKEN=生成值。部署服务沿用该配对码，重启后原链接继续有效。
3. 把 deploy/visionguide.service 放入 /etc/systemd/system，再执行 sudo systemctl daemon-reload 和 sudo systemctl enable --now visionguide。
4. 安装 Caddy，将 deploy/Caddyfile 中的演示域名换成自己的域名，放入 /etc/caddy/Caddyfile，启动或重载 Caddy。云安全组允许公网 TCP 80、443，识别服务的 8765 只监听本机。
5. 给试用者发送 https://实际域名/#配对码。iPhone 关闭 Wi-Fi，用 Safari 打开链接并允许摄像头。开启 VoiceOver 检查两个场景、开始、重听、结束和断网提示。已购买服务器、完成域名配置后才能做这一步外网验收。

## 三个分支在 Safari 的入口

- DYX 提供盲道、障碍物、斑马线及风险语音。
- MXY 的路口灯候选检测复用同一帧和 DYX 斑马线端点。当斑马线位置可靠且匹配到单一候选时，在路口模式显示颜色。颜色是待核实的画面信息。
- XCQ 的步行导航、镜头状态检查和跌倒求助从首页打开。高德导航需要可用的应用配置及定位权限。镜头检查使用摄像头，跌倒页使用手机动作权限，求助由用户点按确认。
- MXY 中的离线训练、倒计时实验和 Swift 原型保留在仓库内。Safari 联调使用上面的现有走通路径。

### 不开摄像头试演示

使用带配对码的链接进入首页，点「试用路口样图」。系统使用项目附带的路口照片跑一次真实模型，并显示或朗读结果。取景框标为样图，完成后自动释放识别会话。三项辅助工具均可返回首页，Safari 在同一标签页记住配对信息。
