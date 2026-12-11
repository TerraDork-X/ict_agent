# iPhone 实时行人灯原型

基于 ImVisible 上游 iOS 工程和随附 LytNet V1 Core ML 权重。第一版使用后摄像头、横屏预览、本机灯态推理和中文播报。无需连接 Windows 演示服务。界面显示当前确认的灯态和单次推理耗时。

处理队列每 0.20 秒最多推理一次，并丢弃队列忙时到达的帧。阈值初设为 0.80，连续两次识别为同一状态再播报。无法确认时打断旧语音。0.9 秒未收到有效处理结果时清除旧状态。参数仍需真机验证。当前使用上游五类模型，倒计时仅能识别状态，秒数 OCR 与手机播报间隔设置待接入。

## 在 Mac 上安装到 iPhone

1. 把整个文件夹解压到 Mac。用 Xcode 打开 LYTNet Demo/LYTNet Demo.xcodeproj，选择 App target。
2. 在 Signing & Capabilities 中选择团队并使用自动签名。如果默认 Bundle Identifier 被占用，修改为团队自己的标识。
3. 连接 iPhone，在 Xcode 选择该设备。根据设备提示完成配对及开发者模式设置，然后 Run。
4. 打开后给摄像头授权。把手机横过来，先测试红灯、绿灯、移开镜头和切回。

[Apple 真机运行说明](https://developer.apple.com/documentation/xcode/running-your-app-on-simulated-or-physical-devices)
[Apple 开发者模式说明](https://developer.apple.com/documentation/xcode/enabling-developer-mode-on-a-device/)
[Apple 丢帧策略说明](https://developer.apple.com/library/archive/technotes/tn2445/_index.html)

## 真机验收

- 对着能看清的灯验证红灯和绿灯各播一次。快速移开再切回，核对旧语音是否停止以及是否恢复。
- 界面数字是一次模型识别耗时。Xcode 控制台的 inference-to-speech-callback 是开始处理该帧到合成器开始播报回调的间隔，包含主线程交接及语音启动，但不包含灯态变化到确认该帧的等待，也不等于扬声器出声时间。
- 用另一台设备录下灯态变化和 iPhone 出声，对照时间测量端到端延迟。记录 iPhone 型号、iOS 版本、每类测试重复次数和连续运行时的卡顿或发热。

本次只在 Windows 静态核查工程文件、模型引用和归档完整性。尚未用 Xcode 编译、签名、真机安装或实测性能。
