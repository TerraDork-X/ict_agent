# MXY 路口辅助感知与语音原型

| 目录 | 内容 |
| --- | --- |
| signal | 行人灯识别、训练对比、模型与数据划分 |
| crosswalk_dyx_local | 横道定位、横道与目标灯匹配、离线复测 |
| ict_voice_demo | 语音播报、倒计时、演示页面、手机拍照联调 |
| vehicle_tracking | 车辆及非机动车检测与跟踪 |
| iphone | Swift / Core ML 原型 |

Windows 演示页面使用 `ict_voice_demo/local_demo_server.py`。Python 依赖可参考 `signal/requirements.txt`。手机拍照联调使用 `ict_voice_demo/camera_link/recognition_server.js`，启动前设置环境变量 `ICT_PYTHON` 指向装有 OpenCV、PyTorch 等依赖的 Python 解释器。手机需和电脑处在可互通的局域网。

完整 ImVisible 数据集请从 [ImVisible 原项目](https://github.com/samuelyu2002/ImVisible) 获取。离线复测脚本按原目录结构查找图片。

手机联调仍是单张拍照结果，目标灯归属仍待确认。Swift 原型尚待 iPhone 真机验证。
