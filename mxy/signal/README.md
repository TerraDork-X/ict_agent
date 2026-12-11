# 01 行人信号灯识别

这个文件夹包含单图灯态分类和视频行人灯定位、灯态识别与跟踪。视频入口输出每帧 JSONL，可独立运行。倒计时秒数 OCR、语音播报和车辆跟踪属于其他模块。

## 文件目录

| 路径 | 内容 |
|---|---|
| imvisible_predict.py | LytNet V1 单图推理、样本检查和完整测试集评估 |
| imvisible_train_compare.py | 训练改进分类头，或加载现成分类头比较单张图片的预测 |
| imvisible_robust_head.pt | 已训练的改进分类头 |
| ImVisible-master/ImVisible-master | 上游 ImVisible 的 README、许可证、模型代码、V1/V2 权重与原始标注 |
| PTL_Dataset_876x657/ | 已解压的完整 876×657 路口图像数据 |
| training_file.csv、validation_file.csv、testing_file.csv | 运行脚本使用的训练、验证和测试标注 |
| video/signal_locator.py | 视频逐帧定位、灯态识别和绿灯跟踪入口 |
| video/lamp_visibility.py | 灯色与灯罩周围可见性判定 |
| video/signal_template_*.png | 两类已校准灯组的定位模板 |
| video/samples/、video/reference_results/ | 公开实拍样例、原项目验证日志与抽查图 |
| requirements.txt | 单图与视频识别入口所需的 Python 依赖 |

单图分类标签是 red、green、countdown_green、countdown_blank 和 no_target_signal。模型还会输出斑马线端点坐标。视频入口另支持近景夜间的 walk_white（白色行走图标），输出灯框及状态。单图的倒计时标签表示灯态类别，分钟或秒数读取不在本包的识别入口内。

## Windows 运行方式

在 PowerShell 中进入本目录。使用 Python 3.12 创建独立环境。

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

运行单张图像，或替换为自己的图片路径。

```powershell
$image = '.\PTL_Dataset_876x657\PTL_Dataset_876x657\john_IMG_2193.jpg'
& .\.venv\Scripts\python.exe .\imvisible_predict.py $image
& .\.venv\Scripts\python.exe .\imvisible_train_compare.py .\imvisible_robust_head.pt --image $image
```

完整评估或重新训练。

```powershell
& .\.venv\Scripts\python.exe .\imvisible_predict.py --test
& .\.venv\Scripts\python.exe .\imvisible_train_compare.py .\new_head.pt
```

视频定位、识别和跟踪。输出文件名需要尚未存在，重跑时可以换一个名字。

```powershell
& .\.venv\Scripts\python.exe .\video\signal_locator.py .\video\samples\source_5665107.mp4 .\signal_result.jsonl
```

JSONL 中 box 为原视频像素坐标 [左, 上, 右, 下]。空值表示未定位。state 为输出状态，observed 为该帧进入短时保持前的状态。confidence 是定位匹配用的分数。

## 验证范围与来源

原项目的 739 张测试图上，LytNet V1 为 693/739，改进分类头为 699/739。暗光和黑边增强实验属于另一项测试。视频规则在随包样例上复测过。陌生灯体、夜间白色行走图标、目标很小以及同时出现多盏灯的场景仍可能不稳定。视频参考结果包含原项目联调时的日志，独立视频脚本的输出仅包括识别记录。

数据、原始标注和模型来自 [ImVisible](https://github.com/samuelyu2002/ImVisible)。上游说明和许可证随包保存。公开实拍样例来自 Pexels，文件名与编号对应。

- source_5665107.mp4 [红转绿](https://www.pexels.com/video/a-pedestrian-traffic-light-turning-green-from-red-5665107/)
- source_10097869.mp4 [带倒计时的行人灯](https://www.pexels.com/video/stoplight-with-countdown-10097869/)
- blind_30528306.mp4 [横道行人灯变化](https://www.pexels.com/video/traffic-light-changing-at-pedestrian-crosswalk-30528306/)
- blind_6415590.mp4 [行人灯近景](https://www.pexels.com/video/close-up-shot-of-a-pedestrian-light-signal-6415590/)
- blind_5667535.mp4 [远处行人灯及横道](https://www.pexels.com/video/pedestrian-crossing-on-city-avenue-5667535/)
- blind_5220213.mp4 [夜间白色行走图标](https://www.pexels.com/video/pedestrian-traffic-light-at-night-5220213/)

- unfamiliar_red_90frames.mp4 [陌生路口红灯](https://www.pexels.com/video/urban-traffic-light-countdown-at-metro-station-30290764/)的可解码前 90 帧，用于复现红色站立人形复测。
- negative/ 是本项目用于检查误检的无目标车辆测试片段。

已核验数据集 5,219 张图像，训练、验证和测试标注分别有 3,456、864 和 739 条记录，所有标注引用均能找到图像。图像目录还包含未被这三份标注引用的原始图像。
