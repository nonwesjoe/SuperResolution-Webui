# SuperResolution（Real-ESRGAN OpenVINO 版）

本项目集成了 Real-ESRGAN 的本地推理与一个简易的 WebUI，支持 x2/x4/x8 图片超分辨率。
本项目已全面迁移至 **OpenVINO** 框架，移除了 PyTorch 依赖，从而在 CPU 上获得显著的推理加速。

- 核心 API：[RealESRGAN/model.py](file:///home/max/python/SuperResolution-Webui/RealESRGAN/model.py)
- 批处理入口：[main.py](file:///home/max/python/SuperResolution-Webui/main.py)
- WebUI 入口：[webui.py](file:///home/max/python/SuperResolution-Webui/webui.py)

## 安装

```bash
cd SuperResolution-Webui
pip install -r requirements.txt
```

说明：
- 本项目不再需要 `torch` 或 `torchvision`。
- 依赖项主要包含 `openvino`, `numpy`, `Pillow`, `gradio`, `tqdm` 等。

## 权重

模型权重现使用 OpenVINO 的 `.xml` 和 `.bin` 格式。请确保在 `weights/` 目录下放置了对应倍率的 OpenVINO 模型文件：
- x2: `RealESRGAN_x2.xml` 和 `RealESRGAN_x2.bin`
- x4: `RealESRGAN_x4.xml` 和 `RealESRGAN_x4.bin`
- x8: `RealESRGAN_x8.xml` 和 `RealESRGAN_x8.bin`

## 启动 WebUI

```bash
python webui.py
# 默认端口 7860
```

- 上传图像，选择倍率（x2/x4/x8），点击开始即可体验加速后的推理。

## 批处理（命令行）

将待处理图片放进 `inputs/` 目录，执行：

```bash
python main.py
```

- 默认使用 `weights/RealESRGAN_x4.xml`，结果保存到 `results/`。

## 以库方式使用（Python）

```python
from PIL import Image
from RealESRGAN import RealESRGAN

model = RealESRGAN(scale=4)
model.load_weights('weights/RealESRGAN_x4.xml')

img = Image.open('inputs/lr_image.png').convert('RGB')
sr = model.predict(img)
sr.save('results/sr_image.png')
```

## 注意

- 本项目基于 OpenVINO，默认在 CPU 上进行高性能推理计算，无需昂贵的独立显卡。
- 大分辨率/高倍率会消耗较多计算资源，请耐心等待。
- 若提示找不到权重，请确认 `weights/` 目录下已就位对应的 `.xml` 和 `.bin` 文件。
