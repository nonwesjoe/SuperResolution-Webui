# SuperResolution（Real-ESRGAN 本地版）

本项目集成了 Real-ESRGAN 的本地推理与一个简易的 WebUI，支持 x2/x4/x8 图片超分辨率。

- 核心 API：[RealESRGAN/model.py](file:///home/newuser/llm/SuperResolution/RealESRGAN/model.py)
- 批处理入口：[main.py](file:///home/newuser/llm/SuperResolution/main.py)
- WebUI 入口：[webui.py](file:///home/newuser/llm/SuperResolution/webui.py)

## 安装

```bash
cd SuperResolution
pip install -r requirements.txt
# 可选：以开发模式安装本包（便于其他项目导入）
python setup.py develop
```

说明：
- 建议安装与本机 CUDA/CPU 匹配的 torch/torchvision。
- WebUI 需要 `gradio`（已在 requirements.txt 的依赖中通过 webui 引用的库覆盖）。

## 权重

模型权重来自 Hugging Face（sberbank-ai/Real-ESRGAN）：
- x2: RealESRGAN_x2.pth
- x4: RealESRGAN_x4.pth
- x8: RealESRGAN_x8.pth

放置到本地 `weights/` 目录，例如：`weights/RealESRGAN_x4.pth`。  
WebUI 会自动下载；如果你用命令行运行，可手动下载或使用下面的单行脚本：

```bash
python -c "from huggingface_hub import hf_hub_download; import os; os.makedirs('weights', exist_ok=True); p=hf_hub_download(repo_id='sberbank-ai/Real-ESRGAN', filename='RealESRGAN_x4.pth'); import shutil; shutil.copy(p, 'weights/RealESRGAN_x4.pth'); print('saved to weights/RealESRGAN_x4.pth')"
```

## 启动 WebUI

```bash
python webui.py
# 指定端口
# python webui.py  # 默认 7860
```

- 上传图像，选择倍率（x2/x4/x8），点击开始即可。
- 首次使用会自动下载对应权重到缓存（并可复用本地 weights/）。

## 批处理（命令行）

将待处理图片放进 `inputs/` 目录，执行：

```bash
python main.py
```

- 默认使用 `weights/RealESRGAN_x4.pth`，结果保存到 `results/`。
- 如未准备权重，请先将权重文件放到 `weights/`，或使用上面的 Hugging Face 下载命令。

## 以库方式使用（Python）

```python
import torch
from PIL import Image
from RealESRGAN import RealESRGAN

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = RealESRGAN(device, scale=4)
model.load_weights('weights/RealESRGAN_x4.pth', download=False)

img = Image.open('inputs/lr_image.png').convert('RGB')
sr = model.predict(img)
sr.save('results/sr_image.png')
```

## 代码结构要点

- 推理入口与 API：
  - RealESRGAN 类与 `predict`/`load_weights`： [model.py](file:///home/newuser/llm/SuperResolution/RealESRGAN/model.py)
- WebUI（自动拉取权重 + 可视化）： [webui.py](file:///home/newuser/llm/SuperResolution/webui.py)
- 批处理示例： [main.py](file:///home/newuser/llm/SuperResolution/main.py)

## 注意

- GPU 推荐；在 CPU 上推理速度较慢。
- 大分辨率/高倍率会消耗更多显存与时间。
- 若 `main.py` 提示找不到权重，请确认 `weights/RealESRGAN_x?.pth` 已就位（WebUI 会自动下载，但命令行需你手动准备）。
