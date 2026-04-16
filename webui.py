import os
from PIL import Image
import gradio as gr
from RealESRGAN import RealESRGAN
from huggingface_hub import hf_hub_download

# Define model configurations matching those in RealESRGAN/model.py
HF_MODELS = {
    2: dict(
        repo_id='sberbank-ai/Real-ESRGAN',
        filename='RealESRGAN_x2.pth',
    ),
    4: dict(
        repo_id='sberbank-ai/Real-ESRGAN',
        filename='RealESRGAN_x4.pth',
    ),
    8: dict(
        repo_id='sberbank-ai/Real-ESRGAN',
        filename='RealESRGAN_x8.pth',
    ),
}

def load_real_esrgan_model(scale):
    print(f"Loading RealESRGAN OpenVINO model with scale {scale}...")
    model = RealESRGAN(scale=scale)
    
    # Ensure weights directory exists
    os.makedirs('weights', exist_ok=True)
    
    config = HF_MODELS.get(scale)
    if not config:
        raise ValueError(f"Unsupported scale: {scale}")

    # Check local OpenVINO weights first
    ov_filename = config['filename'].replace('.pth', '.xml')
    local_weights_path = f"weights/{ov_filename}"
    
    if not os.path.exists(local_weights_path):
        raise FileNotFoundError(f"OpenVINO model not found at {local_weights_path}. Please convert PyTorch models to OpenVINO first.")
        
    print(f"Using local OpenVINO weights: {local_weights_path}")
            
    model.load_weights(local_weights_path)
    return model

def process_image(image, scale):
    if image is None:
        return None
    
    try:
        model = load_real_esrgan_model(int(scale))
        # Predict returns a PIL Image
        sr_image = model.predict(image)
        return sr_image
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise gr.Error(f"Error processing image: {e}")

# Gradio Interface
with gr.Blocks(title="Real-ESRGAN WebUI") as demo:
    gr.Markdown("""
    # 🖼️ Real-ESRGAN 图片超分辨率 WebUI
    
    基于 [Real-ESRGAN](https://github.com/ai-forever/Real-ESRGAN) 的超分工具。
    支持 x2, x4, x8 倍率放大。首次使用会自动下载模型权重。
    """)
    
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="上传图片 (Input Image)")
            scale_slider = gr.Radio(
                choices=[2, 4, 8], 
                value=4, 
                label="放大倍率 (Scale)",
                info="倍率越高，图片越大，但可能引入伪影 (Higher scale = larger image but potential artifacts)."
            )
            process_btn = gr.Button("🚀 开始超分 (Start Upscaling)", variant="primary")
        
        with gr.Column():
            output_img = gr.Image(type="pil", label="超分结果 (Output Image)")
            
    with gr.Accordion("关于 (About)", open=False):
        gr.Markdown("""
        - **x2**: 2倍放大，速度最快。
        - **x4**: 4倍放大，平衡速度与细节 (默认)。
        - **x8**: 8倍放大，极大提升分辨率，计算量大。
        """)

    process_btn.click(
        fn=process_image,
        inputs=[input_img, scale_slider],
        outputs=output_img
    )

if __name__ == "__main__":
    print("Starting WebUI on port 7860...")
    demo.launch(server_name="0.0.0.0", server_port=7860)
