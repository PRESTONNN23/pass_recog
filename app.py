from PIL import Image
import gradio as gr
from model import load_model
from inference import run_ocr

#Загружаем модель
model, processor = load_model()

def process(image):
    image = Image.fromarray(image)
    result = run_ocr(image, model, processor)
    return result

ui = gr.Interface(
    fn=process,
    inputs=gr.Image(type="numpy", label="Загрузите паспорт"),
    outputs=gr.Textbox(label="Результат (JSON)"),
    title="Passport OCR (VLM)",
    description="Распознавание паспортов с помощью Vision-Language Model Qwen2-VL"
)

if __name__ == "__main__":
    ui.launch()
