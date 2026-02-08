from PIL import Image
from schemas import PASSPORT_SCHEMA
import torch
def run_ocr(image: Image.Image, model, processor):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": f"""
Ты система распознавания паспортов.
Извлеки данные из изображения паспорта

{PASSPORT_SCHEMA}
"""
                }
            ]
        }
    ]

    inputs = processor(
        text=messages,
        images=[image],
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=512)

    result = processor.batch_decode(output, skip_special_tokens=True)[0]
    return result