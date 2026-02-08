import torch
from PIL import Image
from schemas import PASSPORT_SCHEMA


def run_ocr(image: Image.Image, model, processor) -> str:
    """
    OCR через Qwen2-VL.
    Возвращает JSON-строку.
    """

    prompt = f"""
<|image_pad|>
Ты система распознавания паспортов.

Извлеки данные из изображения паспорта.
Верни результат СТРОГО в формате JSON.
Если поле не найдено — верни null.

Схема:
{PASSPORT_SCHEMA}
"""

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False
        )

    result = processor.batch_decode(
        output,
        skip_special_tokens=True
    )[0]

    return result
