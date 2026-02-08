import os

#Подставляем свой токен сразу, чтобы Transformers видел его
os.environ["HF_TOKEN"] = ""

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
import torch

MODEL_NAME = "Qwen/Qwen2-VL-7B-Instruct"

def load_model():
    print("Загружаем модель с Hugging Face")
    
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME,
        use_auth_token=os.environ["HF_TOKEN"]
    )
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16, 
        device_map="auto",
        use_auth_token=os.environ["HF_TOKEN"]
    )
    
    model.eval()
    print("Модель загружена")
    return model, processor