import os
import time
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
from transformers import AutoProcessor, AutoModelForCausalLM

os.environ['AWS_ACCESS_KEY_ID'] = 'minioadmin'
os.environ['AWS_SECRET_ACCESS_KEY'] = 'minioadmin'
os.environ['MLFLOW_S3_ENDPOINT_URL'] = 'http://localhost:8900'

model_id = "microsoft/Florence-2-large"

mlflow.set_tracking_uri("http://192.168.50.45:8950")
mlflow.set_experiment(model_id)
mlflow.pytorch.autolog()


def run(image, prompt, max_new_tokens=4096, num_beams=3, step=0):
    image_filename = Path(image.filename).stem

    device = "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch_dtype = torch.float16 if "cuda" in device else torch.float32
    print(f"device : {device}, torch_dtype : {torch_dtype}")

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        attn_implementation="sdpa"
    ).to(device)

    # mlflow.pytorch.log_model(model, model_id.replace("/", "-"))
    mlflow.log_param("model_name", model_id)
    mlflow.log_param("device", device)
    mlflow.log_param("torch_dtype", torch_dtype)
    mlflow.log_param("max_new_tokens", max_new_tokens)
    mlflow.log_param("num_beams", num_beams)

    start_time = time.time()
    print(f"Prompt : {prompt}")
    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=True,
        cache_dir="./cache"
    )

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt"
    ).to(device, torch_dtype)

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        do_sample=False
    )

    generated_text = processor.batch_decode(
        generated_ids, skip_special_tokens=False
    )[0]
    parsed_answer = processor.post_process_generation(
        generated_text,
        task=prompt,
        image_size=(image.width, image.height)
    )

    # 메트릭 로깅
    inference_time = time.time() - start_time

    mlflow.log_metric(f"{sanitize_mlflow_name(image_filename)}_inference_time", inference_time, step=step)
    mlflow.log_text(generated_text, f"{prompt}_{image_filename}")

    print(parsed_answer)
    return parsed_answer


def sanitize_mlflow_name(data: str) -> str:
    import re
    # MLflow 허용 문자: alphanumerics, _, -, ., space, :, /
    allowed_pattern = r'[a-zA-Z0-9_.\- :/]+'
    # 비허용 문자를 _로 치환하고, 연속 _ 제거, 앞뒤 _ 제거
    sanitized = re.sub(r'[^a-zA-Z0-9_.\- :/]', '_', data)
    sanitized = re.sub(r'_+', '_', sanitized)  # 연속된 _를 하나로
    sanitized = re.sub(r'^_+|_+$', '', sanitized)  # 앞뒤 _ 제거
    sanitized = sanitized.strip()  # 앞뒤 공백 제거
    return sanitized if sanitized else 'unnamed'
