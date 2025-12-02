import json
import os
from pathlib import Path

import torch
from PIL import ImageDraw, ImageFont
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration


def run(image, max_new_tokens=4096):
    model_name = "NCSOFT/VARCO-VISION-2.0-1.7B-OCR"
    print("Load Model")
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_name)

    # image = Image.open("file:///path/to/image.jpg")

    # Image upscaling for OCR performance boost
    w, h = image.size
    target_size = 2304
    if max(w, h) < target_size:
        scaling_factor = target_size / max(w, h)
        new_w = int(w * scaling_factor)
        new_h = int(h * scaling_factor)
        image = image.resize((new_w, new_h))

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "<ocr>"},
            ],
        },
    ]

    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device, torch.float16)

    print(model.device)
    print("Generate")
    generate_ids = model.generate(
        **inputs,
        # max_new_tokens=1024
        max_new_tokens=max_new_tokens
    )
    generate_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generate_ids)
    ]
    output = processor.decode(generate_ids_trimmed[0], skip_special_tokens=False)
    print(output)

    return output


def postprocess_output(output):
    chars = re.findall(r'<char>(.*?)</char>', output)
    bboxes = re.findall(r'<bbox>(.*?)</bbox>', output)

    result = []
    for c, box in zip(chars, bboxes):
        coords = list(map(float, box.split(',')))
        result.append({"char": c, "bbox": coords})

    # json_output = json.dumps(result, ensure_ascii=False, indent=2)
    return result


def remade_json(json_data):
    # 문자열인 경우 파싱
    if isinstance(json_data, str):
        json_data = json.loads(json_data)

    # 텍스트와 바운딩박스를 분리해 리스트 생성
    bboxes = [item["bbox"] for item in json_data]
    labels = [item["char"] for item in json_data]

    # 원하는 형태의 JSON 구조 생성
    final_json = {
        "<OD>": {
            "bboxes": bboxes,
            "labels": labels
        }
    }

    result = json.dumps(final_json, ensure_ascii=False, indent=2)
    return result


def draw_boxes_on_image(image, json_data, meta):
    if isinstance(json_data, str):
        json_data = json.loads(json_data)

    postprocess_path = "postprocess"
    save_path = os.path.join(meta, postprocess_path)
    Path(meta).mkdir(exist_ok=True)
    Path(save_path).mkdir(exist_ok=True)

    # JSON 데이터 예: [{"char": "A", "bbox": [0.1, 0.2, 0.3, 0.4]}, ...]
    draw = ImageDraw.Draw(image)
    w, h = image.size

    # 기본 폰트 로드 (환경에 맞게 경로 수정 가능)
    font = ImageFont.load_default()

    for item in json_data:
        char = item["char"]
        bbox = item["bbox"]  # [x1, y1, x2, y2], 비율 좌표라 가정

        # 비율 -> 픽셀 좌표 변환
        x1, y1, x2, y2 = [int(coord * w) for coord in bbox[:2]] + [int(coord * h) for coord in bbox[2:]]

        # PIL bbox는 (x1, y1, x2, y2) 순서로 사용
        draw.rectangle([(x1, y1), (x2, y2)], outline="red", width=2)

        # 문자 그리기 (좌상단에)
        draw.text((x1, y1), char, fill="red", font=font)

    image.save(save_path)


import re
from typing import List, Tuple


def parse_ocr_output(model_output: str) -> List[Tuple[str, float, float, float, float]]:
    """
    VARCO-VISION OCR 출력을 [(text, x1, y1, x2, y2), ...] 형태로 파싱

    Args:
        model_output: 모델의 raw 출력 문자열

    Returns:
        List[Tuple[str, float, float, float, float]]: 텍스트와 정규화된 바운딩박스 좌표
    """
    ocr_results = []

    # 방법1: <char><bbox> 태그 형식 파싱 (HuggingFace 공식 형식)
    char_pattern = r'<char>(.*?)</char><bbox>([\d.,\s]+)</bbox>'
    matches = re.findall(char_pattern, model_output, re.DOTALL)

    for text, bbox_str in matches:
        coords = [float(c.strip()) for c in bbox_str.split(',')[:4]]
        if len(coords) == 4:
            ocr_results.append((text.strip(), *coords))

    # 방법2: 공백 없는 텍스트+좌표 형식 파싱 (실제 출력에서 자주 발생)
    if not ocr_results:
        lines = model_output.strip().split('\n')
        for line in lines:
            line = line.strip()
            if not line or '0.' not in line:
                continue

            # '0.'를 기준으로 텍스트와 좌표 분리
            idx = line.find('0.')
            if idx == -1:
                continue

            text = line[:idx].strip()
            coords_str = line[idx:]
            coords = [c.strip() for c in coords_str.split(',')[:4]]

            try:
                coords_float = [float(c) for c in coords]
                if len(coords_float) == 4:
                    ocr_results.append((text, *coords_float))
            except ValueError:
                continue

    return ocr_results


def draw_bboxes(image, image_filename, ocr_results, meta):
    """
    image_path: 입력 이미지 경로
    ocr_results: [(text, x1, y1, x2, y2), ...] 정규화 좌표 또는 픽셀 좌표
    output_path: 바운딩 박스 그려진 이미지 저장 경로
    """

    postprocess_path = "postprocess"
    save_path = os.path.join(meta, postprocess_path)
    Path(meta).mkdir(exist_ok=True)
    Path(save_path).mkdir(exist_ok=True)

    save_path = os.path.join(save_path, f"{image_filename}.png")

    draw = ImageDraw.Draw(image)
    w, h = image.size

    # try:
    #     # 한글 폰트가 필요시 별도 설정 가능
    #     font = ImageFont.truetype("NanumGothic.ttf", 24)
    # except:
    font = ImageFont.load_default()

    for (text, x1, y1, x2, y2) in ocr_results:
        # 좌표가 정규화 범위라면 픽셀 좌표로 변환
        x_start, y_start = int(x1 * w), int(y1 * h)
        x_end, y_end = int(x2 * w), int(y2 * h)

        draw.rectangle([x_start, y_start, x_end, y_end], outline="yellow", width=2)
        draw.text((x_start, y_start - 20), text, fill="blue", font=font)

    image.save(save_path)
