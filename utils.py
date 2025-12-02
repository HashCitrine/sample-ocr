import json
import os
from pathlib import Path

import cv2
from PIL import Image
from pdf2image import convert_from_path

base_dir = "data"
image_dir = os.path.join(base_dir, "images")


def convert_pdf_to_images(data_path):
    # data 디렉토리의 모든 파일을 처리
    for file_path in data_path.iterdir():
        if file_path.is_file():
            # 파일 확장자 확인
            file_extension: str = file_path.suffix.lower()

            if 'pdf' in file_extension:
                pdf_to_images(file_path, image_dir)


def load_data_files(convert: bool = False):
    """
    data 경로의 파일들을 하나씩 읽어와서 ImageFile.ImageFile 객체의 리스트로 반환하는 메서드
    """
    data_path = Path(base_dir)
    image_files = []

    # PIL이 지원하는 이미지 확장자
    supported_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.tif', '.webp'}

    if not data_path.exists():
        print(f"Not Found Base Directory : {base_dir}")
        return image_files

    if convert:
        convert_pdf_to_images(data_path)

    for file_path in Path(image_dir).iterdir():
        if file_path.is_file():
            # 파일 확장자 확인
            file_extension: str = file_path.suffix.lower()

            if file_extension in supported_extensions:
                try:
                    # 파일을 바이너리 모드로 열어서 ImageFile 객체 생성
                    # file_handle = open(file_path, 'rb')
                    # image_file = ImageFile.ImageFile(file_handle)
                    image_file = Image.open(file_path)

                    # ImageFile 객체에 파일 정보 저장
                    # image_file.fp = file_handle  # 파일 핸들 참조 유지
                    # image_file.filename = str(file_path)  # 파일명 저장

                    image_files.append(image_file)
                    print(f"Loaded : {file_path.name}")

                except Exception as e:
                    print(f"Failed Load {file_path.name}: {e}")
                    # 파일 핸들이 열려있다면 닫기
                    # if 'file_handle' in locals():
                    #     file_handle.close()
            else:
                print(f"Not Available ext: {file_path.name} (ext: {file_extension})")

    return image_files


def save_result(image, prompt, parsed_answer, meta):
    # Save result as JSON file
    # Extract filename without extension
    image_filename = Path(image.filename).stem
    result_dir = Path(os.path.join(meta, "result", ))
    result_dir.mkdir(exist_ok=True)

    json_filename = f"{prompt}_{image_filename}.json"
    json_path = result_dir / json_filename

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(parsed_answer, f, ensure_ascii=False, indent=2)

    print(f"Result saved to: {json_path}")


def pdf_to_images(pdf_path, output_folder):
    pdf_path = Path(pdf_path)
    file_name = pdf_path.stem  # 확장자 제외한 파일명

    # PDF 파일을 이미지로 변환 (dpi 조정 가능)
    images = convert_from_path(str(pdf_path))

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    saved_image_paths = []
    for i, image in enumerate(images):
        new_image_name = f'{file_name}_{i + 1}.png'
        image_path = output_folder / new_image_name
        image.save(image_path, 'PNG')
        saved_image_paths.append(str(image_path))

    return saved_image_paths


def postprocess_od_image(image_dir, image_name, meta, data):
    if isinstance(data, str):
        data = json.loads(data)

    postprocess_path = "postprocess"
    save_path = os.path.join(meta, postprocess_path)

    Path(meta).mkdir(exist_ok=True)
    Path(save_path).mkdir(exist_ok=True)

    # 원본 이미지 불러오기
    image_path = os.path.join(image_dir, f"{image_name}.png")
    print(f"image_path: {image_path}")
    image = cv2.imread(image_path)

    # 모델 결과 추출
    bboxes = data['<OD>']['bboxes']
    labels = data['<OD>']['labels']

    # 좌표를 정수형으로 변환하고 이미지에 박스와 라벨 표시
    for bbox, label in zip(bboxes, labels):
        xmin, ymin, xmax, ymax = map(int, bbox)
        cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color=(0, 255, 0), thickness=2)
        cv2.putText(image, label, (xmin, ymin - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # 결과 이미지 저장 혹은 화면 출력
    save_path = os.path.join(save_path, f"{image_name}.png")
    print(f"postprocess save_path: {save_path}")
    cv2.imwrite(save_path, image)
    # cv2.imshow("Detected Objects", image)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
