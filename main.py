import os
from datetime import datetime
from pathlib import Path

import ms
import nc
import utils


def run_ms():
    now = datetime.now().strftime("%Y%m%d%H%M%S")

    # generate option
    max_new_tokens = 4096
    num_beam = 10

    result_path = "result"
    Path(result_path).mkdir(exist_ok=True)

    meta = f"{now}_{max_new_tokens}_{num_beam}"
    result_meta_path = os.path.join(result_path, meta)
    Path(result_meta_path).mkdir(exist_ok=True)

    loaded_files = utils.load_data_files()

    # prompt = "<OD>"
    prompt = "<OCR>"
    print(f"Start {prompt}")

    for image in loaded_files:
        data = ms.run(image, prompt, max_new_tokens, num_beam)
        image_filename = Path(image.filename).stem
        utils.save_result(image_filename, data, meta, prompt)

        if prompt == "<OD>":
            utils.postprocess_od_image(utils.image_dir, image_filename, meta, data)


def run_nc():
    now = datetime.now().strftime("%Y%m%d%H%M%S")
    meta = f"{now}"

    loaded_files = utils.load_data_files()

    for image in loaded_files:
        image_filename = Path(image.filename).stem
        output = nc.run(image)

        data = nc.parse_ocr_output(output)
        utils.save_result(image, image_filename, data, meta)
        nc.draw_bboxes(image, image_filename, data, meta)


if __name__ == "__main__":
    # run_ms()
    run_nc()