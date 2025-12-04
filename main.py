import os
from datetime import datetime
from pathlib import Path

import ms
import nc
import utils

if __name__ == "__main__":
    now = datetime.now().strftime("%Y%m%d%H%M%S")

    # generate option
    max_new_tokens = 4096
    num_beam = 10

    meta = f"{now}_{max_new_tokens}_{num_beam}"
    result_meta_path = os.path.join(meta)
    Path(result_meta_path).mkdir(exist_ok=True)

    loaded_files = utils.load_data_files()

    prompt = "<OD>"
    # prompt = "<OCR>"
    # prompt = "<OCR_WITH_REGION>"
    # detail = "Identify tables, Some Korean and English Description.Numerical data in drawings"
    # detail = ""
    print(f"Start {prompt}")

    for step, image in enumerate(loaded_files):
        data = ms.run(image, prompt, max_new_tokens, num_beam, step)
        image_filename = Path(image.filename).stem
        utils.save_result(image, prompt, data, meta)

        if prompt == "<OD>":
            utils.postprocess_od_image(utils.image_dir, image_filename, meta, data)

# if __name__ == "__main__":
#     now = datetime.now().strftime("%Y%m%d%H%M%S")
#     meta = f"{now}"
#
#     loaded_files = utils.load_data_files()
#     # image = loaded_files[0]
#
#     for image in loaded_files:
#         image_filename = Path(image.filename).stem
#         output = nc.run(image)
#
#         # print(json_data)
#         data = nc.parse_ocr_output(output)
#         utils.save_result(image, image_filename, data, meta)
#         nc.draw_bboxes(image, image_filename, data, meta)
