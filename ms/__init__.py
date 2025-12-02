import torch
from PIL import ImageFile
from transformers import AutoProcessor, AutoModelForCausalLM


def run(image: ImageFile.ImageFile, prompt, max_new_tokens=4096, num_beams=3):
    model = "microsoft/Florence-2-large"

    device = "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device : {device}")

    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model,
        torch_dtype=torch_dtype,
        trust_remote_code=True
    ).to(device)

    processor = AutoProcessor.from_pretrained(
        model,
        trust_remote_code=True
    )

    inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, torch_dtype)

    print(f"try : {image.filename}")
    generated_ids = model.generate(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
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

    print(parsed_answer)
    return parsed_answer
