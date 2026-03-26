import gc
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM


class FlorenceOCR:
    def __init__(self):
        self.on_progress = None
        self.model = None
        self.processor = None
        self.model_id = "microsoft/Florence-2-base"
        # florence-2-base = 270MB — fits easily on your machine
        # swap to "microsoft/Florence-2-large" (800MB) for better quality

    def load(self):
        if self.model is not None:
            return

        if self.on_progress:
            self.on_progress("Loading Florence-2 (~270MB)...")

        # CPU is fine — model is tiny
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
            trust_remote_code=True,
        ).to(self.device)

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True,
        )

        # Set to eval mode — disables dropout, faster inference
        self.model.eval()

        if self.on_progress:
            self.on_progress("Florence-2 ready.")

    def unload(self):
        if self.model is not None:
            del self.model
            del self.processor
            self.model = None
            self.processor = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def run(self, image_path: str, mode: str) -> str:
        if self.on_progress:
            self.on_progress("Running Florence-2 OCR...")

        image = Image.open(image_path).convert("RGB")

        # Florence-2 uses special task tokens, not freeform prompts
        # <OCR>            → plain text extraction (Full Page OCR)
        # <OCR_WITH_REGION> → text + bounding boxes (Text Spotting)
        task_prompt = "<OCR>" if mode == "Full Page OCR" else "<OCR_WITH_REGION>"

        inputs = self.processor(
            text=task_prompt,
            images=image,
            return_tensors="pt"
        ).to(self.device, self.torch_dtype)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
            )

        # Decode — keep special tokens so processor can parse regions
        generated_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=False
        )[0]

        # Post-process converts raw output into clean text or structured dict
        result = self.processor.post_process_generation(
            generated_text,
            task=task_prompt,
            image_size=(image.width, image.height),
        )

        if mode == "Full Page OCR":
            # result is {"<OCR>": "extracted text here"}
            return result.get("<OCR>", "No text found").strip()
        else:
            # result is {"<OCR_WITH_REGION>": {"labels": [...], "quad_boxes": [...]}}
            ocr_result = result.get("<OCR_WITH_REGION>", {})
            labels = ocr_result.get("labels", [])
            if not labels:
                return "No text detected."
            # Return each detected text region on its own line
            return "\n".join(labels)