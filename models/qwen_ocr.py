import ollama


class QwenOCR:
    def __init__(self):
        self.on_progress = None
        self.model_name = "qwen2.5vl:3b"

    def load(self):
        if self.on_progress:
            self.on_progress("Checking Qwen model...")
        try:
            ollama.show(self.model_name)
        except Exception:
            raise RuntimeError(
                f"Model '{self.model_name}' not found in Ollama.\n"
                f"Run in your terminal:\n"
                f"  ollama pull {self.model_name}"
            )
        if self.on_progress:
            self.on_progress("Qwen ready.")

    def unload(self):
        pass  # Ollama manages its own memory

    def run(self, image_path: str, mode: str) -> str:
        if self.on_progress:
            self.on_progress("Running Qwen OCR...")

        if mode == "Full Page OCR":
            prompt = "Please output only the text content from the image without any additional descriptions or formatting."
        else:
            prompt = "Spotting all the text in the image with line-level, and output in JSON format."

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        response = ollama.chat(
            model=self.model_name,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": [image_bytes],
            }]
        )
        return response.message.content