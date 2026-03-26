# OCRLab — Multi-Model Desktop OCR

A desktop OCR application supporting multiple vision-language models with easy model switching, background inference, and memory-efficient model management.

## Features

- **Two OCR backends**: Qwen 2.5 VL 3B (via Ollama) and Florence-2 (local HuggingFace)
- **Two extraction modes**: Full Page OCR (plain text) and Text Spotting (line-by-line)
- **Responsive UI**: Background threading keeps UI responsive during 30+ second inference
- **Memory management**: Unloads inactive models to avoid RAM issues when switching
- **Live progress**: Real-time status updates during model loading and inference

## Requirements

- Python 3.10+
- Ollama daemon (for Qwen backend)

## Quick Start

1. **Clone the repo**

   ```bash
   git clone https://github.com/BrahimJd/OCRLab.git
   cd OCRLab
   ```

2. **Create virtual environment**

   ```bash
   python -m venv .venv
   ```

   Activate it:

   - **Linux/macOS**: `source .venv/bin/activate`
   - **Windows**: `.venv\Scripts\activate`

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Pull Qwen model** (if using Qwen)

   ```bash
   ollama pull qwen2.5vl:3b
   ```

   Florence-2 (~270MB) downloads automatically on first run.

5. **Run the app**
   ```bash
   python ui/app.py
   ```

## Usage

1. Click **Choose Image** and select a PNG or JPEG
2. Select a model (Qwen or Florence-2)
3. Select extraction mode (Full Page OCR or Text Spotting)
4. Click **Extract Text** and wait for results
5. Copy results or save them

## Architecture

### Threading Model

Inference runs in a background `QThread` so the UI stays responsive:

```
Main Thread (UI)  ←→  Worker Thread (Inference)
   Button clicks        Model.load()
   Status updates  ←    Model.run()
   Result display  ←    Model.unload()
```

Signals bridge the threads safely without blocking.

### Model Adapter Pattern

Both models implement the same interface:

```python
class ModelAdapter:
    def load(self):          # Load weights to device
    def run(image, mode):    # Run inference
    def unload(self):        # Free memory
    on_progress:             # Status callback
```

This lets you swap backends without changing UI code.

### Backends

**QwenOCR (Ollama)**

- Sends image + prompt to Ollama daemon
- Ollama manages model weights, quantization, caching
- Fast on CPU (3B model is lightweight)
- File: `models/qwen_ocr.py`

**FlorenceOCR (HuggingFace)**

- Downloads weights (~270MB) on first run
- Uses task tokens (`<OCR>`, `<OCR_WITH_REGION>`) instead of freeform prompts
- Processor handles preprocessing and output parsing
- File: `models/florence_ocr.py`

## Project Structure

```
OCRLab/
├── ui/
│   ├── app.py              # PySide6 UI + QThread worker
│   └── __init__.py
├── models/
│   ├── qwen_ocr.py         # Qwen adapter (Ollama)
│   ├── florence_ocr.py     # Florence-2 adapter (HuggingFace)
│   └── __init__.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Troubleshooting

**"Model not found in Ollama"**

```bash
ollama pull qwen2.5vl:3b
```

**First Florence-2 load is slow**

- Downloads ~270MB on first run; subsequent loads are fast (cached)

**Out of memory**

- Both models loaded simultaneously can exceed RAM on constrained hardware
- Wait for inference to finish before switching models

**Ollama daemon not running**

```bash
ollama serve
```

## Tips

- **Florence-2-large** (800MB) is more accurate; swap in `models/florence_ocr.py`
- **Text Spotting** works better on documents with distinct text regions
- **Full Page OCR** better for mixed layouts (paragraphs, tables)
- Try both models on your test images to compare speed/accuracy
