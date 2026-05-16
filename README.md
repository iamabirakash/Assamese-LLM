# Assamese <-> English Translator (IndicTrans2 + Gradio)

Production-ready Gradio app for Assamese-English translation using Hugging Face IndicTrans2 models.

## Features
- Assamese -> English and English -> Assamese translation
- Uses Hugging Face Transformers + IndicTrans2 models
- GPU/CPU auto device mapping
- Unicode Assamese script support (?, ?, ?, etc.)
- Real-time stats (character and word count)
- File upload support: `.txt`, `.pdf`
- Batch/chunk translation for long text
- Translation history (latest 10 items)
- Copy-to-clipboard button
- Swap language direction
- Error handling for empty input and model-load/network issues

## Models Used
- `ai4bharat/indictrans2-indic-en-dist-200M` (Indic -> English)
- `ai4bharat/indictrans2-en-indic-dist-200M` (English -> Indic)

Assamese language codes:
- Source/target Assamese: `asm_Beng`
- Source/target English: `eng_Latn`

## Requirements
- Python 3.9+
- pip

## Local Setup
1. Clone the repo and go to project folder.
2. Create and activate virtual environment.
3. Install dependencies.
4. Accept the gated IndicTrans2 model terms on Hugging Face.
5. Authenticate with Hugging Face.
6. Run app.

## Hugging Face Access
IndicTrans2 models are gated. Before the app can download them, open these model pages while logged in and accept the access terms:

- `https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M`
- `https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M`

Then authenticate locally using one of these methods.

### Option 1: CLI Login
```powershell
hf auth login
```

Paste a Hugging Face access token with read permission.

### Option 2: Environment Variable
```powershell
$env:HF_TOKEN="hf_your_token_here"
python app.py
```

For Hugging Face Spaces, add `HF_TOKEN` as a Space secret if the Space needs to load gated models.

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
hf auth login
python app.py
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
hf auth login
python app.py
```

Then open: `http://127.0.0.1:7860` or `http://localhost:7860`.

If the terminal shows `http://0.0.0.0:7860`, do not open that exact URL in your browser. Use `http://127.0.0.1:7860` instead.

## Hugging Face Spaces Deployment
1. Create a new Space:
- SDK: **Gradio**
- Python version: **3.10** (or 3.9+)

2. Push these files to the Space repo root:
- `app.py`
- `requirements.txt`
- `README.md`

3. Optional hardware:
- CPU works.
- For better speed, choose a GPU Space.

4. Space will auto-build and run.

## Notes
- First launch downloads model weights from Hugging Face and can take a few minutes.
- If network is blocked, app still opens and returns a clear model-loading error message.
- PDF extraction works for text-based PDFs; scanned-image PDFs need OCR (not included).

## Project Structure
- `app.py`: Gradio application and translation logic
- `requirements.txt`: Python dependencies
- `README.md`: setup and deployment docs
