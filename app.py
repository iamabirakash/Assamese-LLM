from __future__ import annotations

import gradio as gr
import torch
from pypdf import PdfReader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

import os
from pathlib import Path
from typing import List, Tuple


ASM_TO_ENG_MODEL = "ai4bharat/indictrans2-indic-en-dist-200M"
ENG_TO_ASM_MODEL = "ai4bharat/indictrans2-en-indic-dist-200M"
SRC_ASM = "asm_Beng"
SRC_ENG = "eng_Latn"
TGT_ENG = "eng_Latn"
TGT_ASM = "asm_Beng"
MAX_CHARS_PER_CHUNK = 1400


def get_device() -> Tuple[str, int]:
    if torch.cuda.is_available():
        return "cuda", 0
    return "cpu", -1


def get_server_name() -> str:
    configured_name = os.environ.get("GRADIO_SERVER_NAME")
    if configured_name:
        return configured_name
    if os.environ.get("SPACE_ID"):
        return "0.0.0.0"
    return "127.0.0.1"


def get_hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def load_translator(model_name: str, device_name: str, device_id: int):
    token = get_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        token=token,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        token=token,
    )
    if device_name == "cuda":
        model = model.to("cuda")
    return pipeline(
        task="translation",
        model=model,
        tokenizer=tokenizer,
        device=device_id,
    )


DEVICE_NAME, DEVICE_ID = get_device()
PIPE_ASM_TO_ENG = None
PIPE_ENG_TO_ASM = None
LOAD_ERRORS = {}


def get_translation_pipeline(source_lang: str, target_lang: str):
    global PIPE_ASM_TO_ENG, PIPE_ENG_TO_ASM

    if source_lang == SRC_ASM and target_lang == TGT_ENG:
        if PIPE_ASM_TO_ENG is None:
            PIPE_ASM_TO_ENG = load_translator(ASM_TO_ENG_MODEL, DEVICE_NAME, DEVICE_ID)
        return PIPE_ASM_TO_ENG

    if source_lang == SRC_ENG and target_lang == TGT_ASM:
        if PIPE_ENG_TO_ASM is None:
            PIPE_ENG_TO_ASM = load_translator(ENG_TO_ASM_MODEL, DEVICE_NAME, DEVICE_ID)
        return PIPE_ENG_TO_ASM

    raise ValueError("Unsupported language direction selected.")


def split_into_chunks(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> List[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    chunks: List[str] = []
    current = ""
    for ln in lines:
        candidate = ln if not current else f"{current}\n{ln}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(ln) <= max_chars:
                current = ln
            else:
                for i in range(0, len(ln), max_chars):
                    chunks.append(ln[i : i + max_chars])
                current = ""
    if current:
        chunks.append(current)
    return chunks


def run_translation(text: str, source_lang: str, target_lang: str) -> str:
    if not text or not text.strip():
        return "Please enter text to translate."

    text = text.strip()
    chunks = split_into_chunks(text)
    if not chunks:
        return "Please enter text to translate."

    try:
        pipe = get_translation_pipeline(source_lang, target_lang)
    except Exception as exc:
        return (
            "Model could not be loaded from Hugging Face.\n"
            "IndicTrans2 is gated, so your Hugging Face account must have accepted the model terms.\n"
            "Then authenticate locally with `hf auth login` or set the `HF_TOKEN` environment variable.\n\n"
            f"Technical details: {exc}"
        )

    translated_parts: List[str] = []
    batch_size = 8
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        outputs = pipe(
            batch,
            src_lang=source_lang,
            tgt_lang=target_lang,
            max_length=512,
            clean_up_tokenization_spaces=True,
        )
        translated_parts.extend([item["translation_text"] for item in outputs])

    return "\n".join(translated_parts).strip()


def extract_text_from_file(file_obj) -> str:
    if file_obj is None:
        return ""
    file_path = Path(file_obj.name)
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        return Path(file_path).read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    return ""


def compute_stats(text: str) -> str:
    text = text or ""
    chars = len(text)
    words = len(text.split())
    return f"Characters: {chars} | Words: {words}"


def swap_languages(src_label: str, tgt_label: str, src_text: str, out_text: str):
    return tgt_label, src_label, out_text, src_text


def translate_and_update(
    text: str,
    src_label: str,
    tgt_label: str,
    history: List[dict] | None,
):
    label_to_code = {
        "Assamese (as)": SRC_ASM,
        "English (en)": SRC_ENG,
    }
    src_code = label_to_code[src_label]
    tgt_code = label_to_code[tgt_label]
    translated = run_translation(text, src_code, tgt_code)

    history = history or []
    if text and text.strip():
        history.append(
            {
                "source_lang": src_label,
                "target_lang": tgt_label,
                "input": text.strip(),
                "output": translated,
            }
        )

    history_md = "\n\n".join(
        [
            f"### {idx + 1}. {item['source_lang']} -> {item['target_lang']}\n"
            f"**Input:**\n{item['input']}\n\n"
            f"**Output:**\n{item['output']}"
            for idx, item in enumerate(history[-10:])
        ]
    )
    return translated, compute_stats(text), compute_stats(translated), history, history_md


def load_file_to_input(file_obj):
    text = extract_text_from_file(file_obj)
    if not text:
        return "", "Could not extract text from file. Use .txt or text-based .pdf."
    return text, f"Loaded {len(text)} characters from file."


with gr.Blocks(title="Assamese <-> English Translator") as app:
    gr.Markdown(
        """
        # Assamese <-> English Translator
        High-quality translation using Hugging Face IndicTrans2 models.
        """
    )

    with gr.Row():
        src_lang = gr.Dropdown(
            choices=["Assamese (as)", "English (en)"],
            value="Assamese (as)",
            label="Source Language",
        )
        tgt_lang = gr.Dropdown(
            choices=["English (en)", "Assamese (as)"],
            value="English (en)",
            label="Target Language",
        )
        swap_btn = gr.Button("Swap Languages")

    input_text = gr.Textbox(
        label="Input Text",
        lines=8,
        placeholder="Type Assamese text here (e.g., \u0986\u09aa\u09cb\u09a8\u09be\u09f0 \u09a8\u09be\u09ae \u0995\u09bf?)",
    )
    input_stats = gr.Markdown(value="Characters: 0 | Words: 0")

    with gr.Row():
        file_input = gr.File(
            label="Upload .txt or .pdf (optional)",
            file_types=[".txt", ".pdf"],
            file_count="single",
        )
        file_status = gr.Markdown()

    with gr.Row():
        translate_btn = gr.Button("Translate", variant="primary")
        clear_btn = gr.Button("Clear")

    output_text = gr.Textbox(label="Translation Output", lines=8, interactive=False)
    output_stats = gr.Markdown(value="Characters: 0 | Words: 0")
    copy_btn = gr.Button("Copy Translation")
    copy_status = gr.Markdown()

    gr.Examples(
        examples=[
            ["\u0986\u09aa\u09cb\u09a8\u09be\u09f0 \u09a8\u09be\u09ae \u0995\u09bf?"],
            ["\u09ae\u0987 \u09ad\u09be\u09b2 \u0986\u099b\u09cb\u0981\u0964"],
            ["\u09ae\u09cb\u09f0 \u0985\u09b8\u09ae \u0985\u09a4\u09bf \u09b8\u09c1\u09a8\u09cd\u09a6\u09f0\u0964"],
        ],
        inputs=input_text,
    )

    history_state = gr.State([])
    history_md = gr.Markdown(label="Translation History")

    input_text.change(fn=compute_stats, inputs=input_text, outputs=input_stats)
    file_input.change(fn=load_file_to_input, inputs=file_input, outputs=[input_text, file_status])

    translate_btn.click(
        fn=translate_and_update,
        inputs=[input_text, src_lang, tgt_lang, history_state],
        outputs=[output_text, input_stats, output_stats, history_state, history_md],
    )
    input_text.submit(
        fn=translate_and_update,
        inputs=[input_text, src_lang, tgt_lang, history_state],
        outputs=[output_text, input_stats, output_stats, history_state, history_md],
    )

    swap_btn.click(
        fn=swap_languages,
        inputs=[src_lang, tgt_lang, input_text, output_text],
        outputs=[src_lang, tgt_lang, input_text, output_text],
    )

    copy_btn.click(
        fn=lambda txt: "Copied translation to clipboard.",
        inputs=output_text,
        outputs=copy_status,
        js="(txt) => { navigator.clipboard.writeText(txt || ''); return 'Copied translation to clipboard.'; }",
    )

    clear_btn.click(
        fn=lambda: ("", "Characters: 0 | Words: 0", "", "Characters: 0 | Words: 0", [], "", ""),
        outputs=[input_text, input_stats, output_text, output_stats, history_state, history_md, file_status],
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    app.queue().launch(
        server_name=get_server_name(),
        server_port=port,
        theme=gr.themes.Soft(),
        show_error=True,
    )
