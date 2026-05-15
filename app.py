import gradio as gr
from transformers import pipeline

translator = None
model_load_error = None

try:
    translator = pipeline("translation_assamese_to_english", model="ai4bharat/indictrans2-en-indic")
except Exception as exc:
    model_load_error = str(exc)


def assamese_to_english(text):
    if not text or text.strip() == "":
        return "Please enter some Assamese text to translate."

    if translator is None:
        return (
            "Model could not be loaded. Check internet access to Hugging Face and retry.\n\n"
            f"Error: {model_load_error}"
        )

    results = translator(text, max_length=512)
    return results[0]["translation_text"]


interface = gr.Interface(
    fn=assamese_to_english,
    inputs=gr.Textbox(label="Assamese Text", placeholder="Type or paste Assamese text here...", lines=5),
    outputs=gr.Textbox(label="English Translation", lines=5),
    title="Assamese to English Translator",
    description="Translate Assamese language text to English using AI. Built with Hugging Face Transformers.",
    examples=[
        ["?????? ??? ???"],
        ["?? ??? ????"],
        ["???????"],
    ],
)

if __name__ == "__main__":
    interface.launch()
