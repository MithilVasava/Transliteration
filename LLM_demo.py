# ============================================================
# 🪶 Roman → Devanagari Transliteration using IndicTrans2 (LLM)
# ============================================================

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import gradio as gr
import re

# ============================================================
# 1️⃣ Load Pretrained Model
# ============================================================
MODEL_NAME = "ai4bharat/indictrans2-en-indic-1B"

print(f"📦 Loading pretrained model: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, trust_remote_code=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
print("✅ Model loaded successfully!")

# Optional: enable faster matmul on Apple Silicon / Ampere GPUs
torch.set_float32_matmul_precision("high")

# ============================================================
# 2️⃣ Digit Mapping + Text Normalization
# ============================================================
DEV_DIGIT_MAP = {
    "0": "०", "1": "१", "2": "२", "3": "३", "4": "४",
    "5": "५", "6": "६", "7": "७", "8": "८", "9": "९"
}

def preprocess_input(text):
    """Tokenizes text and preserves digits, punctuation, and spaces."""
    text = text.strip().lower()
    tokens = re.findall(r"[a-zA-Z]+|[0-9]+|[^a-zA-Z0-9\s]|\s", text)
    processed = []
    for t in tokens:
        if t.isdigit():
            processed.append("".join(DEV_DIGIT_MAP.get(ch, ch) for ch in t))
        elif t.isalpha():
            processed.append(("INFER", t))
        else:
            processed.append(t)
    return processed

# ============================================================
# 3️⃣ Transliteration Function (Greedy / Beam / Sampling)
# ============================================================
@torch.no_grad()
def transliterate_with_llm(sentence, decode_mode="Greedy", beam_width=3, temperature=1.0, top_p=1.0):
    """
    Roman → Devanagari transliteration using IndicTrans2 (Greedy / Beam / Sampling)
    """
    processed = preprocess_input(sentence)
    result = []

    src_lang = "eng_Latn"
    tgt_lang = "hin_Deva"

    for token in processed:
        if isinstance(token, tuple) and token[0] == "INFER":
            roman_word = token[1]

            # ✅ Correct IndicTrans2 format (no <2> tags)
            tagged_text = f"{src_lang} {tgt_lang} {roman_word}"

            inputs = tokenizer(
                tagged_text,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(device)

            gen_kwargs = dict(
                **inputs,
                max_length=40,
                use_cache=False,
            )

            # Select decoding strategy
            if decode_mode == "Greedy":
                outputs = model.generate(
                    **gen_kwargs,
                    num_beams=1,
                    do_sample=False
                )

            elif decode_mode == "Beam":
                outputs = model.generate(
                    **gen_kwargs,
                    num_beams=beam_width,
                    do_sample=False
                )

            else:  # Sampling mode
                outputs = model.generate(
                    **gen_kwargs,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_beams=1
                )

            translit = tokenizer.decode(outputs[0], skip_special_tokens=True)
            result.append(translit.strip())
        else:
            result.append(token)

    return "".join(result)

# ============================================================
# 4️⃣ Gradio GUI
# ============================================================
def predict_fn(text, decode_mode, beam_width, temperature, top_p):
    if not text.strip():
        return "Please enter Romanized Hindi text."
    return transliterate_with_llm(text, decode_mode, beam_width, temperature, top_p)



iface = gr.Interface(
    fn=predict_fn,
    inputs=[
        gr.Textbox(label="Enter Romanized Hindi"),
        gr.Radio(choices=["Greedy", "Beam", "Sampling"], value="Greedy", label="Decoding Mode"),
        gr.Slider(1, 10, value=3, step=1, label="Beam Width (for Beam Search)"),
        gr.Slider(0.1, 2.0, value=1.0, step=0.1, label="Temperature (for Sampling)"),
        gr.Slider(0.1, 1.0, value=1.0, step=0.05, label="Top-p (for Sampling)"),
    ],
    outputs=gr.Textbox(label="Predicted Devanagari Transliteration"),
    title="Roman → Devanagari Transliteration (IndicTrans2 LLM)",
    theme="default",
)

# ============================================================
# 5️⃣ Launch GUI
# ============================================================
if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860)
