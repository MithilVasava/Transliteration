# ============================================================
# 🪶 Roman → Devanagari Transliteration GUI (LSTM version, Greedy decoding)
# ============================================================

import torch
import torch.nn as nn
import gradio as gr
import re

# ============================================================
# 1️⃣ Model Classes (must match your training setup)
# ============================================================
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, num_layers=2, dropout=0.3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, dropout=dropout)

    def forward(self, src, src_lens):
        embedded = self.embedding(src)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, cell) = self.lstm(packed)
        return hidden, cell


class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hidden_dim, num_layers=2, dropout=0.3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, input, hidden, cell):
        input = input.unsqueeze(1)
        embedded = self.embedding(input)
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        prediction = self.fc_out(output.squeeze(1))
        return prediction, hidden, cell


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def translate_greedy(self, src_tensor, src_len, max_len=30):
        """
        Greedy decoding: pick the highest-probability token at each step.
        """
        self.eval()
        with torch.no_grad():
            hidden, cell = self.encoder(src_tensor, src_len)
            input_token = torch.tensor([self.dev_stoi['<sos>']], device=self.device)
            result = []

            for _ in range(max_len):
                output, hidden, cell = self.decoder(input_token, hidden, cell)
                top1 = output.argmax(1)
                token_id = top1.item()

                if token_id == self.dev_stoi['<eos>']:
                    break
                result.append(token_id)
                input_token = top1

            tokens = [self.dev_itos[i] for i in result
                      if i not in [self.dev_stoi['<sos>'], self.dev_stoi['<eos>']]]
            return ''.join(tokens)

# ============================================================
# 2️⃣ Safe Unpickling for PyTorch ≥ 2.6
# ============================================================
torch.serialization.add_safe_globals([Encoder, Decoder, Seq2Seq])

# ============================================================
# 3️⃣ Device Selection (MPS → CUDA → CPU)
# ============================================================
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"📦 Using device: {device}")

# ============================================================
# 4️⃣ Load Model
# ============================================================
MODEL_PATH = "best_model.pt"
print("📦 Loading model...")
model = torch.load(MODEL_PATH, map_location=device, weights_only=False)
model.to(device)
model.eval()
model.device = device
print("✅ Model loaded successfully!")

# Extract vocab
roman_stoi = model.roman_stoi
dev_stoi = model.dev_stoi
dev_itos = model.dev_itos

# ============================================================
# 5️⃣ Token Handling (digits, punctuation, spaces)
# ============================================================
DEV_DIGIT_MAP = {
    "0": "०", "1": "१", "2": "२", "3": "३", "4": "४",
    "5": "५", "6": "६", "7": "७", "8": "८", "9": "९"
}

def preprocess_for_inference(txt: str):
    """
    Splits sentence into tokens while preserving digits, punctuation, and spaces.
    """
    tokens = re.findall(r"[a-zA-Z]+|[0-9]+|[^a-zA-Z0-9\s]|\s", txt)
    processed = []
    for t in tokens:
        if t.isdigit():
            processed.append("".join(DEV_DIGIT_MAP.get(ch, ch) for ch in t))
        elif t.isalpha():
            processed.append(("INFER", t.lower()))
        else:
            processed.append(t)
    return processed

# ============================================================
# 6️⃣ Inference Function (Greedy Decoding)
# ============================================================
def run_inference_lstm_greedy(text):
    model.eval()
    processed = preprocess_for_inference(text)
    result = []
    for token in processed:
        if isinstance(token, tuple) and token[0] == "INFER":
            roman_word = token[1]
            src_tensor = torch.tensor([[roman_stoi.get(c, roman_stoi["<unk>"]) for c in roman_word]], device=device)
            src_len = torch.tensor([len(roman_word)], device=device)
            devanagari = model.translate_greedy(src_tensor, src_len)
            result.append(devanagari)
        else:
            result.append(token)
    return "".join(result)

# ============================================================
# 7️⃣ Gradio Interface
# ============================================================
def predict_fn(text):
    if not text.strip():
        return "⚠️ Please enter a sentence."
    return run_inference_lstm_greedy(text)

description = """
## 🇮🇳 Hindi Transliteration GUI (Greedy Decoding)
Enter Romanized Hindi text and get the Devanagari transliteration instantly.  
✅ Greedy decoding for faster inference  
✅ Digits → Devanagari numerals  
✅ Preserves punctuation and spaces
"""

iface = gr.Interface(
    fn=predict_fn,
    inputs=gr.Textbox(
        label="Enter Romanized Hindi Sentence",
        placeholder="Example: mera desh india hai 2025!"
    ),
    outputs=gr.Textbox(label="Predicted Devanagari"),
    title="🪶 Roman → Devanagari Transliteration (LSTM — Greedy)",
    description=description,
    theme="default",
)

# ============================================================
# 8️⃣ Launch GUI
# ============================================================
if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860)
