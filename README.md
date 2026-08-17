# Technical Report: Roman-to-Devanagari Hindi Transliteration System

## Executive Summary

This report provides a detailed technical analysis of the **Roman Hindi → Devanagari Hindi Transliteration** project codebase. The goal of this repository is to convert phonetically written Romanized Hindi text (e.g., `"namaste"`, `"bharat"`, `"aap kaise hain"`) into accurately formatted Devanagari Hindi script (e.g., `"नमस्ते"`, `"भारत"`, `"आप कैसे हैं"`).

The project explores multiple neural architectures ranging from custom sequence-to-sequence (Seq2Seq) models to state-of-the-art pretrained multilingual foundation LLMs:
1. **Custom Recurrent Neural Networks (LSTM Encoder-Decoder)**
2. **Character-Level Transformer Seq2Seq Models**
3. **Pretrained Foundation LLMs (`AI4Bharat IndicTrans2-1B`)**

---

## 1. System Architecture & Model Implementations

```mermaid
graph TD
    A["Input Text (Roman Hindi / Numbers / Punctuation)"] --> B["Tokenization & Normalization Routine"]
    B --> C1["LSTM Seq2Seq Model (best_model.pt)"]
    B --> C2["Transformer Seq2Seq Model (best_transformer.pth)"]
    B --> C3["IndicTrans2 1B Model (ai4bharat)"]
    C1 --> D1["Greedy Decoding"]
    C2 --> D2["Greedy / Beam Search Decoding"]
    C3 --> D3["Greedy / Beam / Sampling Decoding"]
    D1 --> E["Devanagari Output + Preserved Numerals/Punctuation"]
    D2 --> E
    D3 --> E
```

### 1.1 Custom LSTM Encoder-Decoder ([LSTM_demo_greedy.py](file:///d:/2026/Transliteration/Transliteration/LSTM_demo_greedy.py), [rnn_enco_deco.py](file:///d:/2026/Transliteration/Transliteration/rnn_enco_deco.py))
- **Architecture**: 2-layer bidirectional character-level LSTM Encoder paired with a 2-layer LSTM Decoder.
- **Key Features**:
  - Embedding layer with custom character vocabulary (`roman_stoi` and `dev_stoi`).
  - Packed padded sequence handling (`nn.utils.rnn.pack_padded_sequence`) for efficient variable-length input processing.
  - Linear projection head (`fc_out`) predicting target character probabilities over Devanagari vocabulary.
  - Safe model loading via `torch.serialization.add_safe_globals`.
- **Inference Pipeline**: Greedy autoregressive decoding picking `argmax(1)` at each step until `<eos>` or maximum sequence length.

### 1.2 Character-Level Transformer Seq2Seq ([transformer_transliteration.ipynb](file:///d:/2026/Transliteration/Transliteration/transformer_transliteration.ipynb))
- **Architecture**: Custom PyTorch `TransformerSeq2Seq` model with shared character vocabulary.
- **Specifications**:
  - `d_model`: 256
  - `nhead`: 8 attention heads
  - Encoder/Decoder Layers: 2 layers each
  - `dim_feedforward`: 1024
  - Dropout: 0.1
- **Mechanisms**:
  - Sinusoidal Positional Encoding (`PositionalEncoding`) supporting sequences up to length 5000.
  - Triangular upper-causal decoder masking (`make_tgt_mask`) preventing future token peeking during training and autoregressive generation.
  - Optimization: `AdamW` optimizer (`lr=1e-3`), `StepLR` scheduler (decay gamma 0.5 every 5 epochs), and `CrossEntropyLoss` ignoring `<pad>` index.
- **Decoding Options**:
  - **Greedy Search**: Top token selection at each step.
  - **Beam Search**: Evaluates top-$K$ beams ($K=5$) maintained by log-softmax scoring.

### 1.3 Pretrained Foundation LLM Integration ([LLM_demo.py](file:///d:/2026/Transliteration/Transliteration/LLM_demo.py), [llm_table.ipynb](file:///d:/2026/Transliteration/Transliteration/llm_table.ipynb))
- **Model Baseline**: `ai4bharat/indictrans2-en-indic-1B` / `ai4bharat/indictrans2-indic-indic-1B`.
- **Formatting**: Sequence tagging strategy using language identifiers (`eng_Latn hin_Deva <text>`).
- **Decoding Strategies**:
  - Greedy Decoding (`num_beams=1`, `do_sample=False`).
  - Beam Search Decoding (`num_beams=3` or `5`).
  - Temperature & Top-$p$ Nucleus Sampling.
- **Optimization**: Explicit setting of `use_cache=False` to eliminate caching artifacts during single-word/phrase transliteration loops.

---

## 2. Dataset & Data Processing Pipeline

### 2.1 Dataset Composition
The dataset is structured across two primary formats:

| Dataset Path | File Type | File Size | Description |
| :--- | :--- | :--- | :--- |
| `hin_data/hin_train.json` | JSONL | ~195.8 MB | Primary large-scale dataset for training neural transliteration models (`english word` $\to$ `native word`). |
| `hin_data/hin_valid.json` | JSONL | ~890.7 KB | Validation set for hyperparameter tuning and model checkpointing. |
| `hin_data/hin_test.json` | JSONL | ~1.23 MB | Standardized benchmark test set. |
| `train_100k_2.tsv` | TSV | ~4.20 MB | Cleaned tabular transliteration dataset. |
| `valid_clean.tsv` | TSV | ~289.7 KB | Validation split in TSV format. |
| `test_clean.tsv` | TSV | ~397.3 KB | Test split in TSV format. |

### 2.2 Preprocessing & Digit Handling
All inference engines (`LLM_demo.py`, `LSTM_demo_greedy.py`) employ standard preprocessing routines:
1. **Regex Tokenizer**: Extracts alphabetic word tokens, numeric digits, punctuation marks, and whitespace separators independently (`r"[a-zA-Z]+|[0-9]+|[^a-zA-Z0-9\s]|\s"`).
2. **Digit Translation**: Converts ASCII digits (`0-9`) directly into Devanagari numerals (`०-९`) using static mapping dictionary (`DEV_DIGIT_MAP`).
3. **Punctuation & Whitespace Preservation**: Non-alphabetic tokens pass through unchanged without triggering neural network calls, avoiding hallucinated punctuation.

---

## 3. Evaluation Framework & Metrics

Evaluation code in [llm_table.ipynb](file:///d:/2026/Transliteration/Transliteration/llm_table.ipynb) computes four standard quantitative metrics:

1. **Word-Level Accuracy (%)**:
   $$\text{Accuracy} = \frac{\text{Number of Exact Matching Predicted Words}}{\text{Total Ground Truth Words}} \times 100$$
2. **Character Precision (%)**:
   $$\text{Precision} = \frac{TP}{TP + FP}$$
3. **Character Recall (%)**:
   $$\text{Recall} = \frac{TP}{TP + FN}$$
4. **Character F1-Score (%)**:
   $$\text{F1} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Results are stored in structured JSON output files:
- [indictrans2_eval_results.json](file:///d:/2026/Transliteration/Transliteration/indictrans2_eval_results.json)
- [indictrans2_eval_results_avg.json](file:///d:/2026/Transliteration/Transliteration/indictrans2_eval_results_avg.json)

---

## 4. Repository File Index

| File / Folder | Type | Core Function |
| :--- | :--- | :--- |
| [LLM_demo.py](file:///d:/2026/Transliteration/Transliteration/LLM_demo.py) | Python Script | Gradio web application for IndicTrans2 1B transliteration demo. |
| [LSTM_demo_greedy.py](file:///d:/2026/Transliteration/Transliteration/LSTM_demo_greedy.py) | Python Script | Gradio web application using trained 2-layer LSTM Seq2Seq checkpoint. |
| [rnn_enco_deco.py](file:///d:/2026/Transliteration/Transliteration/rnn_enco_deco.py) | Python Script | Low-level PyTorch custom LSTM cell & Encoder-Decoder class definitions. |
| [transformer_transliteration.ipynb](file:///d:/2026/Transliteration/Transliteration/transformer_transliteration.ipynb) | Jupyter Notebook | Character-level Transformer Seq2Seq model training & greedy/beam evaluation. |
| [llm_table.ipynb](file:///d:/2026/Transliteration/Transliteration/llm_table.ipynb) | Jupyter Notebook | IndicTrans2 evaluation benchmark runner producing accuracy/F1 output tables. |
| [best_transformer.pth](file:///d:/2026/Transliteration/Transliteration/best_transformer.pth) | Model Weights | Saved PyTorch checkpoint for trained Transformer transliteration model (~20 MB). |
| `hin_data/` | Directory | JSON dataset directory containing train, valid, and test sets. |

---

## 5. Summary & Recommendations

1. **Lightweight Deployment**: The custom **Transformer Seq2Seq** model (`best_transformer.pth`, ~20 MB) and **LSTM Seq2Seq** model provide low-latency inference suitable for CPU/edge deployment, while handling character alignment effectively.
2. **High Precision Requirements**: For complex, multi-word or out-of-vocabulary transliterations, the **IndicTrans2 1B** foundation model yields superior contextual accuracy.
3. **Digit & Punctuation Guardrails**: The regex-based preprocessing guardrail ensures consistent handling of numbers and special characters across all model backends.
