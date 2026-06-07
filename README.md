# 🕵️ VeriText — Explainable Misinformation Detection

Fine-tuned **DistilBERT** on the **LIAR2** political fact-checking benchmark, with a
classical baseline, full evaluation, token-level explainability, and an interactive
**Truth-O-Meter** demo.

> Professional Innovation Practice — final project.

## Results (test set · 2,296 statements · 6-class)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.571 | 0.564 |
| DistilBERT (fine-tuned) | **0.681** | **0.684** |

The transformer beats the classical baseline by ~11 points and matches the published
LIAR2 ceiling (~0.70). Validation macro-F1 peaked at epoch 3 (mild overfitting after),
and the best checkpoint was kept automatically via `load_best_model_at_end`.

## Task & dataset
LIAR2 (~23k PolitiFact statements). Six truthfulness labels (least → most truthful):
`pants-fire, false, barely-true, half-true, mostly-true, true`. Each example includes
the claim plus speaker, subject, context, and the fact-check justification.

## Pipeline
data → cleaning / text assembly → EDA → TF-IDF baseline → DistilBERT fine-tuning
(class-weighted loss, fp16) → evaluation (confusion matrix, ROC/PR, per-class) →
gradient-saliency explainability → Gradio Truth-O-Meter UI.

## Setup
```bash
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
export HF_ENDPOINT=https://hf-mirror.com   # HF mirror
jupyter lab                                # run veritext.ipynb top to bottom
```

## The Truth-O-Meter
An interactive Gradio app: enter a claim (optionally with the fact-check justification
and context) and get a gauge verdict, per-class probabilities, and a word-importance
highlight showing which tokens drove the decision.

## Limitations
- **Domain-specific:** trained on US political claims. Out-of-domain inputs
  (e.g. general trivia) produce uncertain ~50% verdicts by design, not a bug.
- **Justification matters:** strongest when the fact-check justification is supplied;
  statement-only detection is substantially harder.

## Citation
LIAR2 — Xu & Kechadi, *An Enhanced Fake News Detection System With Fuzzy Deep
Learning*, IEEE Access, 2024. Built on Wang, *"Liar, Liar Pants on Fire"*, ACL 2017.

## License
MIT
