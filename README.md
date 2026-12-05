# Indian Defence Procurement & Policy SLM (`qwen2.5-1.5b-defence-lora`)

A domain-adapted Small Language Model fine-tuned on Indian Defence Acquisition Procedure (DAP 2020) and Ministry of Defence (MoD) policy text for two operational tasks:

1. **Task 1 — Context-Aware Acronym Disambiguation:** Outputs the exact official expansion and one-line Indian defence meaning of domain acronyms (including ambiguous terms such as `CNC`, `CCS`, `AoN`, `IC`, `AMC`, `ToT`, `L1`).
2. **Task 2 — Factual Policy Summarisation:** Generates concise summaries ($\le 120$ words) grounded strictly in the provided defence policy passage.

---

## 1. Repository Structure

```text
Defence_slm/
├── README.md
├── MODEL_CARD.md
├── requirements.txt
├── .gitignore
├── demo.py                             # Offline CLI demo
├── notebooks/
│   └── Defence.ipynb                   # End-to-end Colab training & eval notebook
├── src/
│   ├── data_prep.py                    # PDF/HTML cleaning, chunking, 8-gram contamination check
│   ├── train.py                        # QLoRA fine-tuning script
│   ├── evaluate.py                     # Reproducible evaluation script
│   └── app.py                          # Gradio web demo
├── data/
│   └── datasets/
│       ├── task1_test.jsonl
│       ├── task2_test.jsonl
│       └── labeling_notes.md
└── results/
    ├── contamination_report.txt
    ├── eval_summary.json
    └── qwen2.5-1.5b-defence-lora/      # Trained LoRA adapter weights
```

---

## 2. Environment Setup

Tested on Python 3.10+ with an NVIDIA T4 GPU (16 GB VRAM).

```bash
git clone https://github.com/shayan-999/Defence_slm.git
cd Defence_slm
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 3. Model Weights & Offline Demo

* **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`
* **Trained LoRA Adapter:** `[Insert Hugging Face Hub URL or Google Drive Download Link here]`

To run the offline CLI demo:
1. Download and unzip the adapter into `results/qwen2.5-1.5b-defence-lora/`.
2. Run:
```bash
python demo.py results/qwen2.5-1.5b-defence-lora
```

To launch the Gradio web interface:
```bash
python src/app.py
```

---

## 4. Reproducing the Evaluation

To evaluate the fine-tuned LoRA model on the held-out test sets:

```bash
python src/evaluate.py \
  --adapter_path results/qwen2.5-1.5b-defence-lora \
  --task1_test data/datasets/task1_test.jsonl \
  --task2_test data/datasets/task2_test.jsonl \
  --output_file results/eval_results.json
```

To evaluate the **base model baseline** (without LoRA adapters):

```bash
python src/evaluate.py --use_base_only --output_file results/eval_base.json
```

---

## 5. Measured Results (NVIDIA T4 GPU)

Evaluated with deterministic greedy decoding (`do_sample=False`):

| Model / Baseline | Task 1 Overall Acc. | Task 1 Ambiguous Acc. | Task 2 $\le 120$-Word Pass | Avg. Latency |
| :--- | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-1.5B-Instruct` (Zero-Shot) | 0.0% | 0.0% | 100.0% | 1.96s |
| Base `Qwen2.5-1.5B-Instruct` (Few-Shot) | 0.0% | 0.0% | 100.0% | 1.71s |
| **Fine-Tuned Defence SLM (QLoRA)** | **66.7%** | **66.7%** | **100.0%** | **3.43s** |

---

## 6. Training Summary

* **Method:** 4-bit QLoRA (`nf4`, double quantisation, `r=16`, `lora_alpha=32`, `lora_dropout=0.05`) targeting all attention and MLP linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
* **Training Data:** 10,500 examples (6,000 Task 1 + 4,500 Task 2), cleaned and verified with 8-gram train/test contamination filtering.
* **Hyperparameters:** `max_steps=500`, effective batch size `8` ($2 \times 4$), `lr=2e-4`, `optim=adamw_torch`, `max_length=1024`, `gradient_checkpointing=True`.
* **Convergence:** Training loss dropped from **3.8697** (step 10) to **0.0706** (step 500) in 28m 42s on a T4 GPU.

To re-run training:
```bash
python src/train.py
```

---

## 7. Licence & Attribution

* Base model `Qwen/Qwen2.5-1.5B-Instruct` is licensed under Apache-2.0.
* Training and evaluation text is derived from public Government of India / Ministry of Defence (DAP 2020 and PIB) releases for research and educational use.
