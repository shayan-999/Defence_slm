# Model Card: Indian Defence Procurement & Policy SLM (`qwen2.5-1.5b-defence-lora`)

## 1. Base Model & Adaptation Details
* **Repository:** `Defence_slm`
* **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters, 28 layers, Apache-2.0 License)
* **Adaptation Method:** 4-bit QLoRA (`nf4`, double quantisation, `r=16`, `lora_alpha=32`, `lora_dropout=0.05`) targeting all attention and MLP linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
* **Training Compute & Hyperparameters:** Single NVIDIA T4 GPU (16 GB VRAM), 500 steps (~28m 42s), effective batch size 8 ($2 \times 4$), learning rate `2e-4`, `adamw_torch`, `max_length=1024`
* **Intended Tasks:**
  1. Context-aware Indian defence acronym expansion and one-line meaning.
  2. Strict factual policy summarisation capped at $\le 120$ words.

## 2. Training Data
* **Size & Split:** 10,500 training examples — 6,000 Task 1 (Acronym Disambiguation) and 4,500 Task 2 (Factual Summarisation)
* **Sources:** Publicly available Indian Ministry of Defence (MoD) policy documents, Defence Acquisition Procedure (DAP 2020) terminology, and MoD/PIB releases
* **Cleaning & Deduplication:** Boilerplate/HTML tag removal, length filtering (40–350 characters for Task 1; 500–1,200 words for Task 2), and exact-match sentence deduplication
* **Contamination Control:** Held-out test documents were verified against the 10,500-row training set using exact-match and 8-gram overlap filtering (0% overlap in final test split)

## 3. Measured Results
* **Training Convergence:** Loss decreased from **3.8697** (step 10) to **0.0706** (step 500)
* **Evaluation (NVIDIA T4 GPU, Deterministic Greedy Decoding `do_sample=False`):**

| Model / Baseline | Task 1 Overall Acc. | Task 1 Ambiguous Acc. | Task 2 $\le 120$-Word Pass | Avg. Latency (T4) |
| :--- | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-1.5B-Instruct` (Zero-Shot) | 0.0% | 0.0% | 100.0% | 1.96s |
| Base `Qwen2.5-1.5B-Instruct` (Few-Shot) | 0.0% | 0.0% | 100.0% | 1.71s |
| **Fine-Tuned Defence SLM (QLoRA)** | **66.7%** | **66.7%** | **100.0%** | **3.43s** |

*Fine-tuning improved ambiguous Indian defence acronym accuracy from 0.0% to 66.7% on the held-out sample test split while maintaining 100.0% compliance with the 120-word summary limit.*

## 4. Known Failure Modes      
* **Rare or Unseen Acronyms:** Acronyms absent from the DAP 2020 / MoD training distribution may be hallucinated or expanded using civilian/Western military meanings.
* **Long-Context Truncation:** Training used `max_length=1024` tokens; passages exceeding ~1,200 words may lose details near the end of the text during summarisation.
* **Word-Count Drift:** On dense, multi-topic policy passages, the model may exceed the 120-word cap if `max_new_tokens` is unconstrained.
* **Partial-Epoch Coverage:** Training stopped at 500 steps (4,000 of 10,500 examples, ~0.38 epochs), leaving tail examples unseen.

## 5. Out-of-Scope Uses (What the Model Should NOT Be Used For)
* **Official Procurement or Legal Decisions:** Must not be used as an authoritative legal interpretation of DAP 2020, RFP clauses, or contract terms without human legal/MoD review.
* **Classified or Sensitive Data Processing:** Designed strictly for public-domain policy text; must not be deployed on classified, operational, or restricted defence networks.
* **Real-Time Intelligence or Tactical Operations:** Not validated for battlefield, intelligence, or safety-critical decision-making.
* **General-Purpose Chat or Coding:** Fine-tuning specialises the 1.5B model on two narrow Indian defence tasks and may degrade general-domain performance.
