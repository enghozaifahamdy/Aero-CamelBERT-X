# Aero-CamelBERT-X

Code and data for the paper **"Continual and Explainable Detection of AI-Generated Arabic Text with Aero-CamelBERT-X"**
(H. Daoud, A. Y. Khedr, M. Madkour and M. A. Elnabwy).

Aero-CamelBERT-X detects whether an Arabic text was written by a human or by a large language model (LLM). It has three parts:

- **Detector:** CamelBERT-MSA (`CAMeL-Lab/bert-base-arabic-camelbert-msa`) with encoder layers 10–11 fine-tuned and a small classification head (14,373,122 trainable parameters, 13.2% of the model).
- **DualLoopGate:** a continual-learning mechanism. It detects drift without labels, using ADWIN (Adaptive Windowing) on the log-uncertainty of predictions. It then updates the head and layers 10–11 on low-confidence texts, with experience replay and Online EWC (Elastic Weight Consolidation).
- **Explanations:** attention, SHAP (SHapley Additive exPlanations) and LIME (Local Interpretable Model-agnostic Explanations), mapped to the same words and tested for faithfulness.

## Main results (grouped test split, 1,242 texts)

| Model | Accuracy | Research abstracts | Reviews |
|---|---|---|---|
| **Aero-CamelBERT-X (top-2 fine-tuning, 3 seeds)** | **0.9713 ± 0.0012** | **0.9960** | **0.9493** |
| Full fine-tuning (3 seeds) | 0.9745 ± 0.0012 | 0.9977 | 0.9539 |
| Frozen encoder (5 seeds) | 0.9519 ± 0.0017 | 0.9839 | 0.9234 |
| TF-IDF (Term Frequency–Inverse Document Frequency) + SVM | 0.9356 | 0.9777 | 0.8982 |
| TF-IDF + logistic regression | 0.9324 | 0.9812 | 0.8891 |

Top-2 and full fine-tuning are not significantly different (McNemar p = 0.19–0.81).

**DualLoopGate, domain-incremental stream** (base model trained on research abstracts only; 5 stream orders):

- review accuracy rises from 0.663 to 0.788 ± 0.006;
- the cost on research abstracts is BWT (Backward Transfer) −0.025 ± 0.004;
- ADWIN detects the shift 119 ± 23 texts after it happens, with 0 false alarms.

## Repository structure

```
Aero-CamelBERT-X/
├── V1/        # code of the earlier version (row-level split, frozen encoder)
├── V2/        # code for the paper's results (grouped split, top-2 fine-tuning)
├── data/      # the processed corpus
├── LICENSE    # MIT (code only, see "License" below)
└── README.md
```

### V2 notebooks

| Notebook | Paper section |
|---|---|
| <!-- ADD: name of the split / Phase 1 v2 notebook --> | Grouped split by source family (Tables 3–4) |
| <!-- ADD: name of the Phase 2 v2 frozen-encoder notebook --> | Frozen-encoder detector and TF-IDF baselines (Table 6) |
| `aero_phase2b_finetune_baseline.ipynb` | Top-2 and full fine-tuning (Table 6) |
| `aero_phase2c_length_analysis.ipynb` | Length-controlled evaluation (Table 7) |
| `aero_phase2d_diacritics_robustness.ipynb` | Diacritics robustness |
| `aero_phase5_ablation_sweep_v7.ipynb` | DualLoopGate scenarios and ablations (Tables 8–9, Figure 6) |
| `aero_phase3_xai_v4_1.ipynb` | Explanations, faithfulness and agreement (Table 10) |

The notebooks run in Google Colab on a single NVIDIA Tesla T4 GPU. Run them in the order of the table, because later notebooks load the checkpoints that earlier ones save.

## Dataset

<!-- ADD: exact file name, e.g. data/arabic_ai_detection_corpus_v2.csv -->
**File:** `data/<corpus file>.csv`, with 12,620 texts (6,310 human, 6,310 AI).

| Register | Human | AI | Total |
|---|---|---|---|
| Research abstracts (ASJP) | 2,992 | 2,992 | 5,984 |
| Reviews (BRAD + HARD) | 3,318 | 3,318 | 6,636 |

The AI texts are balanced across four LLMs: ALLaM, Jais, Llama 3.1 and GPT-4. Each LLM contributes 748 research abstracts and 829–830 reviews.

**Why the registers differ in size.** After deduplication, 2,992 human research abstracts remained out of 8,388, because the source dataset repeats each human abstract once per generator. All 3,318 human reviews were kept. The word-count filter (at least 30 words for abstracts, 50 for reviews) removed no rows. Each register was then balanced with an equal number of AI texts.

### Fields

| Column | Description |
|---|---|
| `text` | Normalized Arabic text |
| `label` | `human` or `ai` |
| `domain` | `research` (research abstracts) or `social_media` (the **reviews** register in the paper) |
| `source` | `ASJP` or `BRAD+HARD` |
| `llm` | `human`, `allam`, `jais`, `llama` or `openai` (GPT-4) |
| `method` | Generation method of the AI text (polishing, from title, from title and content); for human texts, the source method split |
| `n_words` | Word count after normalization |
| `split` | `train`, `val` or `test`: the **grouped split used in the paper** |
| `split_v1` | <!-- DELETE this row if the column is not in the CSV --> The earlier row-level split (for comparison only; it leaks source families) |
| `family_id` | <!-- DELETE this row if the column is not in the CSV; rename if your column has another name --> Source-family identifier (see below) |

### Train/validation/test split

Each AI text is derived from a human text, by polishing it or by generating from its title (or its title and content). A **source family** is a human text together with all AI texts derived from it and any exact duplicates. Families are found with union–find over normalized texts.

The split keeps every family inside one partition, so related texts never fall on different sides of the train–test boundary. It is an 80/10/10 split made with stratified group k-fold over families, stratified on label × register × LLM.

| | Train | Validation | Test | Total |
|---|---|---|---|---|
| Texts | 10,101 | 1,277 | 1,242 | 12,620 |
| Research | 4,794 | 606 | 584 | 5,984 |
| Reviews | 5,307 | 671 | 658 | 6,636 |

The earlier row-level split placed texts from 1,428 families in more than one partition. As a result, 72% of its test texts had a family member in training, which inflated accuracy by 0.6–0.9 points. **Use `split` for any comparison with the paper.**

## Sources

The corpus is derived from:

- **KFUPM-JRCAI Arabic AI text detection datasets:** https://huggingface.co/collections/KFUPM-JRCAI/arabic-ai-text-detection-datasets
- **BRAD** (Book Reviews in Arabic Dataset): https://github.com/elnagara/BRAD-Arabic-Dataset
- **HARD** (Hotel Arabic-Reviews Dataset): https://github.com/elnagara/HARD-Arabic-Dataset

## License

The **code** is released under the MIT License (see `LICENSE`).

The **corpus** in `data/` is derived from the KFUPM-JRCAI datasets, BRAD and HARD, and is not covered by the MIT License. Its use and redistribution are subject to the original licenses and terms of those sources.

## Citation

If you use this code or corpus, please cite:

```bibtex
@article{daoud_aero_camelbert_x,
  title  = {Continual and Explainable Detection of AI-Generated Arabic Text with Aero-CamelBERT-X},
  author = {Daoud, Hozaifa and Khedr, Ahmed Y. and Madkour, Mohamed and Elnabwy, Mohamed Atef},
  year   = {2026},
  note   = {Under review}
}
```
<!-- CHECK: author order and names, then update the entry after publication -->
