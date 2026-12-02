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
├── V1/        # earlier version (row-level split, frozen encoder)
├── V2/        # code for the paper's results (grouped split, top-2 fine-tuning)
├── data/
│   ├── arabic_ai_detection_corpus_v2.zip      # corpus used in the paper
│   └── arabic_ai_detection_corpus-5-May.zip   # earlier (V1) corpus
├── LICENSE    # MIT (code only, see "License" below)
└── README.md
```

### V2 notebooks (paper results)

| Notebook | Paper section |
|---|---|
| `aero_phase2_baseline_v2.ipynb` | Frozen-encoder detector, TF-IDF baselines, row-level vs grouped split (Tables 4 and 6) |
| `aero_phase2b_finetune_baseline_research.ipynb` | Top-2 and full fine-tuning (Table 6), and the research-only base model for DualLoopGate |
| `aero_phase2c_length_analysis_1.ipynb` | Length-controlled evaluation (Table 7) |
| `aero_phase2d_diacritics_robustness.ipynb` | Diacritics robustness |
| `aero_phase5_ablation_sweep_v7.ipynb` | DualLoopGate scenarios and ablations (Tables 8–9, Figure 6) |
| `aero_phase3_xai_v4_1.ipynb` | Explanations, faithfulness and agreement (Table 10) |

`aero_phase2b_finetune_baseline_research.ipynb` covers three models through two settings at the top:

| Model | `TRAIN_TOP_LAYERS` | `TRAIN_DOMAINS` | `SEEDS` |
|---|---|---|---|
| Aero-CamelBERT-X (top-2) | `2` | `None` | `[42, 1, 7]` |
| Full fine-tuning | `None` | `None` | `[42, 1, 7]` |
| Research-only base model for DualLoopGate | `2` | `['research']` | `[42]` |

### How to run

1. Unzip `data/arabic_ai_detection_corpus_v2.zip`, which contains `arabic_ai_detection_corpus_v2.csv`.
2. Put the CSV on your Google Drive and set `CORPUS_PATH` at the top of each notebook to its location.
3. Open the notebooks in Google Colab with a GPU (the paper used one NVIDIA Tesla T4).
4. Run the Phase 2 notebooks first. Phases 2c, 2d, 3 and 5 load the checkpoints that Phase 2 and 2b save.

The grouped split is already stored in the `split` column, so no notebook needs to recreate it.

### V1 notebooks (earlier version)

`build_arabic_ai_corpus.ipynb` (corpus construction), `aero_phase2_baseline.ipynb`, `aero_phase3_xai_v3.ipynb`, `aero_phase4_xai_continual_fixed_v3.ipynb` and `aero_phase5_ablation_sweep.ipynb`. They use the row-level split and are kept for reference only.

## Dataset

**File:** `data/arabic_ai_detection_corpus_v2.zip` → `arabic_ai_detection_corpus_v2.csv`, with 12,620 texts (6,310 human, 6,310 AI) and 13 columns.

| Register | Human | AI | Total |
|---|---|---|---|
| Research abstracts (ASJP) | 2,992 | 2,992 | 5,984 |
| Reviews (BRAD + HARD) | 3,318 | 3,318 | 6,636 |

The AI texts are balanced across four LLMs: ALLaM, Jais, Llama 3.1 and GPT-4. Each LLM contributes 748 research abstracts and 829–830 reviews.

**Why the registers differ in size.** After deduplication, 2,992 human research abstracts remained out of 8,388, because the source dataset repeats each human abstract once per generator. All 3,318 human reviews were kept. The word-count filter (at least 30 words for abstracts, 50 for reviews) removed no rows. Each register was then balanced with an equal number of AI texts.

### Fields

| Column | Description |
|---|---|
| `sample_id` | Row identifier (0–12,619) |
| `text` | Normalized Arabic text |
| `label` | `human` or `ai` |
| `llm` | `human`, `allam`, `jais`, `llama` or `openai` (GPT-4) |
| `method` | `by_polishing`, `from_title` or `from_title_and_content`: how the AI text was generated (for human texts, the source method split) |
| `domain` | `research` (research abstracts) or `social_media` (the **reviews** register in the paper) |
| `source` | `ASJP` or `BRAD+HARD` |
| `review_source` | Origin of the text; currently the same values as `source` |
| `n_words` | Word count after normalization |
| `family_id` | Source family (6,307 families): a human text, the AI texts derived from it and any exact duplicates share one ID |
| `hf_item` | Identifier of the item in the KFUPM-JRCAI source dataset |
| `split` | `train`, `val` or `test`: the **grouped split used in the paper** (10,101 / 1,277 / 1,242) |
| `split_v1` | The earlier row-level split (10,096 / 1,262 / 1,262), for comparison only, because it leaks source families |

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
