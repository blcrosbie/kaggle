# Name That LLM

Identify which of 18 frontier LLMs wrote a short passage (40–250 words).
Featured · $50k (10 × $5k) · final submission **2027-01-13 23:59 UTC**.

- **Metric:** balanced accuracy (mean per-class recall over 18 models). Test class mix is uneven and differs public vs private.
- **Format:** code competition. Notebook reads `/kaggle/input/competitions/name-that-llm/test.csv`
  (~4000 hidden passages), writes `submission.parquet` (`id`, `model`). CPU/GPU ≤ 9 h, no internet;
  public pretrained models / external data allowed. 5 subs/day, 2 final picks.
- **Data:** `train.csv` = 2,699 passages = 150 prompts × 18 models (one prompt is missing claude-fable-5).
  Test prompts never appear in train, so **validate with GroupKFold on `prompt_id`**.

Full competition text: [notes/competition_pages.md](notes/competition_pages.md).

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # PIP_EXTRA_INDEX_URL=https://pypi.org/simple if the global NVIDIA index fails
.venv/Scripts/python scripts/download_data.py              # -> data/ (gitignored); skips if present, --force to refresh
```

## Results (5-fold GroupKFold by prompt)

| Model | CV balanced acc | Notes |
|---|---|---|
| char_wb 1–5 + word 1–2 TF-IDF → LogReg (balanced) | 0.344 | `src/baseline_tfidf.py` |
| same → LinearSVC | 0.328 | |
| LogReg + **prompt-cluster assignment** (cut 0.90) | 0.436 / 0.394 / 0.369 | all 18 answers per prompt / 40–100% kept / 20–60% kept · `src/eval_assignment.py` |

Prompt assignment: cluster test passages by topic (content-word TF-IDF, average-linkage cosine) to recover
their prompts (ARI 0.955 on train), then Hungarian-assign models inside each cluster (a model at most once per prompt).
It nearly matches knowing the true prompts (0.441 full). Gain shrinks when each prompt has fewer of its 18 answers in the test set,
which we can't see offline. The public LB will tell us.

Submission script: `kernel/name_that_llm_v1.py` (self-contained; runs locally with `NTL_DATA=data`).

## Leaderboard

| Date | Version | Public LB | Notes |
|---|---|---|---|
| 2026-12-16 | v1 TF-IDF LogReg + prompt assignment | 0.340 | Assignment gave no visible gain on a 0.34 base. LB #1 is 0.842; public notebooks reach 0.70–0.74 with LoRA-tuned Qwen3.8-27B + "PB115" + prompt matching |
| 2026-12-16 | v2 verbatim fork of public 0.744 (`kernel_v2/`, ref 59983147) | pending | ~9 h GPU scoring run; baseline to build on. Review: `notes/public_notebook_review.md` |

Easiest: gemini-3.1-pro-preview (~0.7), claude-opus-5 (~0.6). Hardest: claude-fable-5 (0.10), glm-5.3 / glm-5.3-flash, gpt-5.6-sol (~0.2) — mostly confused with siblings.

## Ideas, roughly by expected payoff

1. ~~Exploit prompt structure in test~~ — done (v1). Next: better base probabilities matter most now,
   since assignment multiplies whatever the classifier gets right. Also try group-relative features
   (style compared with the other answers to the same prompt).
2. **Fine-tune a transformer** (DeBERTa-v3 / ModernBERT) on the 18-way task, GPU notebook, offline weights as a Kaggle dataset.
3. **Stylometric features:** punctuation (em-dash, semicolons, curly quotes), sentence-length stats, opening-word patterns, markdown residue.
4. **Hierarchical:** lab first, then model within lab; the within-family confusions dominate errors.
5. **LLM perplexity features** from a small open model (per-token logprob stats) as extra inputs.
6. Ensemble + per-class threshold/bias tuning for balanced accuracy.
