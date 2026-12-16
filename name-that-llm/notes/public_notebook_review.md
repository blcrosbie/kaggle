# Public notebook review (2026-12-16)

Read: `areebbb/0-744-every-model-leaves-a-fingerprint` (0.744) and
`alexchilton/name-that-llm-0-702-all-public-what-failed` (0.702 + a table of failed changes).
Copies in `reference/public_nbs/`.

## What the 0.74 frontier is

One large community ensemble (~35 public inputs, 2×T4 GPU, ~8.8 h). In order:

1. **Six "readers"**: LoRA-tuned Qwen3 14B/8B, Llama-8B, Qwen2.5-14B, DeBERTa, plus a pre-fit SVC pool.
   Blended log-probs, plus a "prompt-centred" twin (remove the shared-topic component per recovered prompt group).
2. **Experts**: a 5-fold Qwen3-Embedding-8B LoRA (40 % share), a 3-bit Qwen3.8-27B classifier (3 %).
3. **Prompt groups** from Qwen3 embeddings (cos ≥ 0.70, cap 18). The exact "one label per prompt" posterior is used
   only for groups of 2–5, mixed with the plain posterior for larger groups.
4. **Likelihood under the real open-weight models**: GLM-5.3, GLM-5.3-Flash and Kimi-K3 are open weights, so the notebook
   scores passages under them (llama.cpp GGUF shards) and turns per-token log-probs into features ("PB-115": 115 features → LR + LightGBM).
   This is the main way the two GLMs get told apart.
5. **Within-family review**: a Qwen3-4B "class-tagged LM" for the four GPT-5.x siblings (trained on 35k external GPT texts),
   and "ATLAS" pairwise comparisons on close sibling calls.
6. **Hard typography rules** (confirmed on our train, see below).

## Lessons that change our plan

- **Hidden test is sparse per prompt.** One-model-per-prompt matching over all texts cost **−0.13** for them;
  Hungarian per cluster lost 0.009–0.017 every time. Our v1 (0.340) is consistent with this. Use the constraint only in small, reliable groups.
- **Validate on 2 answers per prompt**, not 18: that OOF tracked the board with r = 0.91 (vs 0.13 for full groups).
- **LB noise**: identical code varies by up to 0.012. Single gains < 0.01 are not evidence.
- External "open pool" data: label names don't match the competition's models (a pool's `gpt-5.2` ≠ ours); sibling specialists on it lost 0.011.
- Re-weighting / re-gating existing members rarely helps; gains came from **new evidence** (new readers, likelihoods).

## Typography on our train (% of passages)

| | curly quote | em dash | spaced em dash |
|---|---|---|---|
| claude-* | 0 | 63–83 | opus-4-6 27, opus-5 25, others 0 |
| glm-* | 0 | 79–82 | 2–3 |
| gemini-* | 6–31 | 0–1 | 0 |
| gpt-* | 47–58 | 9–37 | 0 |
| kimi-k3 | 37 | 52 | 0 |
| qwen3.8-max | 29 | 3 | 0 |

Curly quote ⇒ not Claude/GLM. Em dash ⇒ (almost) not Gemini. Spaced em dash ⇒ opus-4-6 / opus-5 / GLM.
