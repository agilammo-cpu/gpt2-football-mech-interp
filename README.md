# Probing & Patching Football Factual Recall in GPT-2 Small

## Overview
A self-initiated mechanistic interpretability mini-project investigating how **GPT-2 Small** (124M parameters, 12 layers, 12 attention heads) internally retrieves and routes factual football knowledge. This study compares high-resource global entities (*Lionel Messi*, *Cristiano Ronaldo*, *Real Madrid*) against a low-resource Indonesian entity (*Persib Bandung*).

## Methods
1. **Logit Lens:** Projecting intermediate residual stream activations at each layer through the final LayerNorm (`ln_f`) and unembedding matrix (`lm_head`), while properly bypassing double normalization at the final layer (L12).
2. **Attention Pattern Analysis:** Identifying attention heads responsible for moving subject information to the final prediction token (`from`).
3. **Causal Intervention (Activation Patching):** Patching residual stream activations from a clean prompt (*Lionel Messi*) into a corrupted prompt (*Cristiano Ronaldo*) across all `(Layer × Token Position)` pairs to localize where factual attributes are stored and transferred.

## Key Findings
* **Late-Layer Factual Emergence:** Across all prompts, target probabilities stay near zero in early layers (L0–L8) and emerge sharply in L9–L11—peaking at **82.9%** for *Messi → Argentina* (L10) and **68.3%** for *Real Madrid → Spain* (L11). At L12, probability mass partially shifts toward generic continuations (e.g., `" the"`), consistent with final-layer calibration.
* **Global vs. Local Knowledge Gap & Entity Confusion:** Unlike *Real Madrid* (68.3% peak), *Persib Bandung* is split into 4 BPE fragments (`['Pers', 'ib', ' Band', 'ung']`) and reaches only **9.8%** peak probability for `" Indonesia"` (L11). For *Cristiano Ronaldo*, GPT-2 ranks `" Brazil"` above `" Portugal"` (24.0% at L11), illustrating entity ambiguity with Ronaldo Nazário.
* **Causal Localization & Information Handoff:** Activation patching (Baseline Logit Diff: Clean = `4.22`, Corrupt = `-0.12`) shows that causal influence stays concentrated on the last subject token (`Ronaldo→Messi`) throughout **L1–L8** (restoration score `0.97–1.01`), migrates to the final token `from` across **L9–L10** (`0.25 → 0.38`), and completes the handoff by **L11** (`0.02` at subject vs. `0.98` at `from`).
* **Subject-Routing Attention Heads:** Attention extraction directly explains this handoff—**Layer 11, Head 1** exhibits a strong attention weight of **0.724** from `' from'` back to `' Messi'`, supported by L9H12 and L10H9, alongside a clear *attention sink* pattern on the first token.

## Visualizations
### 1. Logit Lens Probability Trajectory
![Logit Lens Comparison](1logit_lens_comparison.png)

### 2. Logit Lens Heatmap (Layer × Token)
![Logit Lens Heatmap](2heatmap_messi.png)

### 3. Attention Head Extraction
![Attention Analysis](3attention_analysis.png)

### 4. Causal Intervention (Activation Patching)
![Activation Patching](4activation_patching.png)

## Tech Stack
Python, PyTorch, HuggingFace `transformers`, NumPy, Pandas, Matplotlib, Seaborn.
