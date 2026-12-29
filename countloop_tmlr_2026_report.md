# CountLoop (TMLR 2026) Verification Report

* **Article**: *CountLoop: Training-Free High-Instance Image Generation via Iterative Agent Guidance*
* **Venue**: *Transactions on Machine Learning Research* (TMLR, 08/2026) · Paper #9259
* **Verification Basis**: [Published OpenReview PDF](https://openreview.net/pdf?id=2JxXGhpCP4), [Published Supplementary Material](https://openreview.net/attachment?id=2JxXGhpCP4&name=supplementary_material), [arXiv:2508.16644v5](https://arxiv.org/abs/2508.16644v5) (with `v4` appendix cross-checks), [Official GitHub Commit `45c8554`](https://github.com/mondalanindya/CountLoop/tree/45c85543c84732148c6810216e6c22e319213d75), [Official HuggingFace Dataset Page](https://huggingface.co/datasets/anindyamondal/COUNTLOOP/tree/main), and official source code of cited baselines.

---

## 01: Systematic Bibliographic Errors (Unverifiable Reference, Author Misattributions/Omissions, and Misrepresented Works)

* **Location**: Published main text p. 3 (§2 Related Work), p. 14 References, and the full bibliography of `arXiv v5` (57 entries total).
* **Core Issues**:
  1. **3 out of 4 Citations Erroneous in a Single Cluster**: In the p. 3 citation cluster `(Lian et al. (2023); Feng et al. (2023); Zhao (2024); Anonymous (2024))`:
     * **`Anonymous (2024)` is untraceable**: Page 14 lists only `Anonymous. Theatron: Layout Generation, 2024.`, with no identifiable authors, venue, identifier, or URL. No matching work exists across major scholarly databases or code repositories.
     * **`Zhao (2024)` has an incorrect surname**: The author of [*Omost*](https://github.com/lllyasviel/Omost), **Lvmin Zhang**, is misattributed as **Lvmin Zhao**.
     * **`Lian et al. (2023)` has an incorrect publication year**: LMD was published in **TMLR 2024**, not `TMLR, 2023` (2023 is the preprint year).
  2. **Co-Senior Author Omitted from Core Baseline GLIGEN**: GLIGEN has 8 official authors (with Chunyuan Li and Yong Jae Lee designated as co-senior authors). The bibliography lists 7 authors individually without `et al.`, omitting the 7th author, **Chunyuan Li**.
  3. **Multiple Mismatched Citations and Misrepresented Findings**:

| Work / Model | Statement or Citation in CountLoop | Actual Content of the Original Work |
| --- | --- | --- |
| **CountGen** | Claims it relies on "retrieval coverage." | **Inaccurate**: CountGen extracts layouts directly from the diffusion model's own attention without external retrieval or layout banks. |
| **SMITE** | Cited to support "instance decomposition and coloration aggregation." | **Mismatched citation**: SMITE is a video segmentation paper; this mechanism actually originates from **MIGC**. |
| **ArtiMuse** | Cited to support that Q-Align's discrete scoring has lower variance. | **Opposite conclusion**: ArtiMuse compares correlation coefficients and explicitly notes that 5-level discrete scoring suffers from information loss and noise. |
| **Llava-1.5B** | Table 2a lists `Llava-1.5B` and cites `Lin et al. 2024`. | **Model & citation both wrong**: Official LLaVA-1.5 only released **7B/13B** (no 1.5B version); `Lin et al. 2024` is actually the **VQAScore** paper. |
| **Qwen3-VL** | Cites `arXiv:2505.09388`. | **Wrong report**: `2505.09388` is the text-only Qwen3 technical report; the Qwen3-VL report is `arXiv:2511.21631`. |
| **Inflated Venues** | `Li et al. 2024` listed as `CVPR 2024`; `Sun et al. 2024` listed as `NAACL 2024`. | **Inaccurate venues**: The former is a **CVPR Workshop** paper; the latter is in **Findings of NAACL 2024**. |

## 02: Mathematical Incompatibility Between Tiered MAE and Overall MAE

* **Location**: Main Table 1 (p. 10); Appendix Eq. (7) (p. 6), Appendix Tables 2 and 3 (p. 9).
* **Core Contradiction**: Main Table 1 and Appendix Table 2 report overall MAEs on `CountLoop-S` (200 prompts, target counts $30\text{--}200$). Appendix Table 3 partitions the same benchmark into three mutually exclusive count tiers. By Appendix Eq. (7), MAE is the per-prompt arithmetic mean of absolute errors. If CountLoop ($C$) and 3DIS ($B$) are evaluated on the same 200 prompts, both share identical tier weights, so any linear combination $D = B - 1.7C$ for the overall table must lie within the minimum and maximum of the tiered $D_i$ values:

| Target Instance Tier | CountLoop ($C$) | 3DIS ($B$) | Linear Combination $D = B - 1.7C$ |
| --- | ---: | ---: | ---: |
| $30\text{--}60$ | 3.6 | 8.2 | 2.080 |
| $61\text{--}120$ | 7.1 | 14.9 | 2.830 |
| $121\text{--}200$ | 12.8 | 24.1 | 2.340 |
| **Overall (Main Table)** | **7.59** | **14.55** | **1.647 (Out of Bounds)** |

* **Rounding Error Ruled Out**: The tiered values satisfy $2.080 \le D_i \le 2.830$, whereas the overall value is $1.647$. Even if tiered values ($\pm 0.05$) and overall values ($\pm 0.005$) are pushed to their most extreme rounding boundaries in favor of reconciliation, the tiered lower bound $2.080 - 2.7 \times 0.05 = 1.9450$ still exceeds the overall upper bound $1.647 + 2.7 \times 0.005 = 1.6605$ by at least $0.2845$.
* **Exhaustive Verification (0 Solutions)**: Under the combined maximum rounding tolerance ($0.055$), enumerating all **20,301** non-negative integer partitions of 200 prompts across the three tiers yields **0** compatible weight assignments:

```python
# Scale by 1000 for exact integer arithmetic; combined max rounding tolerance is 50 + 5 = 55
def ok(w, tiers, total):
    return abs(sum(n * m for n, m in zip(w, tiers)) - 200 * total) <= 200 * 55

weights = [(a, b, 200 - a - b) for a in range(201) for b in range(201 - a)]
valid = sum(ok(w, (3600, 7100, 12800), 7590) and ok(w, (8200, 14900, 24100), 14550) for w in weights)
print(len(weights), valid)  # Output: 20301 0
```

* **Conclusion**: Unless Appendix Table 3 silently used a different subset, detector, or aggregation metric, Main Table 1 and Appendix Table 3 cannot mathematically be derived from the same 200 per-prompt results.

## 03: CountGen Baseline Hard-Caps at 9–10 Instances, Incompatible with 30–200 Instance Experiments

* **Location**: Main Table 1 (CountGen MAE $34.44$ on `CountLoop-S`, $6.46$ on `CountLoop-M`), Main Figure 6 (CountGen outputs for $77$ donuts and $104$ hot air balloons), `arXiv v4` Appendix §1.1, and official CountGen source code.
* **Core Contradictions**:
  1. **Hardcoded Skip in Official Batch Script**: Lines 100–106 of CountGen's official inference script explicitly skip any prompt exceeding 9 objects:
     ```python
     if required_object_num > 9:
         print(f"Skipping {obj_name} with {required_object_num} objects as it is not supported.")
         continue
     ```
     Running this script as-is skips all 200 prompts of `CountLoop-S` ($30\text{--}200$ instances), producing zero images.
  2. **Fixed Network Architecture**: Even if the `if` check is removed, CountGen's core `ReLayout` network hardcodes **9 input channels and 10 output channels**, and the original paper explicitly caps support at **10 instances**. Without architectural modification and retraining, it cannot process layout refinement for $77$ or $104$ instances.
  3. **Direct Conflict with Experimental Claims**: `arXiv v4` Appendix §1.1 states that CountGen was run using the "official released code and an unmodified layout encoder, preserving the original refinement logic," and the published TMLR version discloses no architectural modification or retraining to lift this 10-instance cap.
* **Conclusion**: The public CountGen implementation is fundamentally incompatible in both code and architecture with the $30\text{--}200$ instance metrics in Table 1 and visualizations in Figure 6.

## 04: Official GPU Code Path Relies on Random-Feature Stubs and Rule-Based Logic

* **Location**: Official GitHub repository commit [`45c8554`](https://github.com/mondalanindya/CountLoop/tree/45c85543c84732148c6810216e6c22e319213d75) (whose `WALKTHROUGH.md` claims the implementation is complete).
* **Line-by-Line Findings**:
  1. **Random Noise Substituted for Attention Features**: [`countloop/generator.py` line 150](https://github.com/mondalanindya/CountLoop/blob/45c85543c84732148c6810216e6c22e319213d75/countloop/generator.py#L150) uses `np.random.randn` in the GPU branch to generate 4-channel random arrays for feature accumulation rather than extracting intermediate diffusion attention.
  2. **K-Means Self-Segmentation Falls Back to Ellipses**: [`generator.py` line 140](https://github.com/mondalanindya/CountLoop/blob/45c85543c84732148c6810216e6c22e319213d75/countloop/generator.py#L140) passes no feature map, triggering the fallback in [`countloop/attention.py` line 41](https://github.com/mondalanindya/CountLoop/blob/45c85543c84732148c6810216e6c22e319213d75/countloop/attention.py#L41) that draws geometric ellipses.
  3. **Missing Per-Instance Denoising and Conditioning**: The per-instance loop in [`generator.py` line 132](https://github.com/mondalanindya/CountLoop/blob/45c85543c84732148c6810216e6c22e319213d75/countloop/generator.py#L132) never invokes the diffusion pipeline; the pipeline is called only once after exiting the loop (line 166). No GLIGEN grounding token injection, sequential IP-Adapter image conditioning, or paper-specified integration of accumulated features $F$ into final sampling is present.
  4. **Degraded VLM Evaluation and Logic Bugs**:
     * [`critic.py` line 126](https://github.com/mondalanindya/CountLoop/blob/45c85543c84732148c6810216e6c22e319213d75/countloop/critic.py#L126) computes aesthetics via box-overlap heuristics plus random perturbation rather than VLM scoring.
     * **Parsing Bug**: [`critic.py` line 215](https://github.com/mondalanindya/CountLoop/blob/45c85543c84732148c6810216e6c22e319213d75/countloop/critic.py#L215) formats the prompt with detected count, target count, and deficit in sequence (e.g., detected `27`, target `30`, deficit `3`); [`refiner.py` line 97](https://github.com/mondalanindya/CountLoop/blob/45c85543c84732148c6810216e6c22e319213d75/countloop/refiner.py#L97) extracts the first standalone integer (`27`) and clamps it with `min(..., 6)`, turning "add 3" into "add 6."
     * **Multi-Category Mismatch Bug**: [`pipeline.py` line 63](https://github.com/mondalanindya/CountLoop/blob/45c85543c84732148c6810216e6c22e319213d75/countloop/pipeline.py#L63) sums target counts across all categories, but [`critic.py` line 55](https://github.com/mondalanindya/CountLoop/blob/45c85543c84732148c6810216e6c22e319213d75/countloop/critic.py#L55) and [`refiner.py` line 95](https://github.com/mondalanindya/CountLoop/blob/45c85543c84732148c6810216e6c22e319213d75/countloop/refiner.py#L95) default to detecting and adding only the first category, comparing a single category's count against the multi-category total.

## 05: Demonstration Case (Figure 10) Violates the Paper's Own Stopping Rule and Score Formula

* **Location**: Appendix p. 2 (default parameters), p. 4 (Algorithm 1), p. 5 Eq. (6), pp. 15–16 (Figures 9 and 10).
* **Rule Definition**: Termination is enforced by the system (Figure 9 states the Critic cannot override it): stop immediately if $S \ge 0.85$ or round $k \ge 3$, where:

$$
s_c = \max\left(0, 1 - \frac{\vert N_{\text{det}} - N_{\text{target}}\vert}{N_{\text{target}}}\right), \quad S = 0.6 s_c + 0.4 s_a
$$

* **Two Conflicts in Figure 10 (Target: 30 Cups)**:
  1. **Failed to Terminate**: Round 0 detects $27$ cups ($s_c = 0.90$) with $s_a = 0.84$, yielding $S = 0.876$ (labeled `0.87` in the figure). Both $0.876$ and $0.87$ exceed the $0.85$ threshold, yet the figure labels it "below threshold" and proceeds to Rounds 1 and 2.
  2. **Final-Round Arithmetic Error**: Round 2 detects $30$ cups ($s_c = 1.00$) with $s_a = 0.91$, which yields $S = 0.964$ (`0.96` rounded), not the reported `0.94`.

## 06: Benchmark Dataset Is Unreleased and Internal Statistics Are Mathematically Impossible

* **Location**: Main text §4.1, Figure 7b, Appendix Table 1 (p. 4), Appendix Figure 3 (p. 7), and the official HuggingFace repository.
* **Three Direct Contradictions**:
  1. **Empty Dataset Repository**: Despite claiming the full benchmark is released, the official HuggingFace repository (`anindyamondal/COUNTLOOP`) contains only `.gitattributes` and `README.md`, with no prompt data files.
  2. **Appendix Figure 3 Is Impossible Under Both Interpretations**: `CountLoop-S` is defined as 200 single-category prompts with $30\text{--}200$ target instances each. Appendix Figure 3 plots "Average Instances per Category" for `CountLoop-S`:
     * If averaged over **prompts containing that category**, every bar must be $\ge 30$, yet numerous bars sit around $10\text{--}20$.
     * If averaged over **all 200 prompts (zero-padded)**, the sum of all bars for single-category prompts cannot exceed $200$, yet the first two bars alone sum to $\approx 160 + 127 = 287$.
  3. **Out-of-Range Timing Sample**: `CountLoop-S` has a minimum count of $30$, yet Figure 7b and Appendix Table 1 report $N = 25$ runtime as results on `CountLoop-S`.

## 07: Baseline Configuration Conflicts and Cross-Backbone Architecture Mismatch

* **Location**: Main Table 3, Published Appendix p. 3, `arXiv v4` Appendix §1.1, and official baseline repositories.
* **Core Issues**:
  1. **Two Additional Baseline Backbone Conflicts**: In the `arXiv v4` appendix, the paper states the following configurations (please clarify whether the published TMLR runs used the same setups):
     * **Counting Guidance**: Claims "default SDXL," whereas the official code hardcodes **SD 1.4** (and the original paper only uses SD 1.4 and SD 2.1, with no default SDXL implementation).
     * **InstanceDiffusion**: Claims the "official released SDXL checkpoint," whereas the official backbone is **SD 1.5** (SDXL is only an optional refiner not enabled in the original paper's quantitative experiments).
  2. **Missing Layer Mapping for SD3.5**: Main Table 3 reports replacing the backbone with **SD3.5**, but Appendix p. 3 only defines feature extraction at the **U-Net mid-block and first upsampling block**. SD3.5 uses a pure Transformer architecture (MMDiT-X) with no U-Net upsampling blocks, and no layer mapping or feature-injection scheme is provided.

## 08: Multiple Contradictions Between Main Text and Tables

* **Misplaced Table Header**: Main text defines `CountLoop-S` as single-category, but published Table 1 places it under the Multi-category header (the project webpage moves it back to single-category).
* **Contradictory Evaluation Scope**: §4.2 states that `InstanceDiffusion` and `Qwen-Image` were evaluated only on `CountLoop-S`, yet Table 1 reports full metrics for both across all 4 benchmarks.
* **Overstated Error Reduction**: §4.2 claims MAE $7.59$ is "less than half" of $14.55$, whereas $14.55 / 2 = 7.275$ (the actual reduction is $47.84\%$, not over half).
* **Omitted Better Result**: §4.2 states the lowest `COCO-Count` MAE is $0.45$, overlooking $0.32$ from the enhanced variant on the very next row of the same table.
* **Selective Conclusion**: The Table 2a discussion claims the weakest planner+critic combination still outperforms 3DIS, but it only leads on MAE ($12.40$ vs. $14.55$) while trailing significantly on Spatial score ($0.70$ vs. $0.76$).
* **Unpaired Subset Comparison**: Commercial model `Nano Banana Pro` was evaluated on a 100-prompt subset (MAE $19.06$), yet the text directly compares it against CountLoop's full 200-prompt MAE ($7.59$) without providing paired results on the same 100-prompt subset.

---

## Requested Materials for Verification

To resolve the discrepancies above, please provide:
1. Verifiable bibliographic sources for *Theatron: Layout Generation (2024)* and explanations/corrections for the misattributed citations.
2. Per-prompt predictions, tier assignments, and aggregation scripts reconciling Main Table 1 with Appendix Table 3 (and Appendix Figure 3).
3. The exact adaptation code, checkpoints, and logs used to run *CountGen* on $30\text{--}200$ instances (as well as the actual backbone setups for *Counting Guidance* and *InstanceDiffusion*).
4. The working CountLoop codebase corresponding to the published tables, the full 200-prompt `CountLoop-S` benchmark files, and raw round logs for Figure 10.

*Note: These issues were identified while reading your paper—they were not automatically generated by AI (only language-polished), and all findings above have been manually verified.*