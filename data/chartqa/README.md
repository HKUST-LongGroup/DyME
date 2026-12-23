# ChartQA training data

Each file pairs ChartQA training questions with a reasoning trace in the `hint` field. The three files are the Low, Medium and High quality levels from Section 4.1 of the paper.

| File | Level in the paper | Trace style | Avg. words per trace |
| --- | --- | --- | --- |
| `train_low.json` | Low (Undesigned) | unstructured | ~89 |
| `train_medium.json` | Medium (Standard) | semi-structured, from Qwen2.5-14B | ~80 |
| `train_high.json` | High (Premium) | highly structured, from GPT-4o | ~142 |

To count words, we split the `hint` field on whitespace and average over all entries in each file.

The `human_or_machine` field marks where each question comes from in the official ChartQA train set: 0 for human-written questions, 1 for machine-generated ones. `data_utils/chart/data_collector.py` keeps only entries with 0. The first release of `train_high.json` did not have this field, so the filter kept every High entry. We later added it by matching each entry's image and question against the official ChartQA train files.

## Notes on the paper

### Section 4.1: trace lengths

The paper lists ~80 words for Low and ~89 words for Medium. We swapped these two numbers when writing the paper: Low traces average ~89 words and Medium traces ~80 words. The file labels are correct, and the contents match the paper's description of each level and the examples in Table S8.

### Supplementary Figure S2

The DyME curve comes from the SFT/(SFT + RL) ratio we logged at each step of a DyME training run. We did not train CHORD or LUFFY for this figure. We plotted their curves from the functions in their papers: the global weight μ(t) for CHORD, and the shaping function f(x) = x/(x + γ) with γ = 0.1 for LUFFY. These two curves illustrate how the off-policy share changes over training under each method's setting. The caption does not say this, so we note it here.
