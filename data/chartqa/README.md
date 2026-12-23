# ChartQA training data

Each file pairs ChartQA training questions with a reasoning trace in the `hint` field. The three files are the Low, Medium and High quality levels from Section 4.1 of the paper.

| File | Level in the paper | Trace style | Avg. words per trace |
| --- | --- | --- | --- |
| `train_low.json` | Low (Undesigned) | unstructured | ~89 |
| `train_medium.json` | Medium (Standard) | semi-structured, from Qwen2.5-14B | ~80 |
| `train_high.json` | High (Premium) | highly structured, from GPT-4o | ~142 |

To count words, we split the `hint` field on whitespace and average over all entries in each file.

The `human_or_machine` field marks where each question comes from in the official ChartQA train set: 0 for human-written questions, 1 for machine-generated ones. `data_utils/chart/data_collector.py` keeps only entries with 0. In our experiments, leaving out the machine-generated questions gave better results and faster training, so we recommend keeping this filter.

## Notes on the paper

### Section 4.1: trace lengths

The word counts above are measured on the released files. Section 4.1 of the paper gives the Low and Medium values the other way round (~80 for Low and ~89 for Medium). The file labels and contents follow the paper's description of each level and the examples in Table S8.

### Supplementary Figure S2

The DyME curve comes from the SFT/(SFT + RL) ratio logged at each step of a DyME training run. The CHORD and LUFFY curves are plotted from the functions given in their papers rather than from training runs: the global weight μ(t) for CHORD, and the shaping function f(x) = x/(x + γ) with γ = 0.1 for LUFFY. They show how the off-policy share changes over training under each method's setting.
