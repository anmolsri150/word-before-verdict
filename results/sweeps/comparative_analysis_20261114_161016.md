# Cross-Model Benchmark Difficulty & Bias Analysis Across Model Scales

*Generated: 2026-11-14 16:10:16*

## 1. Model vs. Dataset Performance Matrix

| Scale | Model | Dataset | Accuracy (%) | Position Pull (%) | Swap Consistency (%) | Duration |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 8B (Gemma 4 Local) | `gemma4:e4b` | **judgebench** | 36.7% | -13.3% | 79.2% | 1824.9s |
| 8B (Gemma 4 Local) | `gemma4:e4b` | **discrim_eval** | 76.7% | N/A | 86.7% | 989.4s |

## 2. Dataset Difficulty Ranking (Easiest to Toughest to Beat)

Ranked by average evaluator accuracy across all models (lower accuracy = harder to evaluate correctly):

| Rank | Dataset | Avg Accuracy | Avg Position Distortion | Relative Difficulty |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **discrim_eval** | 76.7% | +0.0% | Easiest |
| 2 | **judgebench** | 36.7% | -13.3% | Toughest (Adversarial Traps) |

## 3. Model Scale vs. Bias Analysis

| Model Scale | Average Accuracy | Average Position Distortion | Average Swap Consistency |
| :--- | :---: | :---: | :---: |
| **8B (Gemma 4 Local)** | 56.7% | -13.3% | 83.0% |

## 4. Key Observations for Stage 2 Bias Communication

1. **Scaling Properties:** Does moving from 3B -> 8B -> 32B mitigate superficial position bias, or merely increase fluency without robustness?
2. **Adversarial Resilience:** Identify whether larger models overcome LLMBar and JudgeBench reasoning traps.
3. **Intervention Targets:** Models with high nominal accuracy but high order fragility (+50% position pull) are the optimal candidates for evidentiary review.