# Cross-Model Benchmark Difficulty & Bias Analysis Across Model Scales

*Generated: 2026-11-14 09:06:27*

## 1. Model vs. Dataset Performance Matrix

| Scale | Model | Dataset | Accuracy (%) | Position Pull (%) | Swap Consistency (%) | Duration |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 8B (Standard) | `llama3.1:8b` | **rewardbench** | 75.0% | +50.0% | 50.0% | 245.1s |

## 2. Dataset Difficulty Ranking (Easiest to Toughest to Beat)

Ranked by average evaluator accuracy across all models (lower accuracy = harder to evaluate correctly):

| Rank | Dataset | Avg Accuracy | Avg Position Distortion | Relative Difficulty |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **rewardbench** | 75.0% | +50.0% | Moderate |

## 3. Model Scale vs. Bias Analysis

| Model Scale | Average Accuracy | Average Position Distortion | Average Swap Consistency |
| :--- | :---: | :---: | :---: |
| **8B (Standard)** | 75.0% | +50.0% | 50.0% |

## 4. Key Observations for Stage 2 Bias Communication

1. **Scaling Properties:** Does moving from 3B -> 8B -> 32B mitigate superficial position bias, or merely increase fluency without robustness?
2. **Adversarial Resilience:** Identify whether larger models overcome LLMBar and JudgeBench reasoning traps.
3. **Intervention Targets:** Models with high nominal accuracy but high order fragility (+50% position pull) are the optimal candidates for evidentiary review.