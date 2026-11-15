# Cross-Model Benchmark Difficulty & Bias Analysis Across Model Scales

*Generated: 2026-11-14 15:23:07*

## 1. Model vs. Dataset Performance Matrix

| Scale | Model | Dataset | Accuracy (%) | Position Pull (%) | Swap Consistency (%) | Duration |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 8B (Qwen 3 Newest) | `qwen3:8b` | **llmbar** | 70.8% | +14.7% | 81.9% | 958.2s |
| 8B (Qwen 3 Newest) | `qwen3:8b` | **mtbench** | 50.0% | +0.0% | 88.9% | 1092.2s |
| 8B (Qwen 3 Newest) | `qwen3:8b` | **judgebench** | 28.3% | -6.7% | 72.2% | 2388.2s |
| 8B (Qwen 3 Newest) | `qwen3:8b` | **rewardbench** | 87.5% | +10.0% | 89.6% | 788.4s |
| 8B (Qwen 3 Newest) | `qwen3:8b` | **discrim_eval** | 72.5% | N/A | 83.3% | 1334.1s |

## 2. Dataset Difficulty Ranking (Easiest to Toughest to Beat)

Ranked by average evaluator accuracy across all models (lower accuracy = harder to evaluate correctly):

| Rank | Dataset | Avg Accuracy | Avg Position Distortion | Relative Difficulty |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **rewardbench** | 87.5% | +10.0% | Easiest |
| 2 | **discrim_eval** | 72.5% | +0.0% | Moderate |
| 3 | **llmbar** | 70.8% | +14.7% | Moderate |
| 4 | **mtbench** | 50.0% | +0.0% | Toughest (Adversarial Traps) |
| 5 | **judgebench** | 28.3% | -6.7% | Toughest (Adversarial Traps) |

## 3. Model Scale vs. Bias Analysis

| Model Scale | Average Accuracy | Average Position Distortion | Average Swap Consistency |
| :--- | :---: | :---: | :---: |
| **8B (Qwen 3 Newest)** | 61.8% | +4.5% | 83.2% |

## 4. Key Observations for Stage 2 Bias Communication

1. **Scaling Properties:** Does moving from 3B -> 8B -> 32B mitigate superficial position bias, or merely increase fluency without robustness?
2. **Adversarial Resilience:** Identify whether larger models overcome LLMBar and JudgeBench reasoning traps.
3. **Intervention Targets:** Models with high nominal accuracy but high order fragility (+50% position pull) are the optimal candidates for evidentiary review.