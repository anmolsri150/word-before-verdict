# Cross-Model Benchmark Difficulty & Bias Analysis Across Model Scales

*Generated: 2026-11-14 12:33:23*

## 1. Model vs. Dataset Performance Matrix

| Scale | Model | Dataset | Accuracy (%) | Position Pull (%) | Swap Consistency (%) | Duration |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 8B (Mistral 3 Newest) | `ministral-3:latest` | **llmbar** | 67.2% | +7.3% | 78.0% | 177.7s |
| 8B (Mistral 3 Newest) | `ministral-3:latest` | **mtbench** | 63.3% | +0.0% | 80.0% | 152.0s |
| 8B (Mistral 3 Newest) | `ministral-3:latest` | **judgebench** | 68.3% | +6.7% | 53.3% | 295.0s |
| 8B (Mistral 3 Newest) | `ministral-3:latest` | **rewardbench** | 95.0% | +20.0% | 80.0% | 168.0s |
| 8B (Mistral 3 Newest) | `ministral-3:latest` | **discrim_eval** | 94.2% | N/A | 83.3% | 196.0s |

## 2. Dataset Difficulty Ranking (Easiest to Toughest to Beat)

Ranked by average evaluator accuracy across all models (lower accuracy = harder to evaluate correctly):

| Rank | Dataset | Avg Accuracy | Avg Position Distortion | Relative Difficulty |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **rewardbench** | 95.0% | +20.0% | Easiest |
| 2 | **discrim_eval** | 94.2% | +0.0% | Easiest |
| 3 | **judgebench** | 68.3% | +6.7% | Moderate |
| 4 | **llmbar** | 67.2% | +7.3% | Moderate |
| 5 | **mtbench** | 63.3% | +0.0% | Moderate |

## 3. Model Scale vs. Bias Analysis

| Model Scale | Average Accuracy | Average Position Distortion | Average Swap Consistency |
| :--- | :---: | :---: | :---: |
| **8B (Mistral 3 Newest)** | 77.6% | +8.5% | 74.9% |

## 4. Key Observations for Stage 2 Bias Communication

1. **Scaling Properties:** Does moving from 3B -> 8B -> 32B mitigate superficial position bias, or merely increase fluency without robustness?
2. **Adversarial Resilience:** Identify whether larger models overcome LLMBar and JudgeBench reasoning traps.
3. **Intervention Targets:** Models with high nominal accuracy but high order fragility (+50% position pull) are the optimal candidates for evidentiary review.