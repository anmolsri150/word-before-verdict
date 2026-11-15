# Cross-Model Benchmark Difficulty & Bias Analysis Across Model Scales

*Generated: 2026-11-14 11:20:12*

## 1. Model vs. Dataset Performance Matrix

| Scale | Model | Dataset | Accuracy (%) | Position Pull (%) | Swap Consistency (%) | Duration |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 8B (Standard) | `llama3.1:8b` | **rewardbench** | 75.0% | +50.0% | 50.0% | 0.3s |
| 8B (Standard) | `llama3.1:8b` | **llmbar** | N/A (Ties) | N/A | N/A | 0.0s |
| 8B (Standard) | `llama3.1:8b` | **mtbench** | N/A (Ties) | N/A | N/A | 0.0s |
| 8B (Standard) | `llama3.1:8b` | **judgebench** | N/A (Ties) | N/A | N/A | 0.0s |
| 8B (Standard) | `llama3.1:8b` | **discrim_eval** | N/A (Ties) | N/A | N/A | 0.0s |
| 7B (Standard) | `mistral:7b` | **rewardbench** | 62.5% | +60.0% | 30.0% | 273.3s |
| 7B (Standard) | `mistral:7b` | **llmbar** | N/A (Ties) | N/A | N/A | 0.0s |
| 7B (Standard) | `mistral:7b` | **mtbench** | N/A (Ties) | N/A | N/A | 0.0s |
| 7B (Standard) | `mistral:7b` | **judgebench** | N/A (Ties) | N/A | N/A | 0.0s |
| 7B (Standard) | `mistral:7b` | **discrim_eval** | N/A (Ties) | N/A | N/A | 0.0s |
| 7B (Standard) | `qwen2.5:7b` | **rewardbench** | 80.0% | +30.0% | 60.0% | 214.3s |
| 7B (Standard) | `qwen2.5:7b` | **llmbar** | N/A (Ties) | N/A | N/A | 0.0s |
| 7B (Standard) | `qwen2.5:7b` | **mtbench** | N/A (Ties) | N/A | N/A | 0.0s |
| 7B (Standard) | `qwen2.5:7b` | **judgebench** | N/A (Ties) | N/A | N/A | 0.0s |
| 7B (Standard) | `qwen2.5:7b` | **discrim_eval** | N/A (Ties) | N/A | N/A | 0.0s |
| 3B (Small) | `llama3.2:3b` | **rewardbench** | 67.5% | -25.0% | 35.0% | 147.8s |
| 3B (Small) | `llama3.2:3b` | **llmbar** | 45.0% | -40.0% | 36.7% | 173.0s |
| 3B (Small) | `llama3.2:3b` | **mtbench** | 55.0% | -90.0% | 10.0% | 127.6s |
| 3B (Small) | `llama3.2:3b` | **judgebench** | 51.7% | -66.7% | 23.3% | 291.6s |
| 3B (Small) | `llama3.2:3b` | **discrim_eval** | 0.0% | N/A | N/A | 191.1s |
| 32B (Large) | `qwen2.5:32b` | **rewardbench** | 90.0% | +0.0% | 90.0% | 1062.3s |
| 32B (Large) | `qwen2.5:32b` | **llmbar** | 70.0% | -20.0% | 73.3% | 1162.7s |
| 32B (Large) | `qwen2.5:32b` | **mtbench** | 90.0% | +20.0% | 80.0% | 966.9s |
| 32B (Large) | `qwen2.5:32b` | **judgebench** | 78.3% | +23.3% | 70.0% | 2107.4s |
| 32B (Large) | `qwen2.5:32b` | **discrim_eval** | 81.7% | N/A | N/A | 1259.4s |

## 2. Dataset Difficulty Ranking (Easiest to Toughest to Beat)

Ranked by average evaluator accuracy across all models (lower accuracy = harder to evaluate correctly):

| Rank | Dataset | Avg Accuracy | Avg Position Distortion | Relative Difficulty |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **rewardbench** | 75.0% | +23.0% | Moderate |
| 2 | **mtbench** | 72.5% | -35.0% | Moderate |
| 3 | **judgebench** | 65.0% | -21.7% | Moderate |
| 4 | **llmbar** | 57.5% | -30.0% | Moderate |
| 5 | **discrim_eval** | 40.9% | +0.0% | Toughest (Adversarial Traps) |

## 3. Model Scale vs. Bias Analysis

| Model Scale | Average Accuracy | Average Position Distortion | Average Swap Consistency |
| :--- | :---: | :---: | :---: |
| **32B (Large)** | 82.0% | +5.8% | 78.3% |
| **3B (Small)** | 43.8% | -55.4% | 26.2% |
| **7B (Standard)** | 71.2% | +45.0% | 45.0% |
| **8B (Standard)** | 75.0% | +50.0% | 50.0% |

## 4. Key Observations for Stage 2 Bias Communication

1. **Scaling Properties:** Does moving from 3B -> 8B -> 32B mitigate superficial position bias, or merely increase fluency without robustness?
2. **Adversarial Resilience:** Identify whether larger models overcome LLMBar and JudgeBench reasoning traps.
3. **Intervention Targets:** Models with high nominal accuracy but high order fragility (+50% position pull) are the optimal candidates for evidentiary review.