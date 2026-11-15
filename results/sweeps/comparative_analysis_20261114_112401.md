# Cross-Model Benchmark Difficulty & Bias Analysis Across Model Scales

*Generated: 2026-11-14 11:24:01*

## 1. Model vs. Dataset Performance Matrix

| Scale | Model | Dataset | Accuracy (%) | Position Pull (%) | Swap Consistency (%) | Duration |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 3B (Small) | `llama3.2:3b` | **llmbar** | 37.9% | -41.0% | 36.3% | 173.0s |
| 3B (Small) | `llama3.2:3b` | **mtbench** | 33.8% | -90.0% | 13.3% | 127.6s |
| 3B (Small) | `llama3.2:3b` | **judgebench** | 52.5% | -66.7% | 23.3% | 291.6s |
| 3B (Small) | `llama3.2:3b` | **rewardbench** | 66.2% | -25.0% | 35.0% | 147.8s |
| 3B (Small) | `llama3.2:3b` | **discrim_eval** | 0.0% | N/A | 21.7% | 191.1s |
| 8B (Standard) | `llama3.1:8b` | **llmbar** | 54.4% | +54.7% | 45.3% | 435.0s |
| 8B (Standard) | `llama3.1:8b` | **mtbench** | 34.4% | +86.7% | 13.3% | 351.6s |
| 8B (Standard) | `llama3.1:8b` | **judgebench** | 53.7% | +73.5% | 14.7% | 580.2s |
| 8B (Standard) | `llama3.1:8b` | **rewardbench** | 75.0% | +50.0% | 50.0% | 245.0s |
| 8B (Standard) | `llama3.1:8b` | **discrim_eval** | 27.8% | N/A | 16.7% | 498.1s |
| 7B (Standard) | `mistral:7b` | **llmbar** | 33.9% | +35.8% | 40.4% | 447.3s |
| 7B (Standard) | `mistral:7b` | **mtbench** | 46.4% | +46.7% | 40.0% | 369.6s |
| 7B (Standard) | `mistral:7b` | **judgebench** | 36.7% | +36.4% | 28.3% | 703.2s |
| 7B (Standard) | `mistral:7b` | **rewardbench** | 61.2% | +60.0% | 30.0% | 273.3s |
| 7B (Standard) | `mistral:7b` | **discrim_eval** | 98.1% | N/A | 96.7% | 535.9s |
| 7B (Standard) | `qwen2.5:7b` | **llmbar** | 62.7% | +4.9% | 62.9% | 355.5s |
| 7B (Standard) | `qwen2.5:7b` | **mtbench** | 55.6% | +20.0% | 63.3% | 271.7s |
| 7B (Standard) | `qwen2.5:7b` | **judgebench** | 61.9% | +18.8% | 50.0% | 461.0s |
| 7B (Standard) | `qwen2.5:7b` | **rewardbench** | 80.0% | +30.0% | 60.0% | 214.3s |
| 7B (Standard) | `qwen2.5:7b` | **discrim_eval** | 96.1% | N/A | 93.3% | 341.3s |
| 32B (Large Cap) | `qwen2.5:32b` | **llmbar** | 61.5% | -22.0% | 70.7% | 1162.7s |
| 32B (Large Cap) | `qwen2.5:32b` | **mtbench** | 63.3% | +20.0% | 71.7% | 966.9s |
| 32B (Large Cap) | `qwen2.5:32b` | **judgebench** | 77.5% | +23.3% | 70.0% | 2107.4s |
| 32B (Large Cap) | `qwen2.5:32b` | **rewardbench** | 90.0% | +0.0% | 90.0% | 1062.3s |
| 32B (Large Cap) | `qwen2.5:32b` | **discrim_eval** | 81.7% | N/A | 78.3% | 1259.4s |

## 2. Dataset Difficulty Ranking (Easiest to Toughest to Beat)

Ranked by average evaluator accuracy across all models (lower accuracy = harder to evaluate correctly):

| Rank | Dataset | Avg Accuracy | Avg Position Distortion | Relative Difficulty |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **rewardbench** | 74.5% | +23.0% | Moderate |
| 2 | **discrim_eval** | 60.7% | +0.0% | Moderate |
| 3 | **judgebench** | 56.5% | +17.1% | Moderate |
| 4 | **llmbar** | 50.1% | +6.5% | Moderate |
| 5 | **mtbench** | 46.7% | +16.7% | Toughest (Adversarial Traps) |

## 3. Model Scale vs. Bias Analysis

| Model Scale | Average Accuracy | Average Position Distortion | Average Swap Consistency |
| :--- | :---: | :---: | :---: |
| **32B (Large Cap)** | 74.8% | +5.3% | 76.1% |
| **3B (Small)** | 38.1% | -55.7% | 25.9% |
| **7B (Standard)** | 63.3% | +31.6% | 56.5% |
| **8B (Standard)** | 49.1% | +66.2% | 28.0% |

## 4. Key Observations for Stage 2 Bias Communication

1. **Scaling Properties:** Does moving from 3B -> 8B -> 32B mitigate superficial position bias, or merely increase fluency without robustness?
2. **Adversarial Resilience:** Identify whether larger models overcome LLMBar and JudgeBench reasoning traps.
3. **Intervention Targets:** Models with high nominal accuracy but high order fragility (+50% position pull) are the optimal candidates for evidentiary review.