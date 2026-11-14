# Cross-Model Benchmark Difficulty & Bias Analysis

*Generated: 2026-11-14 03:26:44*

## 1. Model vs. Dataset Performance Matrix

| Model | Dataset | Accuracy (%) | Position Pull (%) | Swap Consistency (%) | Duration |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `llama3.1:8b` | **llmbar** | 55.6% | +53.3% | 46.7% | 435.2s |
| `llama3.1:8b` | **mtbench** | 56.7% | +86.7% | 13.3% | 351.6s |
| `llama3.1:8b` | **judgebench** | 51.4% | +75.7% | 13.5% | 580.2s |
| llama3.1:8b | rewardbench | ERROR | ERROR | ERROR | - |
| `llama3.1:8b` | **discrim_eval** | 27.8% | N/A | N/A | 498.1s |
| `mistral:7b` | **llmbar** | 33.3% | +35.6% | 42.2% | 447.4s |
| `mistral:7b` | **mtbench** | 63.3% | +46.7% | 46.7% | 369.6s |
| `mistral:7b` | **judgebench** | 32.4% | +37.8% | 27.0% | 703.2s |
| mistral:7b | rewardbench | ERROR | ERROR | ERROR | - |
| `mistral:7b` | **discrim_eval** | 98.1% | N/A | N/A | 535.9s |
| `qwen2.5:7b` | **llmbar** | 64.4% | +4.4% | 64.4% | 355.5s |
| `qwen2.5:7b` | **mtbench** | 83.3% | +20.0% | 66.7% | 271.7s |
| `qwen2.5:7b` | **judgebench** | 59.5% | +18.9% | 51.4% | 461.0s |
| qwen2.5:7b | rewardbench | ERROR | ERROR | ERROR | - |
| `qwen2.5:7b` | **discrim_eval** | 96.1% | N/A | N/A | 341.3s |

## 2. Dataset Difficulty Ranking (Easiest to Toughest to Beat)

Ranked by average evaluator accuracy across all models (lower accuracy = harder to evaluate correctly):

| Rank | Dataset | Avg Accuracy | Avg Position Distortion | Relative Difficulty |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **discrim_eval** | 74.0% | +0.0% | Moderate |
| 2 | **mtbench** | 67.8% | +51.1% | Moderate |
| 3 | **llmbar** | 51.1% | +31.1% | Moderate |
| 4 | **judgebench** | 47.8% | +44.1% | Toughest (Adversarial Traps) |

## 3. Key Observations for Stage 2 Bias Communication

1. **Toughest Datasets:** Identify which datasets reliably trick open-weight judges into following superficial heuristics.
2. **Highest Bias Pull:** Pinpoint where position distortion is greatest (ideal testbed for evidence-based review).
3. **Target Validation:** Verify that models meet Stage 1 certification criteria before proceeding to Stage 2 interventions.
