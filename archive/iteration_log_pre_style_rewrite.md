# Iteration Log

## Entry 1 — Baseline

| Field | Value |
| --- | --- |
| Change | Baseline config (threshold=0.75, weights=0.4/0.4/0.2) |
| Reason | Starting point — establish baseline metrics before tuning |
| Metric Before | — |
| Metric After | Fallback rate: 25%, Style: 0.678, Groundedness: 0.950, Final score mean: 0.830 |
| Delta | — |
| Keep? | No — fallback rate 25% is below the 30–40% target; style score 0.678 well below 0.90 target |

---

## Entry 2 — Raised fallback threshold

| Field | Value |
| --- | --- |
| Change | Raised fallback threshold from 0.75 to 0.85 |
| Reason | Fallback rate 25% was below 30–40% target; threshold controls the deliver/fallback split |
| Metric Before | Fallback rate: 25%, Final score mean: 0.830 |
| Metric After | Fallback rate: 75%, Final score mean: 0.828 |
| Delta | Fallback rate: +50pp; Final score: −0.002 |
| Keep? | No — overcorrected; fallback rate jumped from 25% to 75%, well above the 40% ceiling |

---

---

## Entry 3 — Narrowed threshold to midpoint

| Field | Value |
| --- | --- |
| Change | Lowered fallback threshold from 0.85 to 0.82 |
| Reason | Iteration-2 overcorrected to 75% fallback; 0.82 is midpoint between 0.75 and 0.85 |
| Metric Before | Fallback rate: 75%, Style: 0.664, Final score mean: 0.828 |
| Metric After | Fallback rate: 58.3%, Style: 0.662, Final score mean: 0.825 |
| Delta | Fallback rate: −16.7pp; Final score: −0.003 |
| Keep? | No — fallback rate still well above 40% ceiling; style score unchanged at ~0.66 regardless of threshold |

---

## Summary Table

| # | Change | Reason | Key Metric Before | Key Metric After | Keep? |
| --- | --- | --- | --- | --- | --- |
| 1 | Baseline (threshold=0.75, weights=0.4/0.4/0.2) | Starting point | — | Fallback: 25%, Style: 0.678, Final: 0.830 | No |
| 2 | Raised threshold to 0.85 | Fallback rate below 30–40% target | Fallback: 25%, Final: 0.830 | Fallback: 75%, Final: 0.828 | No |
| 3 | Lowered threshold to 0.82 | Iteration-2 overcorrected to 75% | Fallback: 75%, Final: 0.828 | Fallback: 58.3%, Final: 0.825 | No |
