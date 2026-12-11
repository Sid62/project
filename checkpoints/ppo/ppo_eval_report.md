# PPO-ACDS Promotion Gate Evaluation Report (A5 vs A6)

- **Checkpoint:** `C:\Users\siddh\Downloads\DACA-HMAS-main\DACA-HMAS-main\DACA-HMAS-main\checkpoints\ppo\acds_policy.pt`
- **Training attempt:** `2`
- **Verdict (`promoted`):** `True`

## Gate Checks
- `official_no_regression`: **PASS**
- `extended_non_inferior`: **PASS**
- `no_cost_explosion`: **PASS**
- `shield_integrity`: **PASS**
- `determinism`: **PASS**

## Official Evaluation Seeds (1-15)
- Pooled mean success: A5 = 88.28%, A6 = 88.56%, Δ = +0.28 pp
- Shield violations = 0, fallbacks = 0, mean agreement = 0.9986

| Scenario | N | A5 (%) | A6 (%) | Δ (pp) | 95% Boot CI | t-p (Holm) | Wilcoxon-p (Holm) | B / E / W | Steps (A5/A6) | Switches (A5/A6) | Cloud Calls (A5/A6) | Override Rate |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|
| logistics | 15 | 90.00 | 90.00 | +0.00 | [+0.00, +0.00] | 1.0000 | 1.0000 | 0/15/0 | 175.8/175.8 | 4.80/4.80 | 2.20/2.20 | 0.0050 |
| inspection | 15 | 90.83 | 91.67 | +0.83 | [+0.00, +2.50] | 1.0000 | 0.9519 | 1/14/0 | 187.1/186.3 | 5.13/5.07 | 2.20/2.13 | 0.0062 |
| search_rescue | 15 | 84.00 | 84.00 | +0.00 | [+0.00, +0.00] | 1.0000 | 1.0000 | 0/15/0 | 195.5/195.5 | 5.27/5.27 | 2.47/2.40 | 0.0071 |

## Extended Held-Out Test Seeds (9001-9100)
- Pooled mean success: A5 = 89.65%, A6 = 89.71%, Δ = +0.07 pp
- Shield violations = 0, fallbacks = 0, mean agreement = 0.9980

| Scenario | N | A5 (%) | A6 (%) | Δ (pp) | 95% Boot CI | t-p (Holm) | Wilcoxon-p (Holm) | B / E / W | Steps (A5/A6) | Switches (A5/A6) | Cloud Calls (A5/A6) | Override Rate |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|
| logistics | 100 | 92.67 | 92.67 | +0.00 | [+0.00, +0.00] | 1.0000 | 1.0000 | 0/100/0 | 170.6/170.7 | 4.68/4.68 | 2.23/2.23 | 0.0097 |
| inspection | 100 | 89.38 | 89.38 | +0.00 | [+0.00, +0.00] | 1.0000 | 1.0000 | 0/100/0 | 191.5/191.6 | 5.12/5.14 | 2.10/2.10 | 0.0067 |
| search_rescue | 100 | 86.90 | 87.10 | +0.20 | [+0.00, +0.50] | 0.4750 | 0.4719 | 2/98/0 | 192.3/192.1 | 5.32/5.33 | 2.33/2.33 | 0.0074 |
