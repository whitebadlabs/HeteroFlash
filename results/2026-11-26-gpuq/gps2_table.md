| point | rounds | tok/s med (per round) | vs ref | tok/s med, filter 200 | dropped req/round | late live | committed/cycle | ms/cycle | MoE blocked ms/win | late blocked | main server ms | late server ms | late req/win | late experts/late win | server ms/win | lane req/win | main rt ms | late rt ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k8n | 4 | 31.15 (30.9 / 31.4 / 31.0 / 31.3) | +0.0% | 31.15 | 0/0/0/0 | n | 2.838 | 91.1 | 8.01 | 0.00 | 1.062 | 0.000 | 0.0 | 0.00 | 44.6 | 0.0 | 1.205 | 0.000 |
| L32n | 4 | 43.42 (43.1 / 43.5 / 43.3 / 43.5) | +39.4% | 43.42 | 0/0/0/0 | y | 2.886 | 66.5 | 10.21 | 0.03 | 0.508 | 0.445 | 41.0 | 5.74 | 39.6 | 41.0 | 0.655 | 1.179 |
