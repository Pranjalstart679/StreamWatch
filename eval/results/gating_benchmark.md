# Event-Gating & False-Alarm Reduction Benchmark

- Clips evaluated: 24 (360s total video at 10 FPS)
- VLM Call Reduction vs 1-FPS Baseline: 74.44% (92 vs 360 calls)
- False-Alarm Rate Reduction vs Tier 1 Rules Only: 100.00%
- Investigation Latency (MockVLM + Tools): p50=14.28 ms, p95=21.76 ms

| System | VLM Calls | Precision | Recall | F1 | False-Alarm Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline A (Naive 1-FPS VLM) | 360 | - | - | - | - |
| Baseline B (Tier 1 Rules Only) | 0 | 0.6000 | 1.0000 | 0.7500 | 0.6667 |
| StreamWatch (Tier 1 + Tier 2) | 92 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
