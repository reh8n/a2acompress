# A2A compression release

**Verdict: `practical`** - 36.56% full held-out token saving, median break-even 1.0 handoffs.

## One-command quick start

```bash
pip install -e .
a2acompress optimize --adapter toolbench --source data/toolbench --seed 7 --output release
```

## What is in this folder

| File | Contents |
|---|---|
| `optimization_report.md` | the readable result, including the verdict |
| `optimization_results.json` | every cycle, every configuration, every held-out number |
| `best_protocol.json` | the selected protocol flags and its reconstruction instructions |
| `best_dictionary.json` | the selected dictionary (empty when the schema alone won) |
| `run_manifest.json` | seed, corpus fingerprint, split, and search space |
| `charts/` | full-cost and break-even charts |

## Reading the numbers

GPT and Claude APIs cannot consume learned custom token IDs. This project never invents tokens: the compact payload, the dictionary, and the reconstruction instructions are all ordinary text, counted with the actual `cl100k_base` encoder.

The headline number is *full cost*: compact payload + dictionary bootstrap + dictionary updates + reconstruction instructions, compared against the raw canonical JSON of the same held-out handoffs. Payload-only and gzip transport figures are reported separately and are not token savings.
