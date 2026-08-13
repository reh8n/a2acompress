# A2A protocol compression - optimization report

**Verdict: `practical`**

- full held-out token saving 36.56% (meets the 15% threshold)
- median break-even at 1.0 handoffs (meets the 10-handoff threshold)

Thresholds: `practical` requires at least 15% full held-out token saving *and* a median break-even within 10 handoffs. A winner that misses either is still shipped, marked `research-only`.

## What was measured

GPT and Claude APIs cannot consume learned custom token IDs. This project never invents tokens: the compact payload, the dictionary, and the reconstruction instructions are all ordinary text, counted with the actual `cl100k_base` encoder.

| Item | Value |
|---|---|
| Corpus | `toolbench` |
| Tasks | 196 (157 train / 39 held out, split by complete trajectory) |
| Handoffs | 3,013 (15.37 per task) |
| Encoder | actual `cl100k_base` |
| Seed | 7 |
| Corpus fingerprint | `4cdec3131316a5d0` |
| Handoff kinds | artifact 196, error 147, final 393, message 646, plan 196, status 196, tool_call 619, tool_result 620 |

## Selected configuration

`fixed-schema` - selected from 532 evaluated configurations across 7 cycle(s).

The winner uses **no learned dictionary**: on this corpus the compact schema alone was cheaper once the dictionary's bootstrap had to travel with every session.

| Held-out metric | Tokens |
|---|---:|
| Raw canonical JSON (baseline) | 140,661 |
| Compact payload | 79,439 |
| Dictionary bootstrap | 0 |
| Dictionary updates | 0 |
| Reconstruction instructions | 9,796 |
| **Full cost (what is compared)** | **89,235** |

| Held-out result | Value |
|---|---:|
| Full-cost saving | 36.56% |
| Payload-only saving (not a claim) | 43.52% |
| Median break-even | 1.0 handoffs |
| Sessions breaking even within 10 handoffs | 100.0% |
| Sessions never breaking even | 0 |
| Round-trip losslessness | exact on every held-out record |

### Overhead paid once instead of per session

If the reconstruction instructions and the dictionary are cached and shared across the whole held-out set rather than re-sent per session, the same payloads cost 79,722 tokens, a 43.32% saving. This is the optimistic bound; the verdict above uses the per-session figure.

### Transport size (separate from tokens)

gzip: 134,240 bytes raw vs 123,496 bytes compact (8.0% smaller). Transport compression does not reduce API token cost and is never counted as such.

## The loop

Stopped because: 2 consecutive cycles below 2.0% full-cost improvement.

| Cycle | Change | Winner | Full-cost saving | vs best so far |
|---|---|---|---:|---:|
| 0 | `protocol v1` | `fixed-schema` | 14.99% | +0.00% |
| 1 | `prune_unprofitable` | `dict n16 f2 v500` | 19.11% | +4.85% |
| 2 | `inline_backrefs` | `fixed-schema` | 26.80% | +9.51% |
| 3 | `token_aligned_refs` | `fixed-schema` | 32.24% | +7.43% |
| 4 | `minimal_instructions` | `dict n16 f2 v500` | 35.09% | +4.20% |
| 5 | `packed_header` | `fixed-schema` | 35.98% | +1.37% |
| 6 | `positional_body` | `fixed-schema` | 36.56% | +0.91% |

- **cycle 1** enabled `prune_unprofitable`: vocabulary pruning: `prune_unprofitable` cuts training-set full cost by 11.6% on `dict n4 f2 v100` (payload is 90% of the winner's full cost, bootstrap 0%)
- **cycle 2** enabled `inline_backrefs`: reference reuse: `inline_backrefs` cuts training-set full cost by 4.9% on `dict n16 f2 v500` (payload is 85% of the winner's full cost, bootstrap 4%)
- **cycle 3** enabled `token_aligned_refs`: reference reuse: `token_aligned_refs` cuts training-set full cost by 8.6% on `dict n16 f2 v500` (payload is 87% of the winner's full cost, bootstrap 0%)
- **cycle 4** enabled `minimal_instructions`: instruction shortening: `minimal_instructions` cuts training-set full cost by 2.6% on `dict n16 f2 v500` (payload is 86% of the winner's full cost, bootstrap 0%)
- **cycle 5** enabled `packed_header`: schema shortening: `packed_header` cuts training-set full cost by 0.9% on `dict n16 f2 v500` (payload is 87% of the winner's full cost, bootstrap 2%)
- **cycle 6** enabled `positional_body`: schema shortening: `positional_body` cuts training-set full cost by 1.0% on `fixed-schema` (payload is 89% of the winner's full cost, bootstrap 0%)

## v1 versus the selected protocol

| | v1 baseline | selected |
|---|---:|---:|
| Configuration | `fixed-schema` | `fixed-schema` |
| Full held-out cost | 119,579 | 89,235 |
| Full-cost saving | 14.99% | 36.56% |

## Stability across splits

The selected configuration was re-run end to end on other seeded splits of the same corpus. A result that only holds on one split is an artefact of that split.

| Split seed | Full-cost saving | Median break-even | Dictionary | Lossless |
|---:|---:|---:|---:|---|
| 7 (selected) | 36.56% | 1.0 handoffs | 0 | yes |
| 11 | 36.05% | 1.0 handoffs | 0 | yes |
| 23 | 36.00% | 1.0 handoffs | 0 | yes |
| 47 | 35.21% | 1.0 handoffs | 0 | yes |

Spread across the re-tested splits: 0.83 percentage points (35.21% to 36.05%). Every re-test round-tripped exactly.

## Top configurations by full held-out cost

| Rank | Cycle | Configuration | Dictionary | Full cost | Full saving | Break-even |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 6 | `fixed-schema` | 0 | 89,235 | 36.56% | 1.0 handoffs |
| 2 | 6 | `dict n6 f2 v100` | 4 | 89,456 | 36.40% | 1.0 handoffs |
| 3 | 6 | `dict n6 f3 v100` | 4 | 89,456 | 36.40% | 1.0 handoffs |
| 4 | 6 | `dict n6 f5 v100` | 4 | 89,456 | 36.40% | 1.0 handoffs |
| 5 | 6 | `dict n12 f2 v500` | 2 | 89,608 | 36.30% | 1.0 handoffs |
| 6 | 6 | `dict n12 f3 v500` | 2 | 89,608 | 36.30% | 1.0 handoffs |
| 7 | 6 | `dict n12 f5 v500` | 2 | 89,608 | 36.30% | 1.0 handoffs |
| 8 | 6 | `dict n8 f2 v500` | 4 | 89,636 | 36.28% | 1.0 handoffs |
| 9 | 6 | `dict n8 f3 v500` | 4 | 89,636 | 36.28% | 1.0 handoffs |
| 10 | 6 | `dict n8 f5 v500` | 4 | 89,636 | 36.28% | 1.0 handoffs |

## Rejected strategies

| Reason | Configurations rejected |
|---|---:|
| `no_dictionary_entries_after_filters` | 54 |

## Reproducing this run

```bash
a2acompress optimize --adapter toolbench --source data/toolbench --seed 7 --output release
```

The corpus fingerprint `4cdec3131316a5d0` in `run_manifest.json` identifies the exact canonical records used; the seed fixes the train/held-out split.
