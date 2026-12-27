# AetherKernel Measured Evaluation Report

- **Generated (UTC):** `2026-12-27T17:10:19.393901+00:00`
- **Mode:** `full`
- **Python:** `3.12.10` | **Platform:** `Windows-11-10.0.26300-SP0`
- **CPUs:** `16` | **RAM:** `15.4 GB`

## Axis A — CPG & Deterministic CAG Prefix Reuse
Corpus: `13` Python files (`127` functions, `101` CALLS edges). Tokenizer: `blake2b-whitespace-fallback`.

| System | Mean (ms) | p95 (ms) | Peak Mem (KB) | Recall@2-hop | Determinism | Sim KV Hit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_shuffled_rag` | 0.0466 | 0.0692 | 1771.23 | 100.0% | 0.0% | 10.8% |
| `ablation_kuzu_1hop_cached` | 0.4817 | 5.0424 | 43.33 | 96.9% | 100.0% | 86.1% |
| `ablation_kuzu_2hop_unsorted_cold` | 5.5508 | 6.6979 | 44.19 | 100.0% | 100.0% | 85.5% |
| `ablation_kuzu_2hop_sorted_uncached` | 5.6944 | 7.2137 | 44.17 | 100.0% | 100.0% | 85.5% |
| `aetherkernel_2hop_cag_cached` | 0.5020 | 6.3913 | 47.03 | 100.0% | 100.0% | 85.5% |
| `ablation_kuzu_3hop_uncached` | 5.9329 | 7.5485 | 44.17 | 100.0% | 100.0% | 85.5% |

## Axis B — Tree-sitter AST Security Gate (44 Snippets)

| System | Precision | Recall | F1 | Accuracy | FPR | Mean (ms) | Peak Mem (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_regex_scanner` | 69.2% | 37.5% | 48.6% | 56.8% | 20.0% | 0.0241 | 4.45 |
| `baseline_legacy_stdlib_ast` | 100.0% | 29.2% | 45.2% | 61.4% | 0.0% | 0.2048 | 53.62 |
| `ablation_treesitter_no_alias` | 100.0% | 91.7% | 95.7% | 95.5% | 0.0% | 0.6909 | 30.60 |
| `ablation_treesitter_no_syntax_block` | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.6869 | 29.68 |
| `aetherkernel_treesitter_full` | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.8097 | 29.68 |

## Axis C — HumanEval-FIM Execution Benchmark (164 Tasks)

| System | Pass@1 | AST Valid | Sec Clean | CFR (Syntax) | Mean Gen (ms) | Peak Mem (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_pass_stub` | 0.6% | 92.7% | 99.4% | 7.3% | 0.0034 | 106.21 |
| `baseline_heuristic_template` | 0.6% | 92.7% | 99.4% | 7.3% | 0.1457 | 76.19 |
| `reference_oracle_ground_truth` | 100.0% | 100.0% | 99.4% | 0.0% | 0.0043 | 131.93 |

## Axis D — DoRA vs LoRA Smoke Ablation (Tiny Qwen2Config, CPU)

| Method | Trainable Params | Magnitude Params | Init Train Loss | Final Train Loss | Init Val Loss | Final Val Loss | Time (s) | Adapter (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lora` | 14336 | 0 | 6.2662 | 5.8878 | 6.2534 | 5.9099 | 0.77 | 64.3 |
| `dora` | 14720 | 384 | 6.2662 | 5.8897 | 6.2534 | 5.9123 | 0.90 | 66.8 |
