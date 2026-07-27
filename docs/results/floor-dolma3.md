# GQA baseline noise floor — faithful Dolma3 flow (olmo3dl-ea34)

Matched-arm baseline band that any MLA delta must clear. GQA (current olmo3 default
attention), `--optimizer adamw --lr 1e-3`, `--attn gqa`, `--max-steps 900 --warmup-steps 100
--eval-interval 300`, image `olmo3-bench-v5`, dolma2 tokenizer, local Dolma3 mirror
(`/data/huggingface/dolma3-mirror`, `common_crawl/religion` 000000+000001 train / 000002
held-out), `--lm-eval --downstream`. 3 seeds (0,1,2) per scale; seed drives init AND data order.

## Bands (final @ step 900)

### olmo3_60M
| seed | train/CE | heldout/CE | hellaswag (len-norm acc) |
|------|----------|------------|--------------------------|
| 0 | 4.104 | 4.017 | 0.2584 |
| 1 | 4.118 | 4.019 | 0.2544 |
| 2 | 4.190 | 4.025 | 0.2513 |
| **mean ± sd** | **4.137 ± 0.038** | **4.020 ± 0.003** | **0.2547 ± 0.0029** |

### olmo3_190M
| seed | train/CE | heldout/CE | hellaswag (len-norm acc) |
|------|----------|------------|--------------------------|
| 0 | 3.775 | 3.667 | 0.2602 |
| 1 | 3.767 | 3.643 | 0.2615 |
| 2 | 3.849 | 3.664 | 0.2587 |
| **mean ± sd** | **3.797 ± 0.037** | **3.658 ± 0.011** | **0.2601 ± 0.0011** |

## Verdict bar for the MLA arm (olmo3dl-da0)
Report **heldout/CE** as the primary signal (train/CE tracks it; hellaswag is floor-bound
near chance ~0.25–0.26 at this 900-step budget — loss leads, exactly as in the Muon deep-dive).
A real MLA delta must clear **~2σ with non-overlapping seed bands**:
- **60M**: heldout/CE band σ = 0.003 → clear ≈ **0.007** (2σ). Very tight.
- **190M**: heldout/CE band σ = 0.011 → clear ≈ **0.021** (2σ).
Both are inside the ~0.05 general bar from the 2.5.0 floor, so this floor is comfortably
discriminating. MLA runs (da0) use the IDENTICAL protocol — only `--attn gqa`→`mla` changes.

Specs: `bench/rail/specs/floor-dolma3-{60M,190M}-adamw-s{0,1,2}.yaml`
(emitted by `bench/rail/gen_floor_dolma3.sh`). Harvest: `scripts/harvest_floor_dolma3.sh`.
Runs completed 2026-07-26/27 on the queueing rail at `--priority low` (VAT-contended, overnight).
