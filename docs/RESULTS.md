# FinRecon-Forge-4B: results and method

## The problem
Indian filings mix lakhs, crores and millions, standalone and consolidated columns, and pages of boilerplate. A fluent answer with a wrong figure is worse than no answer.

## The idea
The model writes a short reconciliation audit, then a JSON record with quoted evidence, units, formula and result. A deterministic Python verifier checks spans, unit conversions, arithmetic and abstention. Undisclosed figures must be declined.

## Data: adapted with Adaption, gated by code
- 1,942 training rows from 30 pre-1-October-2026 filings and circulars.
- Adaption "Improve Data Quality" with an accounting-specific instruction set.
- 1,270 rewrites kept, 672 replaced with verified rows (also saved as preference pairs). All 1,942 pass the verifier.
- Fixed 26 inverted regulatory questions; rejected 335 rewrites that dropped the computed value.

## Evaluation
Frozen exam: 300 questions from filings after 1 October 2026 (clean / out-of-distribution with unanswerable traps / filler-page noise), hashed before training, never uploaded to Adaption. Decisions use a separate 100-question dev set.

| Dev, 100 questions | Base Qwen3.5-4B | Round 1 (ours) |
| :--- | :--- | :--- |
| **Answer accuracy** (right answer status and final value) | 55% | **82%** |
| Fully verified (format, evidence, math and answer all pass) | 0% | 78% (95% CI 64–91) |
| Abstention F1 | 0 | 100 |

Answer accuracy is the fair headline for comparing models: it checks whether the final answer is right. "Fully verified" also needs the exact output contract, which the untuned base never follows (0% by format alone), so we show it as the production bar, not as a reasoning comparison.

## Two rounds
Round 1 and Round 2 tie on dev (78% each, McNemar p = 1.0). We ship Round 1 (`fb33e66b`) for its higher Adaption win rate. The one-retry harness added one question, within noise, so no gain is claimed.

## Limits
Cross-table reconciliation (52%) and energy/telecom/FMCG filings (42%) are weakest. Samples are small.

## Frozen-exam results
Each split has 100 questions, same scorer as dev. A and B use the plain prompt. C uses the harness (page filter and one repair retry).

| Frozen exam | Base, answer accuracy | Round 1, answer accuracy | Round 1, fully verified |
| :--- | :--- | :--- | :--- |
| A: clean post-October | 65% | **90%** | 84% (95% CI 74–92) |
| B: out-of-distribution, with traps | 68% | **94%** | 51% (95% CI 39–63) |
| C: A's questions buried in filler pages | 61% | **87%** | 77% (95% CI 65–87) |

Answer accuracy checks answer status and the final computed value. Fully verified also needs format, evidence and the scope label. Base is 0% fully verified on all splits, because it never follows the output format.

- Split A: cross-table 44/57, regulatory 28/31, unit conversion 6/6, single table 6/6.
- Split B: abstention F1 98.7 (39 of 40 traps declined).
- Why B strict is low: 39 of the 44 scope questions are lost on the scope label alone. The answer key says `not_applicable`; the model says `consolidated` or `standalone`. We report the strict score unchanged and did not edit the frozen key.

Split C, read with care:

- All 100 prompts ran. Long prompts (up to about 15,000 tokens) first ran out of memory on 16 GB GPUs; chunked prefill (`--prefill-chunk-size 2048`) fixed it and the remaining rows were rerun that way.
- Fully verified drops from 84% on A to 77% on the same questions in filler pages: 9 lost, 2 gained, McNemar p = 0.065. Suggestive, not significant.
- C and A use different prompting modes (page filter on C only), so this is not a pure filler-noise test.
- Base: 61% answer accuracy on C (95% CI 50 to 72), 0% fully verified; all 100 rows ran with chunked prefill.

See the [README](../README.md#reproduce-the-numbers). Adapter: https://huggingface.co/jay2219/FinRecon-Forge-4B (base Qwen/Qwen3.5-4B, Apache-2.0). Load with `AutoModelForImageTextToText`.
