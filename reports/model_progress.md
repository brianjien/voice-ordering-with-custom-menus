# Model progress

## Evaluation data

| Dataset | Training | Validation | Reserved test |
| --- | ---: | ---: | ---: |
| Shared text BIO data | 27,350 original + 7,021 augmentations | 6,180 | Not evaluated |
| Menu-matched human audio | 292 clips / 165 tasks | 70 clips / 43 tasks | 69 clips / 38 tasks |

Text data use Amazon Science FoodOrdering, PIZZA, and generated examples. Text validation contains 5,832 synthetic and 348 human PIZZA examples. Audio uses DoorDash Audio Benchmarks: 431 of 444 main-order clips matched their paired restaurant menus. Task IDs and exact audio hashes do not cross audio splits; speaker independence is unknown. Historical Whisper v3/v4 checkpoints overlapped the new holdouts and were excluded from the final comparison.

Exact BIO accuracy measures complete label sequences. Entity F1 measures exact labeled spans. WER measures transcription edits. Handled-turn rate counts ready orders and specific required-choice questions across all selected clips; it is not verified cart accuracy.

## CRF and BERT

**Reason for change:** improve fillers and style/negation handling, then compare both models on shared data with known training provenance.

**Changes:** added 7,021 training-only filler/style examples. CRF also oversamples rare fields and uses phrase/context/negation features. BERT aligns labels to first subwords and selects its checkpoint by validation entity F1.

| Model | Training configuration | Entity F1 | Exact BIO accuracy |
| --- | --- | ---: | ---: |
| CRF | CPU; L-BFGS; c1=c2=0.1; 150 iterations; rare-label oversampling | 99.90% | 99.37% |
| BERT | GPU FP16; bert-base-uncased; 3 epochs; batch 8; learning rate 2e-5; seed 42 | 99.59% | 97.78% |

## Whisper fine-tuning

**Reason for change:** reduce food-order transcription errors using the new audio training partition.

**Changes:** fine-tuned pretrained base.en on 292 training clips with LoRA, training-only gain/noise augmentation, four requested epochs, and seed 42. Checkpoint step 74 (epoch 2) was selected on validation.

| Training evaluation, 70 clips | Pretrained base.en | Fine-tuned base.en |
| --- | ---: | ---: |
| Word errors / reference words | 189/375 | 96/375 |
| WER | 50.40% | 25.60% |
| Exact transcripts | 22/70 | 33/70 |

One repeated hallucination accounts for 59 of the 93 net edits removed; excluding that clip, WER is 33.96% before and 24.80% after fine-tuning. This Transformers evaluation is separate from CUDA pipeline decoding.

| CUDA validation decoding | WER | CRF handled turns |
| --- | ---: | ---: |
| Fine-tuned base.en, no menu hints | 33.60% | 31/70 (44.29%) |
| Fine-tuned base.en, hints | 29.33% | 37/70 (52.86%) |
| Pretrained Turbo, hints | 18.40% | 41/70 (58.57%) |

Pretrained Turbo outperformed the fine-tuned base.en model under CUDA evaluation and became the next ASR baseline.

## Pipeline validation changes

All runs below use the same 70 audio validation clips. Comparisons involving parser replays reuse saved transcripts. Several steps change more than one component, so gains cannot be attributed to a single change in isolation.

| Run | Reason and change | WER | CRF handled | BERT handled |
| --- | --- | ---: | ---: | ---: |
| Turbo + initial parser | Baseline with the stronger pretrained ASR model. | 18.40% | 41/70 (58.57%) | Not run |
| Menu and conversation recovery | Recover shortened names, hot/iced variants, and explicit request context. Train fresh BERT for a paired comparison. | 18.40% | 46/70 (65.71%) | 46/70 (65.71%) |
| Partial restatements and choices | Resolve repeated dish fragments and ask which menu variant is intended. | 18.40% | 49/70 (70.00%) | 49/70 (70.00%) |
| Menu prompt | Provide restaurant context and menu vocabulary through the initial prompt instead of hotwords. | 16.00% | 52/70 (74.29%) | 52/70 (74.29%) |
| Beam 10 + acknowledgment handling | Explore more decoding candidates; handle acknowledgment sounds and explicit item introductions. | 16.00% | 54/70 (77.14%) | 54/70 (77.14%) |
| Compact menu vocabulary | Fit more distinct dish names by reducing repeated variant names. Rejected after regression. | 19.47% | 51/70 (72.86%) | 51/70 (72.86%) |
| Confidence retry | Retry uncertain output without hints and compare ASR confidence. Rejected: confidence sometimes favored incorrect text. | 16.00% | 52/70 (74.29%) | 52/70 (74.29%) |
| Full large-v3, beam 5 | Test the full decoder to improve food-name transcription; keep original menu prompt. | 15.73% | 56/70 (80.00%) | 56/70 (80.00%) |
| Final parser | Ask specific questions about unknown details; recognize explicit future-request lead-ins such as “I’m going to need.” | 15.73% | 57/70 (81.43%) | 57/70 (81.43%) |

**Selected configuration:** pretrained large-v3; original menu prompt; beam 5; CUDA int8_float16; no VAD, compact vocabulary, or confidence retry. The final validation result contains two ready orders and 55 specific clarification turns per backend.

## Fixed reserved-test results

**Reason for evaluation:** measure generalization after selecting the configuration on validation.

**Configuration:** the selected model weights, parser code, and menu/ASR settings were fixed before test inference. BERT reused the same Whisper test transcripts as CRF.

| Measure | Final validation | Reserved test |
| --- | ---: | ---: |
| CRF handling, Whisper text | 57/70 (81.43%) | 43/69 (62.32%) |
| BERT handling, Whisper text | 57/70 (81.43%) | 43/69 (62.32%) |
| CRF handling, human text | 59/70 (84.29%) | 47/69 (68.12%) |
| BERT handling, human text | 58/70 (82.86%) | 46/69 (66.67%) |
| Whisper WER | 59/375 (15.73%) | 54/381 (14.17%) |
| Verified final-cart accuracy | Not measured | Not measured |

Each test pipeline produces one ready order and 42 specific clarification turns. Exact transcripts: 40/69 (57.97%). Handling falls 19.11 percentage points from validation to test despite lower test WER. Human-transcript test handling also remains below 70%, showing that menu/dialogue interpretation remains limiting. BERT does not improve aggregate pipeline handling over CRF.

These main-order clips omit subsequent clarification replies. Required options are missing in 49/69 test clips, so the ready-order count is not a completed-dialogue success rate. The consumed test result is retained; demo-only changes have not been scored as model improvements.

Run evidence: `artifacts/crf_next/metrics.json`, `artifacts/bert/metrics.json`, `artifacts/whisper_new_split/`, and `artifacts/pipeline_validation/`. Fixed test configuration and compact test results: [final_evaluation_config.json](final_evaluation_config.json), [final_test_summary.json](final_test_summary.json).

## Prompted LLM comparison — teammate-reported

**Reason for comparison:** test a general-purpose language model as a structured-order parser alongside the trained taggers.

**Change:** prompt GPT-6.2 Sol with the restaurant menu and transcript to return menu IDs, options, and targeted questions. This is zero-shot prompting, not project-specific fine-tuning or BIO tagging. The repository runner specifies low reasoning effort.

The report describes a later experiment using shared Whisper base.en transcripts on the same 69 previously evaluated clips. Values below are teammate-reported; the raw replay and LLM responses were not available for independent verification.

| Parser | Handled turns | Ready / targeted clarification |
| --- | ---: | ---: |
| CRF v4 | 44/69 (63.77%) | Not supplied |
| BERT | 43/69 (62.32%) | Not supplied |
| Prompted GPT | 52/69 (75.36%) | 2 / 50 |

GPT has the highest reported structural handling rate within this base.en comparison. Different ASR inputs and CRF replay results make this distinct from the frozen large-v3 pipeline test. The comparison is exploratory and post hoc; it does not establish improved verified cart accuracy or a new independent test result. No LLM BIO score, cost/latency comparison, or gold final-cart accuracy was reported.
