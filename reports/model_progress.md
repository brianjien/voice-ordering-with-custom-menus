# Model progress

The CRF, BERT, and Whisper model checkpoints are retained. Earlier audio evaluation results and processed audio cohorts were removed because those recordings guided model and parser changes. No score from that development process is presented as a final test result.

## Current audio protocol

The source is [DoorDash Audio Benchmarks](https://huggingface.co/datasets/doordash/doordash-audio-benchmarks), revision `390df8065efcb2ab74d798d235cf5c42a5ad08b3`, under the [DoorDash dataset license](https://huggingface.co/datasets/doordash/doordash-audio-benchmarks/blob/main/LICENSE). This is a larger new cohort from a source already used in the project, not a new independent recording source. No other accessible English source found in the search combined comparable size, human food orders, transcripts, and paired menus. Source WAV files and transcripts remain in `data/raw/doordash/` for reproducibility. Selection uses each clip's source transcript, task metadata, and paired restaurant menu. It excludes clips without a verified match to an item on that menu; it does not exclude clips for difficult speech or poor model output.

The prepared cohort is in `data/processed/restaurant_audio/`. It contains 431 menu-matched human main-order clips from 444 source clips. Thirteen clips lack a verified menu-item match. The split has 292 training clips in 165 tasks, 70 validation clips in 43 tasks, and 69 reserved test clips in 38 tasks. The split is deterministic with seed 42. Ordering tasks and exact audio hashes do not cross splits. The dataset does not publish speaker identifiers, so speaker independence cannot be guaranteed. `split.json` records manifest hashes; the reserved test manifest SHA-256 is `6ecd04d70a13b0d45bb0516e2a32429fd55dbfd61a48c433baa1ff79adae16a0`. The CLI requires `--final-test` to evaluate it.

The retained fine-tuned Whisper v3/v4 checkpoints trained on source shards 0–4, which include validation and test tasks in this new split. They are retained as historical models but cannot produce an unbiased final result on this test split. A fresh Whisper run must train from the pretrained base using only the new training manifest. The current large-v3-turbo inference model is pretrained; its main-order clips from reserved shards 3–4 were not in prior pipeline evaluations. The parser was developed using other DoorDash tasks. This is a prospective holdout for that pipeline, with this provenance limitation stated openly.

The new validation split may be used to choose a fixed pipeline configuration. The test split stays unevaluated until that choice is final. Current single-turn audio evaluation reports transcription and turn-handling measures; complete-cart accuracy needs a separate dialogue-level evaluation against verified final carts. Because DoorDash is an existing ML benchmark, this reserved split also does not replace the course proposal's team-recorded final test.

## First run on the new validation split

Whisper `openai/whisper-base.en` was fine-tuned from the pretrained base on the 292-clip training split using four requested epochs, training-only gain/noise augmentation, and seed 42 on an NVIDIA GeForce RTX 3050 Ti Laptop GPU. The selected checkpoint was step 74 (epoch 2). Its saved training and validation manifest hashes match the frozen split. The exported model is `artifacts/whisper_new_split/model/`; the run report is `artifacts/whisper_new_split/metrics.json` (SHA-256 `61ade6c26ec25e578b5c8d8f5b4ce2ef6974c2c9f99dec5eab0f9a7c71fdd3a8`). These large artifacts remain local and are not needed in Git history.

| Validation measure, 70 clips | Pretrained baseline | Fresh fine-tune |
| --- | ---: | ---: |
| Word errors / reference words | 189 / 375 | 96 / 375 |
| WER | 50.40% | 25.60% |
| Exact transcripts | 22 / 70 | 33 / 70 |
| Strictly handled turns with CRF v4 parser | 28 / 70 | 36 / 70 |

Fine-tuning improved 21 clips and regressed on five; 44 were unchanged by word-error count. One four-word clip produced a 63-word repeated hallucination before fine-tuning and four edits afterward, accounting for 59 of the 93 net edits removed. Excluding that clip from both runs, WER still improves from 126/371 (33.96%) to 92/371 (24.80%). These are validation results without menu hints and are not directly comparable with earlier results on different recordings or decoding settings.

The CRF parser replay uses the saved validation transcripts and does not rerun Whisper. Strict handling rises from 28/70 to 36/70 (51.43%); the same parser handles 48/70 (68.57%) when given human reference transcripts. There are no ready orders in the fine-tuned replay: its 36 handled turns all ask specific missing-field questions. This replay has no verified cart labels, so exact order accuracy remains unmeasured. The reserved test set has not been scored. The replay artifact is `artifacts/whisper_new_split/validation_parser_replay.json` (SHA-256 `c8391d681dfe666e5a0df3994d54c9a0ed3507f7a29141de8a0ccd3af6deb185`).

## Exported Whisper GPU pipeline validation

The exported `artifacts/whisper_new_split/ctranslate2` model was run on the same 70 validation clips with CUDA `int8_float16`, menu hints enabled, no VAD, and CRF v4. Its manifest hash matches the frozen validation split. It made 110/375 word edits (**29.33% WER**) and transcribed 23/70 clips exactly. The pipeline strictly handled 37/70 turns (**52.86%**): one ready order and 36 specific missing-field questions. One additional turn received a menu-item confirmation, bringing actionable turns to 38/70 (**54.29%**). With human transcripts the same parser strictly handles 48/70 (**68.57%**). The GPU report is `artifacts/whisper_new_split/validation_pipeline_cuda.json` (SHA-256 `ba48f9f435ae4ba90959bd72b096aa60cf68666932fe500f0d3b9a31295debdf`).

This GPU WER is 3.73 percentage points higher than the 25.60% Transformers training evaluation. In a paired clip comparison, GPU decoding improves 16 clips, worsens 22, and leaves 32 unchanged by word-error count. Some GPU outputs repeat or insert menu words, but the difference cannot be attributed to hints alone: inference backend and precision also changed. The paired CUDA comparisons below resolve the ASR choice on validation. Neither the reserved test nor complete-cart accuracy has been evaluated.

## Paired ASR configuration comparison on validation

The two follow-up CUDA runs use the same 70-clip validation manifest, `int8_float16`, no VAD, and CRF v4 parser. The fine-tuned model without menu hints made 126/375 edits (**33.60% WER**), produced 27/70 exact transcripts, and strictly handled 31/70 turns (**44.29%**). The same fine-tuned model with hints made 110/375 edits (**29.33% WER**) and strictly handled 37/70 (**52.86%**). Hints improved net WER and handling here, although the no-hint run had more fully exact transcripts. The no-hint artifact is `artifacts/whisper_new_split/validation_no_hints.json` (SHA-256 `9b102bde7484005918276419b5906f8f23a26f4b4a89dd580d0c288b01f6017f`).

Under the same hinted CUDA settings, pretrained **large-v3-turbo** made 69/375 edits (**18.40% WER**), produced 39/70 exact transcripts, and strictly handled 41/70 turns (**58.57%**): one ready order and 40 specific questions. It reduced word errors on 30 clips relative to the fine-tuned base.en model, increased them on four, and left 36 unchanged. Turbo is the current validation choice for ASR. The artifact is `artifacts/whisper_new_split/validation_turbo.json` (SHA-256 `945d8b1cdcaabbb5a75e6ae9d13084a9045abaa68b2e5cacc235374b27de9053`).

Even when the CRF parser receives human transcripts, it strictly handles 48/70 turns (**68.57%**). This is evidence that parser, menu-choice, and dialogue handling issues remain alongside ASR errors. The 41/70 turbo score counts ready orders and targeted clarification questions, not verified carts. No final-order accuracy is available, and the reserved test remains unevaluated.

## Shared parser improvements and fresh BERT comparison

The shared menu parser now derives shortened names by dropping a terminal serving noun (for example, “Grilled Chicken Breast” → “grilled chicken”). Competing menu names remain ambiguous and dietary exclusions are preserved. “Cubano” is recognized as a Cuban sandwich alias. Hot/iced variants ask a temperature question and can be resolved by a session reply. Explicit trailing request context such as “is what I need” and “for my friends” is recorded in ignored spans; unrecognized food requests and allergy content still require review. These rules apply to both CRF and BERT without changing the evaluation definition or selecting a different cohort.

The existing CRF v4 checkpoint was replayed on the same frozen large-v3-turbo validation transcripts, using all 70 clips. Whisper was not rerun and neither text model was retrained for this result.

| Validation diagnostic | Before parser changes | After parser changes |
| --- | ---: | ---: |
| Strictly handled turns using Whisper text | 41/70 (58.57%) | 46/70 (65.71%) |
| Strictly handled turns using human reference text | 48/70 (68.57%) | 54/70 (77.14%) |
| Ready orders using Whisper text | 1/70 | 1/70 |
| WER (fixed transcripts) | 18.40% | 18.40% |

Five Whisper-text turns and six reference-text turns became handled; no previously handled turn became unhandled by this diagnostic. The 46 handled Whisper turns consist of one ready order and 45 specific clarification questions. This is parser development on validation, with no verified final-cart accuracy. The replay artifact is `artifacts/pipeline_validation/crf_improved.json` (SHA-256 `40df9895ba8376cb05c9b5c3e194b5d0b63b874ffb5284cb6fb09e48ff2b6fdd`). It uses validation manifest SHA-256 `789f48f02c72e6e0b5725b5f18ef26ee8ac5740458f43d52de3136f9a075d03d` and the unchanged Turbo transcript artifact identified above. The reserved test manifest still matches its frozen hash and was not evaluated.

The teammate's notebook recorded 97.65% exact BIO sequence accuracy and 99.56% entity F1 on the old 6,180-example shared text validation set. These are notebook-reported historical text results; the trained weights were absent locally and their pipeline results were on the retired audio cohort, so they are not a current paired pipeline comparison. The user chose to train a fresh BERT checkpoint with known provenance. `train-bert --augment` now applies the same training-only filler/style augmentation used by CRF and records original/augmented counts, fitted-row hash, and input manifest hashes. Both models use the existing shared text splits; audio validation and reserved test transcripts are excluded from model training. BERT training uses CUDA; the CRF implementation trains on CPU.

The README and notebook now use the current audio validation manifest and the same saved Whisper transcripts for both backends. Text and complete-order evaluation commands both accept CRF or BERT. Audio reports include model weight hashes and BERT source provenance. The obsolete unit test that automatically ran Whisper on the old raw cohort was removed; audio benchmarking uses the explicit validation commands. Demo files were left for later work. Fresh training will be run by the user in their terminal; no fresh CRF or full BERT training result is claimed here.

## Completed fresh CRF and BERT runs

Both runs used 27,350 original text training examples, 7,021 training-only augmented examples, and 6,180 shared text validation examples. CRF additionally oversampled rare-label examples; BERT trained for three epochs on CUDA with FP16.

| Validation measure | CRF next | Fresh BERT |
| --- | ---: | ---: |
| Exact BIO accuracy | 99.37% | 97.78% |
| Entity F1 | 99.90% | 99.59% |
| Handled turns, saved Whisper text | 46/70 (65.71%) | 46/70 (65.71%) |
| Handled turns, human reference text | 54/70 (77.14%) | 54/70 (77.14%) |

Both audio replays use the identical frozen Turbo transcript artifact (18.40% WER) and validation manifest. Each has one ready order and 45 specific clarification questions on Whisper text. These are development diagnostics, not verified cart accuracy. Neither run evaluates the reserved test.

Evidence hashes:

- `artifacts/crf_next/metrics.json`: `9e2e9be11a6e04481285434c19098a3a768d4870434da2e547207a08800a16d6`
- `artifacts/bert/metrics.json`: `7c327972fe40eb30d38450585e79c5bba87ec9fc7bff1ddf9c7870fd10f2ec0a`
- `artifacts/pipeline_validation/crf.json`: `c56ca502ea5442f849133b7c2109650e2d508a4bc07f2eef00072e00fb03da8e`
- `artifacts/pipeline_validation/bert.json`: `822a2e1782f60f9aea0e5d92d22d061be5a8eef6b76d3ec9c3d101c49e8b74e1`

## Next parser candidate — validation pending

This candidate adds common “avo toast” shorthand, removes isolated partial repetitions next to a full menu name (for example, “Chowder. Clam chowder bowl.”), and records removed fragments in `ignored_spans`. It preserves counts, negations, dietary qualifiers, other menu items, and listed options. Ambiguous shortened names such as “pulled pork” now ask a specific menu-item choice instead of returning an unresolved ambiguity; the session can apply the customer's answer. No candidate item is selected before that reply. Contracted request pronouns are treated as request filler.

These changes apply to both backends. The validation cohort, Whisper transcripts, and handled-turn definition are unchanged. This is a parser update; weights do not need retraining. The user will run paired validation replays to `artifacts/pipeline_validation/crf_parser_v2.json` and `artifacts/pipeline_validation/bert_parser_v2.json`. Performance is pending those runs; no improvement percentage is claimed yet. The reserved test is not used.

## Parser v2 validation results

Both user-run replays use the same 70 validation clips and frozen Turbo transcripts (18.40% WER).

| Diagnostic | Previous, both | CRF v2 | BERT v2 |
| --- | ---: | ---: | ---: |
| Handled turns, Whisper text | 46/70 (65.71%) | 49/70 (70.00%) | 49/70 (70.00%) |
| Handled turns, human text | 54/70 (77.14%) | 59/70 (84.29%) | 58/70 (82.86%) |
| Ready orders, Whisper text | 1/70 | 1/70 | 1/70 |

Each model has 48 specific clarification questions, one ready order, and one additional item-confirmation turn on Whisper text. Including that confirmation yields 50/70 (71.43%) actionable turns. This remains a structural diagnostic, with no verified cart accuracy.

- `artifacts/pipeline_validation/crf_parser_v2.json` SHA-256: `e81a0d495fff60b6824207546d504259089b73605e79d76436f306511e338aad`
- `artifacts/pipeline_validation/bert_parser_v2.json` SHA-256: `fab16e37569d2b005bf22ee9d164772858915238b7844ed5f50a97e552fc0ee1`

No previously handled turn regressed under this diagnostic. Since both runs improved, no additional parser change was made at this checkpoint. The reserved test was not evaluated.

## Whisper menu-prompt candidate — validation pending

An optional `--menu-prompt` decoding mode supplies a short restaurant-order context plus the existing bounded menu vocabulary as Whisper's initial prompt. The previous configuration supplied this vocabulary through hotwords only. The new mode uses the prompt instead of duplicating vocabulary in both channels, retains beam size 5, zero temperature, no previous-text conditioning, and the existing unprompted retry for repetitive output. Per-clip reports record whether the menu prompt remained active; replay reports preserve its configuration. No expected transcript or reference order is supplied to Whisper.

The purpose is to test whether decoder context reduces food-name substitutions on the same 70 validation recordings. Prompts can also increase menu-word insertions, so improvement is unmeasured until the paired run is reviewed against the current 18.40% WER and 49/70 handled-turn baseline. No recordings are removed and the test set is not evaluated. The user will run `crf_menu_prompt.json`, then replay its exact transcripts with BERT into `bert_menu_prompt.json`; no model training is required.

## Completed menu-prompt validation and next decoding candidate

Both menu-prompt pipelines strictly handled 52/70 turns (74.29%), compared with 49/70 (70.00%) under hotwords. WER fell from 69/375 edits (18.40%) to 60/375 (16.00%). Both produced one ready order and 51 specific clarification turns; one extra item confirmation brought actionable turns to 53/70 (75.71%). Reference-text handling remained 59/70 for CRF and 58/70 for BERT. These are validation diagnostics and not verified order accuracy.

- `artifacts/pipeline_validation/crf_menu_prompt.json` SHA-256: `0335e7bf51a67dab52aad908eb944c4600084d8dcfe921ed36448355d0238bcb`
- `artifacts/pipeline_validation/bert_menu_prompt.json` SHA-256: `3574ff3d8d3c0e01d389ce438fd39c2c08b6afc32c15475418ddc0f9dfdbb329`

The next candidate adds configurable Whisper beam width (`--beam-size`, default 5) to test width 10 with the same menu prompt. This explores more decoding candidates at increased runtime and memory cost; it has no measured improvement yet. Beam width is recorded in transcript and replay reports. The shared parser also recognizes acknowledgment sounds and explicit introductory phrases directly before a recognized item, preserving unknown food details and negations. Training weights, validation membership, and scoring definitions are unchanged. The user will run new audio inference and the paired BERT replay. The reserved test remains unused.

## Completed beam-10 validation and compact vocabulary candidate

Both pipelines strictly handled 54/70 validation turns (77.14%), compared with 52/70 previously. Each produced one ready order and 53 specific clarification turns; one additional item confirmation yielded 55/70 actionable turns (78.57%). WER stayed at 60/375 (16.00%). Reference-text handling stayed at 59/70 for CRF and 58/70 for BERT. Beam width and shared acknowledgment/introductory-phrase parsing both changed, so the handled-turn gain cannot be attributed to beam width alone. These scores do not measure verified final carts.

- `artifacts/pipeline_validation/crf_beam10.json` SHA-256: `efaefdc30c984166168b02496fb006597c3d46608cbbdb469826555735b363b5`
- `artifacts/pipeline_validation/bert_beam10.json` SHA-256: `49e8b2c4f5533d413f95983cefe62486da356b388fb13ba8de217d253d0e0891`

The next candidate adds opt-in `--compact-menu-hints`. Within the existing vocabulary budget, distinct dish names are prioritized before repeated size, spice, and temperature variants and aliases. Dietary qualifiers such as decaf and gluten free are preserved. The actual vocabulary is saved per clip for inspection. The previous behavior remains available for paired comparison. This tests menu coverage without adding reference transcripts, changing scoring, or removing difficult clips. Performance is pending user-run validation; the reserved test is not used.

## Compact vocabulary regression and confidence-retry candidate

Both compact-menu validation pipelines handled 51/70 turns (72.86%), down from the previous 54/70 (77.14%). WER increased from 60/375 (16.00%) to 73/375 (19.47%). The compact configuration is rejected as the current choice; subsequent experiments return to the original menu vocabulary, menu prompt, and beam width 10. No clips or difficult requests are removed.

- `artifacts/pipeline_validation/crf_compact.json` SHA-256: `ed155818611f1a7cf31882f37157c32472feeabc44ed4f2806e312401d1174da`
- `artifacts/pipeline_validation/bert_compact.json` SHA-256: `f365d2bcb38e9fb12731b6e91c1fa02f17dfa0f9fc5bb7e9123d96eb281eff92`

The next optional `--retry-low-confidence` candidate retries hinted decoding without menu context when the output is empty or its duration-weighted average segment log probability is below -0.8. It retains the alternative only when confidence improves and the alternative has no detected phrase repetition or high no-speech probability. Empty output requires an alternative score above -0.8. Existing repetition recovery remains available. Both candidate texts and confidence values are saved for inspection. Selection does not consult human references, parser success, or expected carts. Decoder confidence is not calibrated correctness, so performance may regress and must be measured on validation. Candidate results are pending the user's GPU run and paired BERT replay. The reserved test remains unused.

## Confidence retry results and full Whisper candidate

Both confidence-retry pipelines handled 52/70 turns (74.29%), below the best beam-10 run's 54/70 (77.14%). WER remained 60/375 (16.00%). Each run produced one ready order and 51 specific clarification turns. The retry rule is not selected: higher model confidence sometimes preferred a worse transcript, including an Al Pastor Taco introduction and the chai/ mango-lassi clip. Confidence is not a reliable correctness measure on this validation cohort.

- `artifacts/pipeline_validation/crf_confidence.json` SHA-256: `2cc6ff420290135c00d9b32bfefad83c5828dda385d257eadd33d3366b459017`
- `artifacts/pipeline_validation/bert_confidence.json` SHA-256: `ebea31d827dc6e8aa442a7a27ae2a5593598d50c88f84a1c4616d6d91e8e6536`

The next configuration changes ASR to pretrained `large-v3`, retaining the original menu vocabulary and menu prompt, with no confidence retry and no compact vocabulary. Beam width is 5 to limit the larger decoder's memory cost. The installed faster-whisper runtime already supports this model; this is a configuration change, not a parser or scoring change. Full large-v3 has 32 decoder layers, versus four in turbo, according to https://huggingface.co/openai/whisper-large-v3-turbo. This is a candidate for better transcription, not an assurance of 80% handling. It requires a new model download, more GPU memory, and more inference time. The user's 4 GB GPU may not fit it; no CPU fallback is silently enabled. If it does not fit, a larger GPU is needed for this comparison.

The user will save the fresh full-model audio run to `artifacts/pipeline_validation/crf_large_v3.json`, then reuse those exact transcripts with BERT in `bert_large_v3.json`. No training or final-test evaluation is requested. Expected carts, reference transcripts, and parser success do not guide Whisper decoding. Model and beam width both differ from the best Turbo run; results should be described as a configuration comparison. Pipeline scoring remains a handled-turn diagnostic including targeted clarifications, not verified final-order accuracy.

## Full large-v3 reaches 80% validation handling

Both user-run pipelines strictly handled 56/70 validation turns (80.00%) with full pretrained Whisper large-v3. Each produced one ready order and 55 specific clarification turns. This meets the current 80% validation handled-turn threshold, not an 80% verified final-cart accuracy claim. Human-reference-text handling remains 59/70 (84.29%) for CRF and 58/70 (82.86%) for BERT. Whisper made 59/375 edits (15.73% WER), compared with 60/375 (16.00%) and 54/70 handled turns in the best prior Turbo configuration.

Both backends used identical full-model transcripts and the same frozen 70-clip validation manifest. The configuration is large-v3, CUDA int8_float16, beam width 5, original menu prompt, no VAD, no compact vocabulary, and no confidence retry. BERT reused the CRF run's saved transcripts. It provides the same aggregate handled-turn score as CRF. Remaining failures include wrong food names, unsupported/ambiguous requests, uncertainty, and option binding. A 70-clip repeatedly tuned validation cohort is not independent evidence of deployment performance.

- `artifacts/pipeline_validation/crf_large_v3.json` SHA-256: `fff813e3b8ce3b60344a24b8b20c55831219aae2dfd6b81a339182c6121a279c`
- `artifacts/pipeline_validation/bert_large_v3.json` SHA-256: `41fd36fc010d5decb08d6e6149fdcd086ce12209417f1d5fa156b06728314419`

Because the requested validation threshold is met, no further code or configuration change was made in this check. The frozen test was not evaluated. Final evaluation should use a fixed configuration and report that targeted clarifications count as handled; complete-order accuracy still needs verified final carts.

## Unknown-request clarification candidate — validation pending

The shared parser now asks a specific question about unrecognized text, unsupported customizations, and unfinished add/remove requests, including when required-field questions already exist. It quotes the unresolved text and identifies the affected menu item, preserves the recognized order and existing issues, and never assigns an unsupported request to a menu option automatically. For wholly unmatched requests without suggestions, the repeat question now includes what was heard. These questions remain unresolved under the existing diagnostic: they are not relabeled as missing fields to increase handling scores.

A narrow request-prefix rule recognizes “I'm going to need” and equivalent explicit order lead-ins without suppressing food names or negations. Model weights and Whisper settings are unchanged. The user will replay the saved full large-v3 validation transcripts through both updated parsers and save `crf_validation_final.json` and `bert_validation_final.json`. Results are pending those runs. No test command is supplied and no reserved-test inference is performed; the user will request that step after reviewing validation.

## Final validation accepted; reserved test configuration fixed

Both updated pipelines handle 57/70 Whisper validation turns (81.43%), up from 56/70 (80.00%). Each produces two ready orders and 55 targeted clarification turns. The explicit future-request lead-in resolves the additional fruit-cup turn. No previously handled Whisper or reference-text turn regressed in the paired comparison. WER remains 59/375 (15.73%). Human-reference handling remains 59/70 for CRF and 58/70 for BERT. The audio manifest and saved transcripts are identical across the comparison, and evaluated source hashes match the current code.

- `artifacts/pipeline_validation/crf_validation_final.json` SHA-256: `c293407094edebed6c02074985cb553bb73ce8e738d2d248123563301a0057b8`
- `artifacts/pipeline_validation/bert_validation_final.json` SHA-256: `962dabd060f0c5b2b4cd97737329699d801fb04ce6f6439d490bd05fa4f5818b`

The configuration, model fingerprints, code hashes, manifest hashes, and validation evidence are recorded in `reports/final_evaluation_config.json` before test inference. The reserved test manifest still matches its frozen hash. The user is now supplied commands to run full large-v3 + CRF on reserved test once and replay those same transcripts with BERT. No reserved-test inference was run during this check. Results from that evaluation must be reported for this fixed configuration rather than used to tune it further. Handling includes clarification questions; it does not measure verified final carts.

## Reserved-test results under the fixed configuration

The user completed the reserved test after configuration selection. Both reports match the frozen 69-clip manifest and the pre-test model and source fingerprints in `final_evaluation_config.json`. CRF ran full large-v3 inference; BERT replayed the identical transcripts. Both pipelines handle 43/69 turns (62.32%): one ready order and 42 specific clarification turns. This falls 19.11 percentage points below their 57/70 (81.43%) validation handling and does not meet the exploratory 80% pipeline handling threshold on reserved test.

Whisper makes 54/381 edits (14.17% WER) and exactly transcribes 40/69 clips (57.97%). Its WER is lower than validation's 15.73%, so aggregate transcription errors alone do not explain the pipeline drop. With human transcripts, CRF handles 47/69 (68.12%) and BERT 46/69 (66.67%), versus 84.29% and 82.86% on validation. Shared menu/dialogue parsing therefore also fails to generalize. Repeated validation tuning and differences in held-out task content are plausible contributors; these aggregates do not establish causation. There are no human-verified final carts, and clarification handling is not order correctness.

- `artifacts/final_test/crf.json` SHA-256: `b6c3f171bd13d1d4b4b7ccd1d945b1eebb56b5219085ba6373cb59755c10dce1`
- `artifacts/final_test/bert.json` SHA-256: `05f849ae76db137d6302dfe1bea153aaf9f67dd3f3e0c41d9430293a29e28962`

A small reproducible summary is tracked in `reports/final_test_summary.json`. Report and presentation drafts now distinguish text validation, audio validation, and reserved-test results. No pipeline code, model weights, menu definitions, or cohort selection was changed after inspecting test results. Future development must not use this consumed test as an untouched evaluation cohort. Speaker independence is unknown; a separate team-recorded, verified-cart evaluation is still needed for the proposal and course rubric.
