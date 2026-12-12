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
