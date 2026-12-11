# Model and pipeline progress

Updated: 2026-12-11. This report records locally saved evaluations and the BERT notebook output. Compact metric snapshots and source-file hashes are in [evaluation_history.json](evaluation_history.json). Historical artifacts do not consistently record timestamps; their order below follows the implementation stages, rather than inferred file dates.

## Data and metric definitions

- CRF training: 27,350 distinct examples. The selected CRF repeats rare-label sequences during fitting, giving 30,152 fitting entries.
- Current text validation: 6,180 examples, combining 5,832 held-out synthetic examples and 348 human PIZZA development examples. Earlier measurements on those components are retained below for historical comparison; they use different cohorts from the combined result.
- Entity F1 requires the field and both entity boundaries to match. Exact label-sequence accuracy requires every BIO token label in an example to match.
- Audio word error rate (WER) counts substitutions, insertions and deletions divided by reference words; lower is better. Case and punctuation are ignored, while number spellings are retained. Exact transcript accuracy uses the same normalization.
- Clarification rate measures how often the parser asks for clarification. A lower value does not establish correct-order accuracy. The parser output on a reference transcript is also not a human-verified order.

## CRF development history

Feature v3 adds training-derived phrase priors, longest-phrase position features, item-head context and negation interactions. The balanced model additionally weights STYLE and NOT_MODIFIER examples 4x. The saved candidate artifacts show the following results:

| Run                                           | Evaluation cohort                  | Examples | Entity F1 | Exact labels |
| --------------------------------------------- | ---------------------------------- | -------- | --------- | ------------ |
| CRF feature v2                                | Historical synthetic validation    | 5832     | 98.06%    | 90.71%       |
| CRF feature v2                                | Historical human PIZZA development | 348      | 95.90%    | 73.85%       |
| CRF feature v3                                | Historical synthetic validation    | 5832     | 99.25%    | 91.39%       |
| CRF feature v3                                | Historical human PIZZA development | 348      | 96.85%    | 78.74%       |
| CRF v3, stronger L1                           | Historical synthetic validation    | 5832     | 99.19%    | 90.67%       |
| CRF v3, stronger L1                           | Historical human PIZZA development | 348      | 97.12%    | 79.89%       |
| CRF v3, rare labels weighted 4x               | Historical synthetic validation    | 5832     | 99.25%    | 91.41%       |
| CRF v3, rare labels weighted 4x               | Historical human PIZZA development | 348      | 97.03%    | 80.46%       |
| Current CRF                                   | Combined validation                | 6180     | 99.12%    | 90.79%       |
| CRF tuning candidate, c2=0.05, 200 iterations | Combined validation                | 6180     | 99.06%    | 90.10%       |
| CRF feature v4, style contrasts and fillers    | Combined validation                | 6180     | 99.90%    | 99.37%       |

The selected CRF improved human PIZZA development exact labels from 73.85% to 80.46%, and entity F1 from 95.90% to 97.03%. That development set informed selection, so these are model-selection results. On the current combined validation dataset, the selected CRF records 90.79% exact labels and 99.12% entity F1.

The terminal-run tuning candidate used the same training and validation hashes, c1=0.1, c2=0.05, rare-label weight 4 and 200 maximum iterations. It took 208.74 seconds including evaluation. Exact matches fell from 5,611/6,180 to 5,568/6,180 (43 fewer). NOT_STYLE recall fell from 17.63% to 2.16%; STYLE recall remained low at 32.65%. This candidate is not an improvement and has not replaced the selected CRF.

The completed CRF v4 experiment addresses a training-distribution gap: all 232 NOT_STYLE training spans are "thin crust", but only five positive STYLE training spans use that phrase. Training-only augmentation adds positive/negative style counterparts and fillers, producing 7,021 additional examples (34,371 distinct fitting sequences and 43,314 entries after weighting). Augmented sentences matching validation transcripts are excluded. Feature v4 combines phrase boundaries with negation polarity and supplies context that skips fillers; NOT_STYLE joins the rare fields weighted during fitting. The frozen source splits remain unchanged.

CRF v4 completed training and evaluation on CPU in 230.34 seconds, using c1=c2=0.1 and 150 maximum iterations. Exact labels improved from 90.79% to 99.37% (5,611 to 6,141 correct out of 6,180; 39 errors remain), a gain of 8.58 percentage points. Paired predictions show 531 previously wrong examples corrected and one previously correct example regressed. Entity F1 improved from 99.12% to 99.90%; STYLE F1 rose from 49.32% to 99.77%, and NOT_STYLE F1 from 29.70% to 99.82%. Recomputing scores from saved predictions reproduced the metrics exactly; source hashes and the augmented fitting-data hash match, and no added training transcript equals a validation transcript. These are development results on the combined, predominantly synthetic validation set, not independent real-world order accuracy. CRF v4 uses extra augmented training data, so its comparison with the notebook BERT run is not a controlled comparison of algorithms alone. Candidate artifacts remain separate from the default CRF.

## BERT evidence

The saved Colab notebook reports 6,180 validation examples, 88.64% exact BIO sequences and 97.82% entity F1. These are notebook-reported results. The trained checkpoint, predictions and run metadata are not present locally, so the BERT score and exact dataset identity have not been independently reproduced here.

## Audio data and run history

Source: [DoorDash-Audio-Benchmarks](https://huggingface.co/datasets/doordash/doordash-audio-benchmarks), pinned revision `390df8065efcb2ab74d798d235cf5c42a5ad08b3`. We extract original human `main` / `manifest` clips, excluding synthesized confirmations and duplicate sidecar/sub-clips. Audio and reference transcripts are preserved. Menus are projected into the project schema; dialogue rules, required option groups and implicit defaults are not fully represented.

| Sample  | Human clips | Tasks | Restaurants |
| ------- | ----------- | ----- | ----------- |
| Shard 0 | 69          | 42    | 15          |
| Shard 1 | 79          | 42    | 13          |
| Shard 5, new pipeline check | 77 | 41 | 13 |

The samples have no overlapping clip IDs or identical audio-file hashes. Independence by speaker or session has not been established. The full source benchmark is conversational; these checks evaluate individual recorded turns and do not reproduce its complete conversation benchmark.

| Run                                      | Sample                        | Clips | Word errors / ref words | WER    | Exact transcripts | Clarifications | Mean seconds/clip |
| ---------------------------------------- | ----------------------------- | ----- | ----------------------- | ------ | ----------------- | -------------- | ----------------- |
| A0: base.en without menu context         | Development shard 0           | 69    | 149 / 409               | 36.43% | 17/69             | 60/69          | 0.478             |
| A1: base.en with menu hints              | Development shard 0           | 69    | 108 / 409               | 26.41% | 26/69             | 43/69          | 0.546             |
| A2: menu matching and parser safeguards  | Development shard 0           | 69    | 108 / 409               | 26.41% | 26/69             | 40/69          | 0.585             |
| A3: small.en with menu hints             | Development shard 0           | 69    | 84 / 409                | 20.54% | 30/69             | 37/69          | 1.667             |
| B0: base.en baseline on additional audio | Additional evaluation shard 1 | 79    | 118 / 425               | 27.76% | 29/79             | 51/79          | 0.555             |
| B1: small.en candidate regression        | Additional evaluation shard 1 | 79    | 163 / 425               | 38.35% | 31/79             | 45/79          | 1.622             |

A0 → A1 uses the same Whisper base.en weights and the same 69 clips. Menu names and aliases are supplied as bounded recognition hints; reference transcripts and expected carts are never supplied to Whisper. Word errors fell from 149 to 108, a 27.52% relative reduction. Exact transcripts increased from 17 to 26.

A1 → A2 adds punctuation/accent handling, full-name preference over shortened aliases, ambiguity handling for variants, polite request phrases, negated-item checks and guards against accidental duplicate orders. Clarifications fell from 43 to 40 while retaining safety checks. This change does not change the measured WER.

The small.en candidate improved shard 0, but regressed on shard 1: WER rose from 27.76% (118/425 word errors) to 38.35% (163/425). Two clips produced long repeated phrases. More exact transcripts and fewer clarifications did not imply lower corpus WER. The default has therefore been restored to base.en. Both samples are now development evidence, rather than untouched final tests. Reference transcripts and carts were never used as recognition hints.

Inference now retries once without menu hints when an output contains four or more consecutive repetitions of a multiword phrase. It accepts a nonempty alternative only when its repetition score is lower, without deleting recognized words. This recovery path is covered by a regression check; its WER effect has not yet been evaluated on recordings.

Timing is measured on the local CPU. Whisper uses int8, English transcription, beam size 5, temperature 0, VAD and independent per-clip context. Per-clip pipeline timing includes transcription and parsing and includes Whisper loading on the first clip; the tagger is loaded before timing. Downloads are completed before these evaluations. Caches and hardware load make these timings approximate, not controlled speed benchmarks.

The full implemented pipeline was then checked on 77 human main-order recordings from the previously unused sixth shard: 41 tasks, 13 restaurants, 233.08 seconds of audio and 437 reference words. The pinned shard checksum matched. No task IDs or audio hashes overlapped the 666 training clips or 46 development clips; no recordings were excluded. Speaker/session independence is not established, and restaurants come from the same source domain. This sample had not informed training or checkpoint selection before the comparison; its results are now available to development.

Both comparisons used CRF v4, the same projected menus, menu hotwords, English transcription, beam size 5, VAD and the current repetition safeguard. Exported Whisper checkpoints ran on the RTX 3050 Ti in float16, with CRF on CPU. All implemented stages ran: recording decode, Whisper transcription, CRF tagging, correction handling, menu resolution and structured-order validation.

| Full pipeline on shard 5 | Word errors / words | WER | Exact transcripts | Without clarification | Clarifications | Mean seconds/clip |
| --- | --- | --- | --- | --- | --- | --- |
| Whisper v2 + CRF v4 | 144 / 437 | 32.95% | 20/77 | 30/77 | 47/77 | 0.132 |
| Whisper v4 + CRF v4 | 142 / 437 | 32.49% | 22/77 | 27/77 | 50/77 | 0.128 |

V4 reduced word errors by two on these new recordings, but three additional recordings required clarification. It did not improve the number of orders parsed without questions. Its median processing time was 0.120 seconds and p95 was 0.156 seconds. These timings measure processing after a recording is available, include model loading on the first clip, and exclude recording time and tagger loading; they are approximate local measurements, not a controlled speed comparison. The earlier 23.28% result uses a different cohort and Transformers generation without menu hints, so it is not directly comparable with this exported-pipeline WER.

Parsing the reference transcripts also required clarification on 42/77 recordings. Reference-text issue counts include ambiguous menu variants on 12 clips, unrecognized text on 18, no recognized items on 10 and unknown items on eight; one clip may have multiple issue types. Some questions are appropriate for missing size or spice selections. Other limitations include polite wording such as "Let me get a Caprese salad", shortened names and corrections the current parser cannot resolve. V4 introduced clarification on 12 of the 35 reference transcripts parsed without questions, versus ten for V2. On those 35 clear reference parses, pipeline output agreed with the parser's reference-text order on 23 clips for V4 and 25 for V2. This is diagnostic parser agreement, not independently labeled cart accuracy.

Examples of V4 speech regressions include "Greek salad" becoming "Greek Saloon" and "carnitas tacos" becoming "Carmita Staco". One recording of "Big beef taco" produced unrelated repeated biryani names; the current repetition safeguard did not trigger because it excludes single-word repeats and requires four identical consecutive multiword phrases. No reference transcript or expected cart was supplied to Whisper. Complete-order accuracy remains null because source carts describe full multi-turn conversations rather than gold single-turn orders. The original 80% complete-recorded-order goal is therefore unverified. The benchmark exposes food-name recognition, menu variants and parser coverage as remaining work; a lower WER alone did not establish a better complete pipeline.

Raw per-recording results and the expanded diagnostic summary are stored under ignored artifacts/audio/. Compact aggregate snapshots, model-file hashes, dataset identity and source fingerprints are retained in evaluation_history.json. Both WER totals were recomputed from saved predictions, and both runs used identical source code and the same cohort. No training or active-model replacement was performed during this check.

## Devices and completed fine-tuning

The historical audio runs above used CPU int8. The local NVIDIA RTX 3050 Ti has 4 GB VRAM and is accessible from the terminal; --device cuda requires GPU and fails if unavailable. The current CRFsuite implementation remains CPU-only.

A terminal run completed decoder LoRA fine-tuning on openai/whisper-base.en using the NVIDIA GeForce RTX 3050 Ti Laptop GPU, FP16, rank 8, batch size 1, accumulation 8, learning rate 0.0001 and seed 42. Training used 177 recordings with 46 development-validation recordings from the first three shards (223 clips total). Three epochs completed with 69 optimizer steps; the retained best checkpoint is checkpoint-46 at epoch 2. The run's saved evaluation timestamp is 2026-12-11T06:38:52Z.

| Whisper comparison         | Validation clips | Reference words | Word errors | WER    |
| -------------------------- | ---------------- | --------------- | ----------- | ------ |
| Pretrained base.en         | 46               | 232             | 69          | 29.74% |
| Best fine-tuned checkpoint | 46               | 232             | 61          | 26.29% |
| Continued training v2      | 46               | 232             | 56          | 24.14% |
| V3 trained candidate (tie) | 46               | 232             | 56          | 24.14% |
| V4 menu-word-weighted training | 46           | 232             | 54          | 23.28% |

This is a 3.45 percentage-point WER improvement and an 11.59% relative error reduction (eight fewer word edits). Loss decreased from 1.8991 to 1.7708. Both scores use the same development recordings and Transformers generation without menu hints; they are not directly comparable with the earlier faster-whisper menu-hinted pipeline cohorts. These 46 clips informed checkpoint selection and are not an untouched final test. WER is not complete-order accuracy.

Saved metrics and the current audio split hashes match. Adapter weights, merged Transformers weights and the faster-whisper export files are present under artifacts/whisper_finetuned/. Exported-model inference and complete pipeline performance have not yet been checked for this fine-tuned checkpoint. No active model was replaced, and no new training or inference run was started during this results review.

prepare-audio makes an 80/20 development split by task group, joins tasks connected by identical audio hashes and deduplicates those recordings. Speaker/session independence is not established. This changes neither the frozen CRF/BERT text split nor their label schema. New model candidates have separate output directories and do not replace the selected CRF or default Whisper automatically.

Whisper v2 continued from the saved adapter on the RTX 3050 Ti at learning rate 0.00005, adding shards 3 and 4 to increase training from 177 to 321 recordings. The same 46 validation clips are preserved byte-for-byte. No training/validation clip ID, task ID, group ID or audio hash overlaps. Training-only augmentation applies gain 0.8–1.2 and noise at 20–30 dB SNR with probability 0.5; validation audio stays unchanged. Early stopping ended training after four epochs and 164 optimizer steps, retaining checkpoint-82 from epoch 2. The saved evaluation timestamp is 2026-12-11T07:08:26Z.

Whisper validation WER fell from 26.29% to 24.14% (61 to 56 word edits over 232 reference words), a 2.16 percentage-point gain and 8.20% relative error reduction. Compared with the original pretrained model on this same cohort, word errors fell from 69 to 56 (18.84% relative reduction). Validation loss fell from 1.7708 to 1.5634. Metrics identify the improved trained adapter as the exported selection, and adapter, merged model and faster-whisper export files are present under artifacts/whisper_v2/. Split hashes match the run metadata. Full exported-pipeline performance and independent final-test accuracy remain unverified; the validation cohort has informed checkpoint selection repeatedly. No training, inference or default-model replacement was performed during this results review. Dataset and testing commands are in README.md. Dataset attribution and terms remain in doordash_dataset_LICENSE.txt.

Whisper v3 completed on the RTX 3050 Ti with 345 additional human turns, including corrections, options and restatements. Training increased from 321 to 666 clips, excluding synthesized speech, post-revision duplicates, unreliable timing, validation tasks and matching audio hashes. The same 46 validation clips remain unchanged, and shard 5 was not used. Source-manifest hashes and split-overlap checks passed; the longest added/retained transcript fits within 39 tokens.

V3 continued from the v2 adapter at learning rate 0.00003 and added LoRA adapters to the last two encoder layers: 32,768 trainable encoder parameters and 196,608 trainable decoder parameters. The run ended after 252 optimizer steps; its best trained checkpoint was checkpoint-84 at epoch 1. The saved evaluation timestamp is 2026-12-11T07:27:10Z. Gain/noise augmentation, early stopping and the prior batch configuration were retained.

V3 did not improve validation WER: both the starting adapter and best trained candidate made 56 word edits over 232 reference words (24.14%), and both produced 21/46 exact transcripts. Three clips had fewer edits and two had more; their word-error changes canceled out. Validation loss fell from 1.5634 to 1.4102, which did not translate into improved transcript accuracy. Recomputing edits from baseline_predictions.jsonl and tuned_predictions.jsonl reproduced the saved WER. Remaining errors include food names such as "tuna sashimi" transcribed as "tuna sesame", and short request phrases.

The V3 export selected initial_adapter because a trained candidate must strictly lower WER to replace it. Tensor comparisons verified that exported adapter weights exactly equal the saved starting adapter, with v2 decoder weights preserved and the newly added encoder branches contributing zero output. Adapter, merged model and faster-whisper export files are present, but exported inference was not evaluated in that review. V2 remained the best measured Whisper model at this stage; the v3 run is recorded as a tie rather than an improvement. No new training or default-model replacement was performed during that results check.

V4 completed from the v2 adapter using the same 666 training clips and 46 validation clips. It applies a weight of 2 to decoder target tokens that overlap words in each training recording's restaurant menu, including sizes and customizations. Generic connecting words are excluded. An audit identified 2,125 such target tokens across 631 training clips (6,959 total tokens including special tokens). Menu membership is derived from training transcripts and supplied menus; validation references do not define the weights. Padded labels remain masked, and validation loss and WER remain unweighted. The learning rate was 0.00001, retaining two encoder adapter layers and mild gain/noise augmentation.

The Whisper training warnings were addressed at their sources. Batched tokenizer calls and direct tensor padding replace the tokenizer encode/pad combination, preserving actual EOS targets while masking only padding. Legacy forced_decoder_ids are cleared from both model and generation configurations, including export and fallback models. English-only base.en does not receive unsupported task/language arguments; multilingual configurations use en/transcribe. All 20 tests passed, including variable-length target masking, weighted-loss gradients and tiny English-only generation.

V4 completed six epochs and 504 optimizer steps on the RTX 3050 Ti, retaining checkpoint-336 from epoch 4. The saved evaluation timestamp is 2026-12-11T07:54:40Z. Validation WER decreased from 24.14% to 23.28% (56 to 54 edits over 232 reference words): a 0.86 percentage-point gain and 3.57% relative error reduction. Four clips had fewer errors and one had more. Both checkpoints produced 21/46 fully correct transcripts, so complete-transcript accuracy did not improve. An example correction was "Bagel with locks" to "Bagel with lox"; a regression added "Some more" before a correctly recognized cheeseburger request. Unweighted validation loss decreased from 1.5634 to 1.3627.

Prediction-level recomputation reproduced both WER scores. Training/validation manifest hashes match, the validation file is unchanged, and split checks found no overlapping clip IDs, task IDs, group IDs or audio hashes. Tensor comparisons verified that the exported adapter exactly matches checkpoint-336 and differs from the starting adapter. Adapter, merged model and faster-whisper export files are present under artifacts/whisper_v4/; legacy forced decoder IDs are absent in both exported model and generation configurations. V4 is the best measured development-WER checkpoint so far, with a small gain on this repeatedly used 46-clip cohort. Exported-model inference, independent final-test results and complete-order accuracy remain unverified. No new training or active-model replacement was performed during this results review.
