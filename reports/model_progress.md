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

CRF v4 completed training and evaluation on CPU in 230.34 seconds, using c1=c2=0.1 and 150 maximum iterations. Exact labels improved from 90.79% to 99.37% (5,611 to 6,141 correct out of 6,180; 39 errors remain), a gain of 8.58 percentage points. Paired predictions show 531 previously wrong examples corrected and one previously correct example regressed. Entity F1 improved from 99.12% to 99.90%; STYLE F1 rose from 49.32% to 99.77%, and NOT_STYLE F1 from 29.70% to 99.82%. Recomputing scores from saved predictions reproduced the metrics exactly; source hashes and the augmented fitting-data hash match, and no added training transcript equals a validation transcript. These are development results on the combined, predominantly synthetic validation set, not independent real-world order accuracy. The original BERT run used the unaugmented training split described below. Candidate artifacts remain separate from the default CRF.

## BERT evidence

The shared training split combines Amazon Science's FoodOrdering and PIZZA datasets with project-generated examples. The [Colab notebook](../notebooks/train_bert.ipynb) fine-tunes `google-bert/bert-base-uncased` for three epochs with batch size 16, learning rate `2e-5` and seed 42. BERT Aug adds 7,021 training examples using the existing style and filler augmentation and evaluates on the same 6,180-example validation split.

| Run | Training examples | Validation examples | Entity F1 | Exact BIO sequence accuracy |
| --- | ---: | ---: | ---: | ---: |
| Original BERT | 27,350 | 6,180 | 97.82% | 88.64% |
| BERT Aug | 34,371 | 6,180 | 99.56% | 97.65% |

Exact BIO sequence accuracy increased by **9.01 percentage points**. STYLE entity F1 rose from 43.45% to 96.89%, and NOT_STYLE entity F1 rose from 1.31% to 99.64%. The BERT Aug checkpoint is available locally under `artifacts/bert-aug/model`.

On the 51 hand-authored text development examples, BERT Aug matched all expected parses and clarification decisions (**51/51**). The set contains 34 complete orders and 17 expected clarification cases. The exact-order rate across all 51 examples was **34/51 (66.67%)**.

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

**Why we changed Whisper after the earlier approximately 21% result.** The closest recorded result to 21% WER is the earlier small.en run: 20.54% on 69 shard-0 recordings. It later regressed to 38.35% on another 79 recordings, including repeated-word failures, so that first result did not establish consistent performance. The later fine-tuned base.en v4 achieved 23.28% WER on 46 validation clips and 21/46 exact transcripts; here, 21 is a count of correct transcripts, not a 21% error rate. These historical measurements use different recordings and decoding settings from the current benchmark, so a direct “21% to 17.54%” improvement would be misleading.

The immediate predecessor in the current comparison is fine-tuned base.en v4. We replaced its inference weights with pretrained large-v3-turbo after comparing candidates on the same 111 recordings. We disabled voice activity detection (VAD) because it omitted quiet speech in noisy intercom recordings, enabled GPU `int8_float16` inference so turbo could run on the 4 GB GPU, and extended repetition recovery to sustained single-word loops. The controlled comparisons below show the contributions: base v4 with VAD gives 46.86% WER, base v4 without VAD gives 35.83%, and turbo without VAD gives 17.54%. This measures a change of model and inference configuration; the base.en adapter was not transferred to turbo, and turbo was not newly fine-tuned. CRF weights and the shared BIO training/validation split were unchanged in this stage.

Food-domain benchmark and missing-field update (2026-12-11): the project now has basic pizza, burger, taco, sandwich, breakfast, coffee, drinks, salad, Indian, Italian, Asian, grill, side and dessert menus. McDonald's, Burger King, Domino's and Taco Bell files are limited project samples, not verified local catalogs. The generic demo has 209 foods. Required size/quantity/style/container/volume fields and required choice groups can be declared in a menu. An absent size is returned as `"not mentioned"`; it is not silently filled from `default_size`. Required omissions produce structured questions, while an optional/non-configurable absent size does not block ordering. Required bread, for example, produces “Which bread would you like?” That initial update covers revisions and negated choices within a single utterance; persistent clarification state is introduced in the subsequent parsing update below.

**Why we added specific menus and restaurants.** A restaurant menu defines the items, sizes and choices an order can contain. Explicit food-category and sample restaurant menus make those constraints available to recognition hints, item matching and missing-field questions. For example, “one pizza” can identify the food while still requiring a size question. Separate menus also prevent the generic 209-food catalog from implying that every restaurant sells every dish. The relevant restaurant menu must be known independently of the model's prediction; when the recording source identifies only a food category, we use that category and make no claim about its actual restaurant brand.

**Why recordings must match the evaluation scope.** The intended pipeline processes orders for the restaurant/menu being used. Assigning a Domino's pizza recording to a Burger King menu could produce an unsupported-item result even with a perfect transcript. Counting that artificial mismatch as an order-extraction failure would mix menu coverage with recognition/parsing errors and would not represent supported-menu ordering performance. We therefore pair recordings with their supplied restaurant menus or supported food categories before comparing models. Out-of-domain recordings can still reveal transcription and unsupported-request handling problems; a supported-menu result describes performance within its declared scope.

This scope rule does not permit removing difficult examples or genuine unsupported requests made at an otherwise supported restaurant. A real Burger King customer asking for an unavailable pizza is a useful clarification/rejection case and should remain in that restaurant's evaluation. Fillers, broken sentences, corrections, unfamiliar item names and recognition/parsing failures remain included. Selection must be independent of model success, and every compared model receives the same recordings and menu assignments. In the current expanded scope, all 111 available recordings qualify, so the improvement below did not come from discarding poorly performing recordings.

The new single benchmark has 111 recordings: all 77 original DoorDash shard-5 main clips plus all 34 [ai-coustics drive-through recordings](https://huggingface.co/datasets/ai-coustics/aic_drive_thru_intercom_en). It contains 1,722 reference words and 1,105.24 seconds of original audio. Ai-coustics is pinned at `c6e3b495c0a0394fdd715ea2f444622dac6bc319`, with Parquet SHA-256 `9c03ef17b438ae38653578fda6585b4e1e6f7df32f70860d3882566a61ae7cab` and [CC-BY-NC-4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/); attribution: ai-coustics, aic_drive_thru_intercom_en. Its original mixed intercom audio and transcripts are unchanged, and it has not been added to training.

Selection is based on supplied restaurant menus/food-category metadata and food-domain cues, never on ASR quality, successful parsing or exact menu-vocabulary coverage. Every source row is audited. All 111 currently fall within the expanded supported domain; none were dropped, including unfamiliar dishes, fillers, corrections, chit-chat and payment/context turns. Unsupported-domain or uncertain future inputs go to a review manifest rather than being deleted. Task IDs and actual audio hashes were checked against the 666 training and 46 validation recordings; no overlap or duplicates were found. Speaker/session independence remains unknown. After these comparisons this is a development benchmark, not an untouched final test.

DoorDash uses each recording's original restaurant menu, now projected into a separate evaluation copy that retains required option groups and no-choice options. Training menus and the frozen BIO splits are unchanged. Ai-coustics supplies only food-category metadata, so its clips use generic burger, taco, sandwich or coffee profiles; their actual brands are unverified. Brand names found in reference transcripts are retained only as audit cues and do not choose recognition hints. A future reference-inferred fallback menu has hints disabled. Initial experiments that inferred branded hint menus from references were superseded before the final comparison below; their local diagnostics are not the final benchmark scores.

| Same 111-recording benchmark | CUDA precision | Word edits/words | WER | Exact transcripts | Mean seconds/clip |
| --- | --- | --- | --- | --- | --- |
| Fine-tuned base v4, VAD enabled | float16 | 807/1722 | 46.86% | 22/111 | 0.178 |
| Fine-tuned base v4, VAD disabled | float16 | 617/1722 | 35.83% | 23/111 | 0.191 |
| Pretrained small.en, VAD disabled | float16 | 485/1722 | 28.16% | 27/111 | 0.404 |
| Pretrained large-v3-turbo, VAD disabled | int8_float16 | 302/1722 | 17.54% | 38/111 | 0.675 |

Disabling VAD recovered quiet intercom speech that the previous configuration omitted: base-v4 edits fell from 807 to 617. Switching from that configuration to quantized turbo reduced edits further to 302. Together these changes reduce word edits by 62.58% relative to the previous base-v4/VAD configuration on the same cohort. [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) is now the inference default, with CUDA `int8_float16` (CPU `int8`) and VAD disabled; `--vad-filter` remains available. It ran successfully on the local 4 GB RTX 3050 Ti. The single-word repetition safeguard now catches sustained content-word loops while preserving hesitation words. Timing is approximate processing time after a recording is available, includes model loading on the first clip and excludes recording, download and tagger-loading time. This stage changed the pretrained inference model and decoding; it did not fine-tune turbo.

The existing 46-clip validation cohort was also checked with matching faster-whisper, menu-hinted, VAD-disabled settings: base v4 made 65/232 edits (28.02%, 19/46 exact transcripts), while turbo made 41/232 (17.67%, 25/46 exact). Historical v4 training WER of 23.28% used Transformers decoding without menu hints and is not the same measurement. These checks do not establish that turbo can be trained on 4 GB: quantized inference and adapter training have different memory requirements. Small.en remains a smaller future fine-tuning candidate; a base.en adapter cannot initialize another Whisper architecture. Keep the 111 evaluation clips out of any future fine-tuning data.

The ASR improvement does not establish complete-order accuracy. With required choices preserved and context turns retained, turbo still requests clarification on 109/111 recordings; reference-text parsing does so on 108/111. Missing required fields affect 48 predicted clips, and other interpretation issues affect 83 (the groups overlap). Unrecognized dialogue text, unknown/ambiguous menu items, quantities and incomplete corrections remain significant. Source data does not provide gold single-turn carts, so order accuracy remains null and the 80% complete-recorded-order goal is unverified. Lower WER must not be presented as that goal being achieved.

Under the revised missing-field contract, all 51 hand-authored text examples parse correctly, including the expected clarification decisions. Of these, 34 are complete orders and 17 correctly need a size question. The utterances are unchanged; expected size values and clarification flags were revised, and the earlier fixture was archived locally. This is a contract check, not independent model accuracy or an improvement from the old 51/51 default-filled result. All 22 compact test methods pass, including menu/food routing, reference-brand hint isolation, overlap exclusion, missing required fields, negated choices, in-line revisions and cached public-audio inference. The shared dataset manifest still verifies. Detailed predictions, audio, weights and experimental diagnostics remain ignored; this report and compact hashes/metrics in evaluation_history.json are the reviewable record. No commit or push was made.

**Parsing and conversation handling update (2026-12-11).** This stage adds shared parsing logic used by both CRF and BERT backends; it does not retrain either model or Whisper. Recognized greetings, social closings, payment remarks and clearly past food mentions are separated from active ordering text and exposed in `ignored_spans` for review. Money amounts stay out of item quantities. Known allergy/negation statements and uncertain food or ingredient text remain visible rather than being discarded for failing a menu lookup. When spans are removed, the tagger labels the remaining text again so side conversation does not continue to influence the order's BIO labels. Original Whisper transcripts and WER inputs remain unchanged.

Menu questions produce responses listing available matches and do not automatically add queried foods to the cart. Standalone size/choice replies can request earlier context. Explicit size/spice descriptions resolve compatible menu variants; reversed two-word food names and barbecue/BBQ normalization improve matching, while sentence boundaries prevent accidentally joining separate dishes into a new name. Vague quantities such as “some fries” now produce a quantity question. Unknown and ambiguous item issues also expose structured clarification choices.

`order --session PATH` stores one menu's current order between calls. For example, “one pizza” asks for size; “large” fills that field; “make it two” changes the same line's quantity. Additions, ingredient revisions, menu-item clarification replies, cancellation and restarting retain or update the existing cart. A payment or social turn leaves it intact. A bare “large” remains unresolved when multiple items need a size. Negated replies such as “not small” do not select that option, and food restrictions supplied alongside a clarification reply are preserved. These are explicit dialogue rules and state transitions, not a claim that the CRF learned to classify arbitrary conversation. Broader unrecognized conversation remains a limitation.

Evaluation replays all 111 frozen turbo outputs from the earlier run, retaining exactly the same recordings, source menus, reference text and raw transcription dictionaries. No clips were filtered, no benchmark text was added to training, and independent single-turn clips were not combined into invented conversations. This isolates the parser change; Whisper was not rerun. CPU parser replay averaged 4.52 ms per clip in this local check. Full-pipeline latency was not remeasured and is left null in the replay report.

| Same 111 frozen transcripts | Before | After |
| --- | --- | --- |
| Order without clarification | 2 | 2 |
| Order with only missing-field questions | 26 | 31 |
| Other interpretation problems | 83 | 77 |
| Explicitly routed payment-only turn | Previously a no-item problem | 1 |
| WER of unchanged raw Whisper output | 17.54% | 17.54% |

Six clips lose their previous non-missing interpretation issues, with no previously issue-free clip gaining such an issue under this diagnostic. Examples include reversed “quesadilla, chicken”, “Pad Thai, spice level mild”, barbecue name matching and a payment-only reply. On reference-text parsing, interpretation-problem clips changed from 74 to 70. Ignored conversational spans are recorded on 33 predicted turns. Four turns are marked as needing context; those still count among the interpretation-problem clips rather than being counted as completed orders.

The order-or-missing-only diagnostic rises from 28/111 (25.23%) to 33/111 (29.73%). It does not establish correct-cart accuracy, and the separately routed payment turn is excluded from that numerator. Complete outputs remain at two, so the 80% complete-order goal is still unverified and this is a modest measured improvement. Many remaining clips contain ASR food-name errors, unsupported foods, menu variants or dialogue that needs additional turns. Persistent session behavior is validated with hand-authored tests and terminal examples, not an independent human-verified dialogue benchmark. All 25 test methods pass; the original 51 text examples still have the expected parsing/clarification outcomes, with 34 complete orders and 17 size questions. Shared data hashes still verify. Results and fingerprints are retained in evaluation_history.json; large local artifacts remain ignored. README.md contains the session and replay test commands. No commit or push was made.

**Menu choices and follow-up replies (2026-12-11).** The parser now asks “Which size would you like?” or “Which spice level would you like?” when it recognizes a dish with several variants. A reply such as “large for the fries” applies to the named line. “I’ll have those” can select a single item offered in an earlier menu response. The session keeps a choice open when several items are possible. It also handles explicit replacements such as “instead of the burger, can I have a turkey sandwich?” and can fill the count after “some fries.”

Menu matching recognizes alternate names such as “fish filet sandwich” and more specific restatements such as “a fried rice, a chicken fried rice.” Similar spellings such as “Penny Marinara” produce a menu suggestion that requires confirmation. The parser preserves menu availability and required choices.

| Result on the same 111 saved Whisper transcripts | Previous parser | Updated parser |
| --- | ---: | ---: |
| Ready orders | 2 | 4 |
| Identified items with only missing fields | 31 | 32 |
| Specific variant question with no other interpretation issue | 0 | 7 |
| Other interpretation issues | 77 | 67 |
| Non-order turns | 1 | 1 |

Seven of the ten clips that moved out of the interpretation-issue category now ask a specific variant question. The two new ready carts are the fish sandwich and the chicken fried rice restatement. The menus, recordings, and saved transcriptions are identical across both runs. The measured transcription WER stays at 17.54%. The replay scores single recorded turns, while the session tests exercise complete sequences of follow-up replies. All 26 test methods pass and the 51 text development examples still match their expected orders and clarification decisions. Four ready carts on the replay leave the 80% goal unverified. A complete-dialogue evaluation would measure how many orders finish after the customer answers the new questions.

**Order notes and retraining check (2026-12-11).** The order JSON now has a `notes` list. Unresolved items, variant choices and food modifications retain the customer's wording, the affected line when known, and available choices when relevant. For example, “without truffle aioli” stays visible as a note that needs review. Required choices still produce clarification questions. Serving and packaging instructions such as “to go,” “cut in half,” and “in separate bags” can be carried with the order and survive follow-up replies. Payment remarks stay out of the notes.

The parser also recognizes “without sauce” when the menu offers “No Sauce,” preserves known items and counts when the speaker trails off, and handles repeated counts and explicit restatements. On the same 111 saved Whisper transcripts, 40 clips have review notes. Four orders are ready, 40 have only missing-field or variant questions, 66 have other interpretation issues, and one is a non-order turn. The explicit restatement “cheese sandwich, AKA grilled cheese” moved from an interpretation issue to a recognized item with missing choices. These are replay diagnostics. They do not measure whether the final cart is correct.

The same parser produced four ready orders and 66 interpretation-issue clips with the original CRF, with CRF v4, and with every token carrying a neutral BIO label. The trained taggers produced review notes on 40 clips compared with 20 using menu and parser logic alone. Equal aggregate counts can hide different item and field errors. This check supports keeping the current tagger while prioritizing menu choices and complete conversation examples. A later retraining experiment should use separately annotated real ordering speech for missed items, modifiers, negations and restatements, and reserve the current recordings for comparison. The 51 curated text examples and all 27 automated tests passed.

**Counting clarification as a handled turn (2026-12-11).** A ready order and a specific question covering all unresolved required fields both count toward the handled-turn rate. For example, “Which size would you like?” is a useful response to “one pizza” when size is required. The pipeline now asks for a repeat when it has an unresolved issue and no more specific question. Generic repeats are tracked separately. A review of the intended action or the customer's next reply can establish whether that repeat was appropriate.

| Same 111 turns | Whisper transcript | Reference transcript |
| --- | ---: | ---: |
| Ready order | 4 | 4 |
| Specific clarification | 40 | 50 |
| Generic repeat requested | 21 | 19 |
| Other unresolved response | 45 | 38 |
| Non-order turn | 1 | 0 |
| Ready or specifically clarified | 44/111 (39.64%) | 54/111 (48.65%) |

Eleven clips meet the handled-turn criteria only when the parser receives the reference transcript. One meets them only with Whisper's output. For example, the reference “Penne Marinara” identifies a menu item that Whisper transcribed as “Penny, Penny Marinara.” Ten clips still fall outside the handled category despite zero word edits under the WER normalization. Reference text can recover misheard food names, while menu ambiguity, partial requests and missing conversation context can remain. The handled-turn rate measures the response the parser can produce. Complete-order accuracy needs expected carts and follow-up turns.

### BERT Aug and CRF v4 on the public audio cohort

The public diagnostic cohort contains 111 clips, with 77 from DoorDash shard 5 and 34 from ai-coustics. Each handled-turn rate counts ready orders and specific clarification questions.

| Order parser | Whisper word error rate | Handled with Whisper transcripts | Handled with human reference transcripts |
| --- | ---: | ---: | ---: |
| CRF v4 | 17.54% (302/1,722) | 44/111 (39.64%) | 54/111 (48.65%) |
| BERT Aug | 20.56% (354/1,722) | 41/111 (36.94%) | 53/111 (47.75%) |

BERT Aug produced four ready orders with each transcript source. It handled 12 additional turns with the human references, increasing the rate by 10.81 percentage points. Specific clarifications increased from 37 to 49. The Colab BERT Aug run used Whisper `large-v3-turbo` on CUDA with `int8_float16` precision. Menu hints were enabled and VAD was disabled. Mean pipeline processing time was 1.10 seconds per clip, including the initial Whisper model load.

CRF v4 used saved Whisper transcripts, and BERT Aug used a fresh transcription run. Replay the same saved transcripts through both parsers to isolate the parser's effect. The 80% complete-order target requires an evaluation on recorded orders with verified final carts.

**How we can improve from here.** Use separate groups of real ordering conversations for training, validation and final testing. Keep every turn, audio clip, reference transcript and Whisper transcript from a conversation in the same split. Keep each speaker or recording session within one split when identifiers are available, and check for duplicate audio across splits. The existing 111 clips have already informed development. Use them for regression comparisons and reserve new conversations for the final test.

1. **Label the dialogue before picking a model to retrain.** For each conversation, record the restaurant menu, the expected action after each turn, and the final cart. The action could be adding an item, asking for a size, asking for a repeat, or leaving the cart alone during a payment comment. This lets us check whether the pipeline asks the right question and applies the customer's answer to the right item.
2. **Add real transcripts to CRF training where the labels are wrong.** Annotate items, quantities, sizes, modifiers and negations on corrected customer transcripts from the training split. Include examples with fillers, corrections and short replies that are underrepresented in the current text set. We can also train on separately annotated Whisper versions of those utterances. Label the words that actually appear in each transcript. Missing words can be marked as needing clarification in the dialogue annotations. Compare the resulting CRF with v4 on held-out real transcripts and final carts.
3. **Target Whisper where speech recognition changes the order.** Use paired audio and corrected transcripts from the training split for any Whisper experiment. Focus evaluation on food names, quantities, sizes and negations as well as overall WER. Compare each candidate on the same validation recordings with the same menus and parser.
4. **Fix menu and conversation errors in the pipeline.** Add verified aliases for dish names, retain restaurant-specific choices, and test follow-ups that refine or replace items. Track correct questions and complete carts as separate metrics. A justified repeat earns credit for the turn when it matches the expected action. The final cart score checks whether the whole conversation produced the intended order.

Start with a small annotated set of complete conversations and run the current pipeline on both the reference and Whisper transcripts. That comparison can show whether to prioritize food-name recognition, CRF labels or how the cart changes across replies.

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
