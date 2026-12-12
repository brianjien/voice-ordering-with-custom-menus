# Voice Ordering

## Setup and datasets

```bash
python -m pip install -r requirements.txt
python -m voice_ordering download
python -m voice_ordering prepare
python -m voice_ordering verify-data
```

Download [DoorDash Audio Benchmarks](https://huggingface.co/datasets/doordash/doordash-audio-benchmarks) and prepare the audio splits once:

```bash
python -c 'from voice_ordering.audio_data import download_audio; [download_audio(shard=i) for i in range(6)]'
python -m voice_ordering prepare-audio-splits
```

Audio manifests are in `data/processed/restaurant_audio/`: 292 training, 70 validation, and 69 reserved test clips. Use validation while making changes; reserve `test.jsonl` for the final evaluation. Keep the existing split folder. Follow the source [license](https://huggingface.co/datasets/doordash/doordash-audio-benchmarks/blob/main/LICENSE).

## Train

Both text models use the shared text training and validation files. `--augment` adds training-only fillers and style contrasts.

```bash
python -m voice_ordering train --augment --output artifacts/crf_next
python -m voice_ordering train-bert --augment --epochs 3 --batch-size 8 --fp16 --output artifacts/bert
```

The BERT command requires CUDA. It saves weights and tokenizer files in `artifacts/bert/model/` and validation metrics in `artifacts/bert/metrics.json`.

## Test

Run the unit tests and evaluate either text model:

```bash
python -m unittest discover -s tests -q
python -m voice_ordering evaluate --backend crf --model artifacts/crf_next/model.crfsuite --output artifacts/crf_next/text_validation.json
python -m voice_ordering evaluate --backend bert --model artifacts/bert/model --output artifacts/bert/text_validation.json
```

For fish with pip-installed NVIDIA libraries, set the library path before Whisper GPU inference:

```fish
set -l cuda_libs (python -c 'import sysconfig; from pathlib import Path; print(":".join(str(p) for p in Path(sysconfig.get_path("purelib")).glob("nvidia/*/lib")))')
set -gx LD_LIBRARY_PATH $cuda_libs $LD_LIBRARY_PATH
python -c 'import ctypes; ctypes.CDLL("libcublas.so.12"); ctypes.CDLL("libcudnn.so.9"); print("CUDA libraries found")'
```

Run Whisper once on audio validation:

```bash
python -m voice_ordering evaluate-audio --manifest data/processed/restaurant_audio/validation.jsonl --backend crf --model artifacts/crf_next/model.crfsuite --whisper-model large-v3-turbo --device cuda --compute-type int8_float16 --no-vad --output artifacts/pipeline_validation/whisper.json
```

Compare CRF and BERT using exactly the same saved Whisper transcripts. These commands also parse the human reference text to show errors that remain without ASR:

```bash
python -m voice_ordering evaluate-audio --manifest data/processed/restaurant_audio/validation.jsonl --backend crf --model artifacts/crf_next/model.crfsuite --transcripts artifacts/pipeline_validation/whisper.json --output artifacts/pipeline_validation/crf.json
python -m voice_ordering evaluate-audio --manifest data/processed/restaurant_audio/validation.jsonl --backend bert --model artifacts/bert/model --transcripts artifacts/pipeline_validation/whisper.json --output artifacts/pipeline_validation/bert.json
```

If `artifacts/whisper_new_split/validation_turbo.json` already exists, use it as `--transcripts` for both commands to reuse the completed Whisper run. Replay reports measure parsing time only. Handled turns include specific clarification questions; they do not measure verified final-cart accuracy.

To test menu context in Whisper, add `--menu-prompt` to the audio validation command and save to a new output, such as `artifacts/pipeline_validation/crf_menu_prompt.json`. Use that same report as `--transcripts` for BERT. Compare WER and handled turns with the previous run before choosing this mode.

Add `--compact-menu-hints` to compare distinct-dish vocabulary against the existing menu prompt; save to a separate report and replay its transcripts with both parsers.

To compare the full Whisper model on validation:

```bash
python -m voice_ordering evaluate-audio --manifest data/processed/restaurant_audio/validation.jsonl --backend crf --model artifacts/crf_next/model.crfsuite --whisper-model large-v3 --device cuda --compute-type int8_float16 --no-vad --menu-prompt --beam-size 5 --output artifacts/pipeline_validation/crf_large_v3.json
python -m voice_ordering evaluate-audio --manifest data/processed/restaurant_audio/validation.jsonl --backend bert --model artifacts/bert/model --transcripts artifacts/pipeline_validation/crf_large_v3.json --output artifacts/pipeline_validation/bert_large_v3.json
```
