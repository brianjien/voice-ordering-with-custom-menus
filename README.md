# Voice Ordering

## Download and prepare datasets

Install dependencies, download the text datasets, and prepare the shared BIO data:

```bash
python -m pip install -r requirements.txt
python -m voice_ordering download
python -m voice_ordering prepare
```

Download all six shards of [DoorDash Audio Benchmarks](https://huggingface.co/datasets/doordash/doordash-audio-benchmarks) and create the menu-matched audio splits:

```bash
for shard in 0 1 2 3 4 5; do
  python -m voice_ordering download-audio --source doordash --shard "$shard"
done
python -m voice_ordering prepare-audio-splits
```

The source [license](https://huggingface.co/datasets/doordash/doordash-audio-benchmarks/blob/main/LICENSE) requires attribution and prohibits voiceprints or biometric identification. The prepared manifests are in `data/processed/restaurant_audio/`: 292 training clips, 70 validation clips, and 69 reserved test clips. Splits share no ordering tasks or exact audio files. The test manifest hash is frozen in `split.json`. The retained Whisper v3/v4 checkpoints trained on source recordings now in validation and test, so a fresh Whisper training run is needed before using this split for an independent fine-tuned model comparison.

## Test

Run the compact unit suite:

```bash
python -m unittest discover -s tests -q
```

Evaluate the current pretrained Whisper + CRF pipeline on **validation**:

```bash
python -m voice_ordering evaluate-audio \
  --manifest data/processed/restaurant_audio/validation.jsonl \
  --model artifacts/crf_v4/model.crfsuite \
  --whisper-model large-v3-turbo --device cuda --compute-type int8_float16 --no-vad \
  --output artifacts/audio_validation.json
```

Evaluate the new fine-tuned Whisper model on the same validation clips:

```bash
python -m voice_ordering evaluate-audio \
  --manifest data/processed/restaurant_audio/validation.jsonl \
  --model artifacts/crf_v4/model.crfsuite \
  --whisper-model artifacts/whisper_new_split/ctranslate2 \
  --device cuda --compute-type int8_float16 --no-vad \
  --output artifacts/whisper_new_split/validation_pipeline_cuda.json
```

For a fish shell with pip-installed CUDA libraries, run this first:

```bash
python -m voice_ordering order --menu menus/pizza.json --model artifacts/crf_v4/model.crfsuite \
  --audio order.wav --whisper-model large-v3-turbo --device cuda --compute-type int8_float16 --no-vad
```

## Local voice demo

Run the demo from the project root with a trained BERT checkpoint in
`artifacts/bert/model`. In the BERT virtual environment, install the speech
runtime and start the local server.

```bash
python -m pip install faster-whisper==1.2.1 av==16.1.0
python -m voice_ordering.web_demo
```

Open [Voice Order](http://127.0.0.1:8765/), select a menu and BERT or CRF,
then allow microphone access and record a short order. The McDonald's sample
menu supports "One Big Mac without pickles and two large fries." Add a menu
JSON file to `menus/` and restart the server to include it in the list. Use
`--menu` to select the initial menu.


```bash
python -m voice_ordering train --augment --output artifacts/crf_v4
```
