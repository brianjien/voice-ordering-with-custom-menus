# Voice Ordering

## Download datasets

```bash
python -m voice_ordering download
python -m voice_ordering prepare
python -m voice_ordering verify-data
```

The 111 audio evaluation clips come from [DoorDash Audio Benchmarks](https://huggingface.co/datasets/doordash/doordash-audio-benchmarks) (77 clips from shard 5) and [ai-coustics Drive-Thru](https://huggingface.co/datasets/ai-coustics/aic_drive_thru_intercom_en) (34 clips). Each command extracts audio and writes a manifest with the reference transcripts.

```bash
python -m voice_ordering download-audio --source doordash --shard 5
python -m voice_ordering download-audio --source intercom
```

Prepare the benchmark with the original training and validation manifests if you have them locally.

```bash
python -m voice_ordering prepare-audio-tests \
  --manifests data/raw/doordash/shard-5/manifest.jsonl data/raw/aic_drive_thru/manifest.jsonl \
  --exclude artifacts/whisper_v3/data/train.jsonl data/processed/audio_v2/validation.jsonl
```

On a fresh checkout, use the downloaded manifests from DoorDash shards 0–4 as the exclusion list. Both preparation commands write `data/processed/food_audio_test.jsonl`.

```bash
for shard in 0 1 2 3 4; do
  python -m voice_ordering download-audio --source doordash --shard "$shard"
done

python -m voice_ordering prepare-audio-tests \
  --manifests data/raw/doordash/shard-5/manifest.jsonl data/raw/aic_drive_thru/manifest.jsonl \
  --exclude data/raw/doordash/manifest.jsonl data/raw/doordash/shard-{1,2,3,4}/manifest.jsonl
```

## Test

```bash
python -m unittest discover -s tests -v
python -m voice_ordering evaluate --model artifacts/crf_v4/model.crfsuite --output artifacts/crf_v4/validation_check.json
python -m voice_ordering evaluate-orders --model artifacts/crf_v4/model.crfsuite --menu menus/demo.json --output artifacts/crf_v4/order_check.json
```

BERT validation using your teammate's saved predictions:

```bash
python -m voice_ordering evaluate \
  --predictions artifacts/bert/validation_predictions.jsonl \
  --output artifacts/bert/metrics.json
```

Try text orders and missing-field questions:

```bash
python -m voice_ordering order --model artifacts/crf_v4/model.crfsuite --menu menus/pizza.json --text "one pizza"
python -m voice_ordering order --model artifacts/crf_v4/model.crfsuite --menu menus/burgers.json --text "one burger uh no make it two burgers and a large fry"
python -m voice_ordering order --model artifacts/crf_v4/model.crfsuite --menu menus/mcdonalds.json --text "one Big Mac and large fries"
python -m voice_ordering order --model artifacts/crf_v4/model.crfsuite --menu menus/sandwiches.json --text "one reuben sandwich"
python -m voice_ordering order --model artifacts/crf_v4/model.crfsuite --menu menus/burgers.json --text "one burger without truffle aioli, to go"
```

Test follow-up replies, corrections and payment remarks in one session:

```bash
for text in "start over" "one pizza" "large" "make it two" "I'll pay by card"; do
  python -m voice_ordering order --model artifacts/crf_v4/model.crfsuite \
    --menu menus/pizza.json --session artifacts/demo_session.json --text "$text"
done
```

Test a reply that names the item it applies to:

```bash
for text in "start over" "one pizza and fries" "large for the fries" "small for the pizza"; do
  python -m voice_ordering order --model artifacts/crf_v4/model.crfsuite \
    --menu menus/demo.json --session artifacts/demo_session.json --text "$text"
done
```

Test the audio pipeline on the same prepared benchmark:

```bash
export LD_LIBRARY_PATH="$(python -c 'import sysconfig; from pathlib import Path; print(":".join(str(p) for p in Path(sysconfig.get_path("purelib")).glob("nvidia/*/lib")))')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m voice_ordering evaluate-audio \
  --manifest data/processed/food_audio_test.jsonl \
  --model artifacts/crf_v4/model.crfsuite \
  --whisper-model large-v3-turbo --device cuda --compute-type int8_float16 --no-vad \
  --output artifacts/audio/pipeline_food_latest.json
```

To run the same audio test with BERT, use `--backend bert` and set `--model` to your saved BERT checkpoint directory. Use a separate `--output` file to compare the two runs.

Retest parsing with saved transcripts, without rerunning Whisper:

```bash
python -m voice_ordering evaluate-audio \
  --manifest data/processed/food_audio_test.jsonl --model artifacts/crf_v4/model.crfsuite \
  --transcripts artifacts/audio/pipeline_food_latest.json --output artifacts/audio/parser_replay.json
```

Test a recording:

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
