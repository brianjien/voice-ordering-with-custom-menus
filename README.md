# Voice Ordering

## Download datasets

```bash
python -m voice_ordering download
python -m voice_ordering prepare
python -m voice_ordering verify-data

for shard in 0 1 2 3 4 5; do
  python -m voice_ordering download-audio --shard "$shard"
done
```

## Test

Automated tests and CRF validation:

```bash
python -m unittest discover -s tests -v
python -m voice_ordering evaluate
```

BERT validation using saved predictions:

```bash
python -m voice_ordering evaluate \
  --predictions artifacts/bert/validation_predictions.jsonl \
  --output artifacts/bert/metrics.json
```

Try text orders:

```bash
python -m voice_ordering order --menu menus/demo.json --text "two large pizzas with extra cheese and no onions"
python -m voice_ordering order --menu menus/demo.json --text "one burger uh no make it two burgers and a large fry"
```

Test the audio pipeline on shard 5:

```bash
export LD_LIBRARY_PATH="$(python -c 'import sysconfig; from pathlib import Path; print(":".join(str(p) for p in Path(sysconfig.get_path("purelib")).glob("nvidia/*/lib")))')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m voice_ordering evaluate-audio \
  --manifest data/raw/doordash/shard-5/manifest.jsonl \
  --model artifacts/crf_v4/model.crfsuite \
  --whisper-model artifacts/whisper_v4/ctranslate2 \
  --device cuda --offline \
  --output artifacts/audio/pipeline_latest_shard5.json
```
