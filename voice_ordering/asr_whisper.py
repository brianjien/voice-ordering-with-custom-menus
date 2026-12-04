def transcribe_audio(path):
    import whisper
    model = whisper.load_model("base.en",device="cpu")
    result = model.transcribe(str(path), language="en",fp16=False)
    return result["text".strip()]
