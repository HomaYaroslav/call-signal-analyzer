import json, math, os, sys, time
import soundfile as sf
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline

def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        g = math.gcd(16000, sr)
        audio = resample_poly(audio, 16000 // g, sr // g).astype("float32")
    return audio

def run(path, model_size="small", language="uk", num_speakers=None):
    name = "pyannote/speaker-diarization-3.1"
    tok = os.environ["HF_TOKEN"]
    try:
        diar_pipe = Pipeline.from_pretrained(name, token=tok)
    except TypeError:
        diar_pipe = Pipeline.from_pretrained(name, use_auth_token=tok)
    asr = WhisperModel(model_size, device="cpu", compute_type="int8")

    t = {}
    s = time.time()
    diar = diar_pipe(path, num_speakers=num_speakers)
    diar = getattr(diar, "speaker_diarization", diar)
    t["diarization"] = time.time() - s
    turns = [{"start": round(seg.start, 2), "end": round(seg.end, 2), "speaker": spk}
             for seg, _, spk in diar.itertracks(yield_label=True)]

    s = time.time()
    segs, info = asr.transcribe(load_audio(path), language=language, word_timestamps=True, vad_filter=True)
    words = [{"start": w.start, "end": w.end, "word": w.word.strip()}
             for seg in segs for w in seg.words]
    t["asr"] = time.time() - s

    def speaker_at(x):
        for turn in turns:
            if turn["start"] <= x <= turn["end"]:
                return turn["speaker"]
        return None

    for w in words:
        w["speaker"] = speaker_at((w["start"] + w["end"]) / 2)

    transcript = []
    for w in words:
        if transcript and transcript[-1]["speaker"] == w["speaker"]:
            transcript[-1]["text"] += " " + w["word"]
            transcript[-1]["end"] = w["end"]
        else:
            transcript.append({"speaker": w["speaker"], "start": w["start"],
                               "end": w["end"], "text": w["word"]})

    total = sum(t.values())
    return {"duration": info.duration, "timings": t, "rtf": total / info.duration,
            "turns": turns, "words": words, "transcript": transcript}

if __name__ == "__main__":
    result = run(sys.argv[1], num_speakers=int(sys.argv[3]) if len(sys.argv) > 3 else None)
    out = sys.argv[2] if len(sys.argv) > 2 else "out.json"
    open(out, "w", encoding="utf-8").write(json.dumps(result, ensure_ascii=False, indent=2))
    print("saved", out)