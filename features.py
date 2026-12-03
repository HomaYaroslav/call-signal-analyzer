import json, sys
import numpy as np
import soundfile as sf
from events import conf, ev

def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)

def raised_voice_events(audio, sr, turns, win=1.0, margin_db=6.0):
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    windows = {}
    for t in turns:
        s = t["start"]
        while s + win <= t["end"]:
            db = rms_db(audio[int(s * sr):int((s + win) * sr)])
            if db > -50:
                windows.setdefault(t["speaker"], []).append((s, s + win, db))
            s += win

    events = []
    for spk, ws in windows.items():
        base = float(np.median([w[2] for w in ws]))
        for s, e, db in sorted(ws):
            if db - base > margin_db:
                c = conf(db - base, margin_db)
                last = events[-1] if events else None
                if last and last["speaker"] == spk and abs(last["end"] - s) < 0.01:
                    last["end"] = round(e, 2)
                    last["confidence"] = max(last["confidence"], c)
                else:
                    events.append(ev(s, e, spk, "raised_voice", c))
    return sorted(events, key=lambda e: e["start"])

if __name__ == "__main__":
    if len(sys.argv) > 2:
        audio, sr = sf.read(sys.argv[1])
        turns = json.load(open(sys.argv[2], encoding="utf-8"))["turns"]
    else:
        sr = 16000
        t = np.arange(9 * sr) / sr
        amp = np.where(t < 6, 0.05, 0.3)
        audio = amp * np.sin(2 * np.pi * 200 * t)
        turns = [{"start": 0, "end": 9, "speaker": "A"}]
    print(json.dumps(raised_voice_events(audio, sr, turns), ensure_ascii=False, indent=2))