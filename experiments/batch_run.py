import csv, os, sys
sys.path.insert(0, ".")
import soundfile as sf
from pipeline import run
from events import find_events
from features import raised_voice_events

EVENTS = ["overlap", "interruption", "long_silence", "fast_speech", "raised_voice"]
rows = []
for f in sorted(os.listdir("data/clips")):
    path = "data/clips/" + f
    r = run(path, num_speakers=2)
    os.makedirs("data/results", exist_ok=True)
    open("data/results/" + f + ".json", "w", encoding="utf-8").write(__import__("json").dumps(r, ensure_ascii=False))
    audio, sr = sf.read(path)
    found = {e["event"] for e in find_events(r) + raised_voice_events(audio, sr, r["turns"])}
    rows.append([f] + [int(e in found) for e in EVENTS])
    print(f, sorted(found))

with open("data/preds.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["file"] + EVENTS)
    w.writerows(rows)
print("saved data/preds.csv")