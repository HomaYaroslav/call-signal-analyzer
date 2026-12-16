import csv, json, os, sys
sys.path.insert(0, ".")
import soundfile as sf
from events import find_events
from features import raised_voice_events

EVENTS = ["overlap", "interruption", "long_silence", "fast_speech", "raised_voice"]
rows = []
for f in sorted(os.listdir("data/clips")):
    r = json.load(open("data/results/" + f + ".json", encoding="utf-8"))
    audio, sr = sf.read("data/clips/" + f)
    found = {e["event"] for e in find_events(r) + raised_voice_events(audio, sr, r["turns"])}
    rows.append([f] + [int(e in found) for e in EVENTS])

with open("data/preds.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["file"] + EVENTS)
    w.writerows(rows)
print("saved data/preds.csv")