import csv, json, os, sys
sys.path.insert(0, ".")
import soundfile as sf
from pipeline import run
from events import find_events
from features import raised_voice_events

clips = sys.argv[1] if len(sys.argv) > 1 else "data/clips"
res = sys.argv[2] if len(sys.argv) > 2 else "data/results"
out = sys.argv[3] if len(sys.argv) > 3 else "data/preds.csv"

EVENTS = ["overlap", "interruption", "long_silence", "fast_speech", "raised_voice"]
os.makedirs(res, exist_ok=True)
rows = []
for f in sorted(os.listdir(clips)):
    path = clips + "/" + f
    r = run(path, num_speakers=2)
    open(res + "/" + f + ".json", "w", encoding="utf-8").write(json.dumps(r, ensure_ascii=False))
    audio, sr = sf.read(path)
    found = {e["event"] for e in find_events(r) + raised_voice_events(audio, sr, r["turns"])}
    rows.append([f] + [int(e in found) for e in EVENTS])
    print(f, sorted(found))

with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["file"] + EVENTS)
    w.writerows(rows)
print("saved", out)