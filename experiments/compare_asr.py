import json, sys
sys.path.insert(0, ".")
import jiwer
from pipeline import run

def clean(t):
    for ch in ",.?!-":
        t = t.replace(ch, "")
    return " ".join(t.lower().split())

ref = clean(open("data/ref.txt", encoding="utf-8").read())
rows = []
for size in ["tiny", "base", "small"]:
    r = run("test.wav", model_size=size, num_speakers=2)
    hyp = clean(" ".join(s["text"] for s in r["transcript"]))
    rows.append([size, round(jiwer.wer(ref, hyp), 3), round(jiwer.cer(ref, hyp), 3), round(r["timings"]["asr"], 1)])
    print(rows[-1])
json.dump(rows, open("data/asr_compare.json", "w"))