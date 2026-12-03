import json, sys
from statistics import median

def conf(value, thr):
    return round(min(1.0, max(0.5, 0.5 + 0.5 * (value / thr - 1))), 2)

def ev(start, end, speaker, kind, c):
    return {"start": round(start, 2), "end": round(end, 2), "speaker": speaker, "event": kind, "confidence": c}

def find_events(result, silence_s=2.0, overlap_s=0.3, fast_ratio=1.4):
    events = []
    turns = sorted(result["turns"], key=lambda t: t["start"])

    # overlap and interruption: from diarization turns
    for i, a in enumerate(turns):
        for b in turns[i + 1:]:
            if b["start"] >= a["end"]:
                break
            if a["speaker"] == b["speaker"]:
                continue
            dur = min(a["end"], b["end"]) - b["start"]
            if dur < overlap_s:
                continue
            events.append(ev(b["start"], b["start"] + dur, b["speaker"], "overlap", conf(dur, overlap_s)))
            if b["end"] > a["end"]:
                events.append(ev(b["start"], a["end"], b["speaker"], "interruption", conf(dur, overlap_s)))

    # long silence: gap between consecutive words
    words = result["words"]
    for w1, w2 in zip(words, words[1:]):
        gap = w2["start"] - w1["end"]
        if gap > silence_s:
            events.append(ev(w1["end"], w2["start"], None, "long_silence", conf(gap, silence_s)))

    # fast speech: words per second vs this speaker's median
    rates = {}
    for seg in result["transcript"]:
        dur = seg["end"] - seg["start"]
        n = len(seg["text"].split())
        if dur >= 2 and n >= 5:
            rates.setdefault(seg["speaker"], []).append((seg, n / dur))
    for spk, items in rates.items():
        base = median(r for _, r in items)
        for seg, r in items:
            if r > fast_ratio * base:
                events.append(ev(seg["start"], seg["end"], spk, "fast_speech", conf(r / base, fast_ratio)))

    return sorted(events, key=lambda e: e["start"])

if __name__ == "__main__":
    if len(sys.argv) > 1:
        data = json.load(open(sys.argv[1], encoding="utf-8"))
    else:
        data = {
            "turns": [{"start": 0, "end": 5, "speaker": "A"}, {"start": 4, "end": 8, "speaker": "B"}],
            "words": [{"start": 0, "end": 1, "word": "hi"}, {"start": 4, "end": 5, "word": "ok"}],
            "transcript": [],
        }
    print(json.dumps(find_events(data), ensure_ascii=False, indent=2))