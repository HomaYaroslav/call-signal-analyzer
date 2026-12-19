import gradio as gr
import traceback
import soundfile as sf
from events import find_events

COLORS = {"overlap": "#e67e22", "interruption": "#c0392b", "long_silence": "#7f8c8d",
          "fast_speech": "#2980b9", "raised_voice": "#8e44ad"}

DEMO = {
    "duration": 20, "rtf": 0.0, "timings": {},
    "turns": [{"start": 0, "end": 6, "speaker": "A"},
              {"start": 5, "end": 12, "speaker": "B"},
              {"start": 15, "end": 20, "speaker": "A"}],
    "words": [{"start": i, "end": i + 0.8} for i in list(range(12)) + list(range(15, 20))],
    "transcript": [
        {"speaker": "A", "start": 0, "end": 6, "text": "Добрий день, чим можу вам допомогти?"},
        {"speaker": "B", "start": 5, "end": 12, "text": "Так, у мене проблема з рахунком, і я вже втретє дзвоню з цього питання."},
        {"speaker": "A", "start": 15, "end": 20, "text": "Розумію вас, зараз я все перевірю і одразу скажу вам, що саме сталося з вашим рахунком, і як це швидко виправити."},
    ],
}

def bar(s, e, d, color, title):
    left, width = s / d * 100, max((e - s) / d * 100, 0.5)
    return (f'<div title="{title}" style="position:absolute;left:{left}%;width:{width}%;'
            f'top:3px;bottom:3px;background:{color};border-radius:4px;opacity:.85"></div>')

def row(label, bars):
    return (f'<div style="display:flex;align-items:center;margin:4px 0">'
            f'<div style="width:110px;font-size:13px">{label}</div>'
            f'<div style="position:relative;flex:1;height:26px;background:rgba(128,128,128,.15);'
            f'border-radius:4px">{bars}</div></div>')

def timeline(result, events):
    d = result["duration"]
    html = ""
    for spk in sorted({t["speaker"] for t in result["turns"] if t["speaker"]}):
        bars = "".join(bar(t["start"], t["end"], d, "#3b82f6", f'{spk} {t["start"]}-{t["end"]}')
                       for t in result["turns"] if t["speaker"] == spk)
        html += row("Мовець " + spk, bars)
    for kind, color in COLORS.items():
        evs = [e for e in events if e["event"] == kind]
        if evs:
            bars = "".join(bar(e["start"], e["end"], d, color, f'{kind} {e["confidence"]}') for e in evs)
            html += row(kind, bars)
    return html

def analyze(path, saved=False, n="2"):
    if saved:
        import json
        from features import raised_voice_events
        result = json.load(open("out_2spk.json", encoding="utf-8"))
        audio, sr = sf.read("test.wav")
        events = find_events(result) + raised_voice_events(audio, sr, result["turns"])
        events.sort(key=lambda e: e["start"])
    elif path is None:
        result = DEMO
        events = find_events(result) + [{"start": 8, "end": 10, "speaker": "B",
                                         "event": "raised_voice", "confidence": 0.8}]
    else:
        from pipeline import run
        from features import raised_voice_events
        result = run(path, num_speakers=None if n == "авто" else int(n))
        audio, sr = sf.read(path)
        events = find_events(result) + raised_voice_events(audio, sr, result["turns"])
        events.sort(key=lambda e: e["start"])

    t = result["timings"]
    metrics = (f'Тривалість: {result["duration"]:.1f} с, RTF: {result["rtf"]:.2f}. '
               + ", ".join(f"{k}: {v:.1f} с" for k, v in t.items()))
    table = [[e["start"], e["end"], e["speaker"], e["event"], e["confidence"]] for e in events]
    text = "\n".join(f'[{s["start"]:.1f}-{s["end"]:.1f}] {s["speaker"]}: {s["text"]}'
                     for s in result["transcript"])
    return metrics, timeline(result, events), table, text

def run_audio(p, n):
    if not p:
        return "Спочатку запиши голос і натисни Stop", "", [[None] * 5], ""
    try:
        return analyze(p, False, n)
    except Exception as e:
        traceback.print_exc()
        return "Помилка: " + str(e), "", [[None] * 5], ""

with gr.Blocks(title="Call Signal Analyzer", theme=gr.themes.Soft()) as app:
    gr.Markdown("# Call Signal Analyzer\n"
                "Аудіо → транскрипт, мовці, таймлайн подій з confidence. "
                "Показує лише спостережувані сигнали цього запису, а не оцінює людей.")
    audio = gr.Audio(type="filepath", sources=["microphone", "upload"], label="Запиши голос або завантаж wav")
    speakers = gr.Radio(["авто", "1", "2", "3"], value="2", label="Кількість мовців")
    with gr.Row():
        run_btn = gr.Button("Аналізувати", variant="primary")
        demo_btn = gr.Button("Показати приклад")
        saved_btn = gr.Button("Показати збережений результат")
    metrics = gr.Markdown()
    tl = gr.HTML()
    table = gr.Dataframe(headers=["start", "end", "speaker", "event", "confidence"], label="Події")
    text = gr.Textbox(lines=8, label="Транскрипт")
    outs = [metrics, tl, table, text]
    run_btn.click(run_audio, [audio, speakers], outs)
    demo_btn.click(lambda: analyze(None), None, outs)
    saved_btn.click(lambda: analyze(None, True), None, outs)

if __name__ == "__main__":
    app.launch()