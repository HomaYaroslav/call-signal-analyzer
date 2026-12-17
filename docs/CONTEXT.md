# Контекст проєкту: call-signal-analyzer

Завдання: AI-супервайзер дзвінків, аудіоаналітика без великої LLM. Audio -> транскрипт + мовці + таймлайн подій з confidence + метрики.
Події (лише спостережувані, без висновків про особистість чи психічний стан): overlap, raised_voice, long_silence, fast_speech, interruption.
Обмеження: тільки CPU, дедлайн 3 тижні від старту (уточнити актуальну дату), мова українська/змішана.
Результат здаємо: GitHub + локальне демо, mini-dataset (100-150 кліпів, 5 міток) + annotation guideline, research report з fairness/error analysis, презентація.
Метрики: WER/CER, DER, F1/AUROC по подіях, FPR для "напруження", RTF/RAM/latency.
Пропускаємо: streaming-діаризацію (максимум чанки 10-30 с), власний encoder.

## Стек і середовище
- Windows, VS Code, проєкт у C:\dev\call-signal-analyzer 
- Python 3.12, venv у .venv (активація: .venv\Scripts\activate)
- pip запускати тільки як: python -m pip install ... (pip.exe блокує Windows Application Control)
- requirements.txt: faster-whisper, pyannote.audio>=3.1,<4, torch==2.5.1, torchaudio==2.5.1, speechbrain<1.1, gradio
- Токен HuggingFace у змінній HF_TOKEN (PowerShell: $env:HF_TOKEN="hf_..."), прийняті умови на pyannote/speaker-diarization-3.1 і pyannote/segmentation-3.0
- .gitignore: .venv/, __pycache__/, *.wav, *.mp3, .env
- Репозиторій: github.com/HomaYaroslav/call-signal-analyzer, плоска структура: app.py, pipeline.py, events.py, features.py, classifier.py, requirements.txt, README.md, data/, docs/, experiments/

## Що вже зроблено
- pipeline.py: pyannote 3.1 діаризація + faster-whisper (small, int8, word timestamps) -> JSON (turns, words, transcript, timings, rtf). Код написаний, на реальному аудіо ще НЕ запускався.
- events.py: правила overlap, interruption, long_silence, fast_speech з confidence. Перевірено на прикладі (python events.py).
- features.py: raised_voice (гучність відносно норми цього мовця, +6 дБ). Перевірено на згенерованому сигналі.
- app.py: Gradio-демо (таймлайн кольоровими смужками, таблиця подій, транскрипт, метрики), кнопка "Показати приклад" працює без аудіо. Код написаний, перевірити запуском python app.py.

## Дані (рішення)
- SpeechDataAI/ukrainian-conversational-speech не підходить: комерційна ліцензія, аудіо не на HF, зразки лише на запит з корпоративної пошти.
- Відкриті українські діалоги майже відсутні; є односпікерні (Common Voice uk, FLEURS, openstt-uk) для WER/CER.
- Варіант з реальними діалогами: корпус AMI (англійська, CC BY 4.0, з розміткою мовців і overlap), дзеркало huggingface.co/datasets/FluidInference/ami-corpus-mirror. Для нього в pipeline треба language="en".
- Варіант синтетичних діалогів зі склеювання односпікерних кліпів (мітки відомі автоматично) запропоновано, користувач відмовився від монтажу і власних записів.
- Відкрите питання: звідки взяти хоч один короткий wav з голосом для тесту pipeline.py і демо.


## Статус
- [x] репозиторій створено і підключено
- [x] середовище встановлено 
- [x] «pipeline.py перевірено на реальному аудіо (Colab, бо Windows блокує av)»
- [x] «синтетичний діалог test.wav (AnyToSpeech), pyannote без підказки знайшов 5 мовців, з num_speakers=2 знайшов 2; RTF у Colab CPU 4.14, діаризація 202 с, розпізнавання 43с»
- [x] events.py
- [x] features.py
- [x] app.py перевірено запуском
- [ ] дані (mini-dataset і labels.csv)
- [x] «симуляція телефона: interruption F1 0.80 → 0.60
- [x] experiments/evaluate.py (precision, recall, F1, FPR,)
- [ ] експерименти 
- [ ] classifier.py 
- [ ] профілювання 
- [ ] звіт 

## Вимоги користувача до відповідей
Українською, прості мінімальні рішення, мінімальні правки, простий текст без зайвого форматування, короткі покрокові інструкції для терміналу.