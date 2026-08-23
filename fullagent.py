import json
import re
import datetime
from llama_cpp import Llama
import logging
logging.getLogger("llama_cpp").setLevel(logging.ERROR)
import sys
import pyttsx3
import queue
import time
import numpy as np
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import keyboard
import threading
import winsound
import requests

# 1. Конфиг

MAX_STEPS = 5 
MAX_NEW_TOKENS = 200 
TOOLS_PATH = './tools.json'
MODEL_PATH = "vosk-model-small-ru-0.22"
SAMPLE_RATE = 16000   
CHANNELS = 1

MAX_RECORD_DURATION = 7    
SILENCE_DURATION = 1.5     
SILENCE_THRESHOLD = 500    
SILENCE_MARGIN = 150        

# 2. Функции

_todos = []

def set_timer(minutes: int) -> str:
    def _fire():
        time.sleep(minutes * 60)
        winsound.Beep(1000, 1000)   # 1000 Гц, 1 секунда
    threading.Thread(target=_fire, daemon=True).start()
    return "ok"

def set_reminder(text: str, time_str: str) -> str:
    def _fire():
        delay = _seconds_until(time_str)
        if delay is None:
            return
        time.sleep(delay)
        speak(text)   # ← твоя функция TTS
    threading.Thread(target=_fire, daemon=True).start()
    return "ok"

def _seconds_until(time_str: str):
    m = re.search(r"(\d{1,2}):(\d{2})", time_str)
    if not m:
        return None
    h, mm = int(m.group(1)), int(m.group(2))
    now = datetime.datetime.now()
    target = now.replace(hour=h, minute=mm, second=0, microsecond=0)
    if target <= now:
        target += datetime.timedelta(days=1)  
    return (target - now).total_seconds()

def get_weather() -> str:
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": 55.7558, "longitude": 37.6173,   # Москва
                "current": "temperature_2m,weather_code",
            },
            timeout=5,
        )
        data = r.json()["current"]
        temp = data["temperature_2m"]
        code = data["weather_code"]
        desc = _weather_desc(code)
        return f"{temp}°, {desc}."
    except Exception:
        return "Не могу получить погоду."

def _weather_desc(code: int) -> str:
    if code == 0: return "ясно"
    if code in (1, 2): return "переменная облачность"
    if code == 3: return "пасмурно"
    if code in (45, 48): return "туман"
    if code in (51, 53, 55): return "морось"
    if code in (61, 63, 65): return "дождь"
    if code in (71, 73, 75): return "снег"
    if code in (80, 81, 82): return "ливень"
    if code in (95, 96, 99): return "гроза"
    return "неизвестно"


def get_time() -> str:
    now = datetime.datetime.now()
    return f"{now.strftime('%H:%M')}"

def add_todo(text: str) -> str:
    _todos.append(text)
    return "ok"

def remove_todo(text: str) -> str:
    if text in _todos:
        _todos.remove(text)
        return "ok"
    return "ok"

def get_todos() -> str:
    if not _todos:
        return " "
    return  " ".join(_todos)

FUNCTIONS = {
    "set_timer": set_timer,
    "set_reminder": set_reminder,
    "get_weather": get_weather,
    "get_time": get_time,
    "add_todo": add_todo,
    "remove_todo": remove_todo,
    "get_todos": get_todos,
}

# 3. Парсер 

def parse_tool_call(text: str):
    m = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL)
    if m:
        raw = m.group(1)
    else:
        start = text.find("{")
        if start == -1:
            return None
        depth = 0
        raw = None
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    raw = text[start:i + 1]
                    break
        if raw is None:
            return None
    try:
        data = json.loads(raw)
        return data["name"], data.get("arguments", {})
    except (json.JSONDecodeError, KeyError):
        return None

# 4. Цикл

def record_command(model):
    rec = KaldiRecognizer(model, SAMPLE_RATE)
    q = queue.Queue()

    def callback(indata, frames, time_info, status):
        q.put(bytes(indata))

    noise_samples, noise_floor = [], None
    threshold = SILENCE_THRESHOLD
    silence = 0.0
    chunk = int(SAMPLE_RATE * 0.1 * CHANNELS * 2)  

    with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=chunk,
                           dtype="int16", channels=CHANNELS, callback=callback, device=2):
        start = time.time()
        while True:
            try:
                data = q.get(timeout=0.5)
            except queue.Empty:
                if time.time() - start >= MAX_RECORD_DURATION:
                    break
                continue

            samples = np.frombuffer(data, dtype=np.int16)  
            level = np.sqrt(np.mean(samples.astype(np.float32) ** 2))

            if time.time() - start < 0.4:
                noise_samples.append(level)
            elif noise_floor is None and noise_samples:
                noise_floor = sum(noise_samples) / len(noise_samples)
                threshold = max(noise_floor + SILENCE_MARGIN, SILENCE_THRESHOLD)

            if level < threshold:
                silence += 0.1
                if silence >= SILENCE_DURATION:
                    break
            else:
                silence = 0.0

            rec.AcceptWaveform(data)

    return json.loads(rec.FinalResult()).get("text", "").strip()


def speak(text: str):
    engine = pyttsx3.init()
    engine.setProperty("rate", 180)    
    engine.setProperty("volume", 1.0)
    engine.say(text)
    engine.runAndWait()
    engine.stop()

def load_model(path):
    llm = Llama(
        model_path=path, 
        n_ctx=2048,          
        n_gpu_layers=-1,
        verbose=False,          
    )

    with open(TOOLS_PATH, "r", encoding="utf-8") as f:
        tools = json.load(f)

    return llm, tools

def generate(llm, tools, messages):

    resp = llm.create_chat_completion(
        messages=messages,
        tools=tools,
        max_tokens=MAX_NEW_TOKENS,
        temperature=0.5,
        top_p=0.8,
        top_k=40
    )

    return resp["choices"][0]["message"]["content"]


def ask(llm, tools, user_text):
    messages = [
    {"role": "user", "content": user_text},
]


    for _ in range(MAX_STEPS):
        answer = generate(llm, tools, messages)

        parsed = parse_tool_call(answer)
        if parsed is None:
            return answer

        name, arguments = parsed
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"name": name, "arguments": arguments}],
        })

        if name in FUNCTIONS:
            arguments = arguments or {}
            arguments = {k: v for k, v in arguments.items() if v is not None}
            result = FUNCTIONS[name](**arguments)
        else:
            result = f"Ошибка: неизвестная функция {name}"

        messages.append({"role": "tool", "content": result})

    return answer

if __name__ == "__main__":

    if len(sys.argv) < 2:
        path = '../models/lucy.gguf'
    else:
        path = sys.argv[1]

    llm, tools = load_model(path)
    print("Люси готова.\n")

    try:
        model = Model(MODEL_PATH)
        while True:
            keyboard.wait('space')
            text = record_command(model)

            if not text:
                continue
            print(text)
            response = ask(llm, tools, text)
            speak(response)
            print(f"{response}\n")

    except KeyboardInterrupt:
        pass
    finally:
        try:
            llm.close()
        except Exception:
            pass