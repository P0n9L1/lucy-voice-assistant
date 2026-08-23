import json
import re
import datetime
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# 1. Конфиг

MAX_STEPS = 5 
MAX_NEW_TOKENS = 200  

# 2. Заглушки функций

def set_timer(minutes: int) -> str:
    return "ok"

def set_reminder(text: str, time: str) -> str:
    return "ok"

def get_weather() -> str:
    return "+18, ясно"

def get_time() -> str:
    now = datetime.datetime.now()
    return f"{now.strftime('%H:%M')}"

def add_todo(text: str) -> str:
    return "ok"

def remove_todo(text: str) -> str:
    return "ok"

def get_todos() -> str:
    return "купить молоко, сменить линзы"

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
    if not m:
        return None
    try:
        data = json.loads(m.group(1))
        return data["name"], data.get("arguments", {})
    except (json.JSONDecodeError, KeyError):
        return None

# 4. Цикл

def generate(model, tokenizer, tools, messages):

    inputs = tokenizer.apply_chat_template(
        messages, tools=tools, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)

    input_len = inputs["input_ids"].shape[1]
    outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)

    return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

def ask(model, tokenizer, tools, user_text: str) -> str:

    messages = [{"role": "user", "content": user_text}]

    for _ in range(MAX_STEPS):
        answer = generate(model, tokenizer, tools, messages)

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
            result = FUNCTIONS[name](**arguments)
        else:
            result = f"Ошибка: неизвестная функция {name}"

        messages.append({"role": "tool", "content": result})

    return answer