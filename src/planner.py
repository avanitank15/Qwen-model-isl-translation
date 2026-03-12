import json
import re

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()

def rule_plan(text: str, lang: str = "en"):
    t = normalize_text(text)
    gloss = ["I"]
    emotion = "neutral"
    intensity = "normal"

    if any(w in t for w in ["happy", "glad", "pleased", "खुश", "प्रसन्न"]):
        emotion = "happy"
    if any(w in t for w in ["very", "really", "extremely", "बहुत", "काफी"]):
        intensity = "high"

    if ("progress" in t or "प्रगति" in t or "तरक्की" in t) and emotion == "happy":
        gloss = ["PROGRESS", "I", "HAPPY", "VERY"] if intensity == "high" else ["PROGRESS", "I", "HAPPY"]
    elif emotion == "happy":
        gloss = ["I", "HAPPY", "VERY"] if intensity == "high" else ["I", "HAPPY"]
    elif any(w in t for w in ["thank", "धन्यवाद", "शुक्रिया"]):
        gloss = ["THANK-YOU"]
    elif any(w in t for w in ["work", "काम"]):
        gloss = ["WORK"]

    timing = []
    start = 0
    fpsign = 24
    for token in gloss:
        timing.append({"token": token, "start_frame": start, "end_frame": start + fpsign - 1})
        start += fpsign

    return {
        "input_text": text,
        "lang": lang,
        "planner": "rules",
        "gloss": gloss,
        "emotion": emotion,
        "intensity": intensity,
        "non_manuals": {
            "eyebrows": "raised" if emotion == "happy" else "neutral",
            "mouth": "smile" if emotion == "happy" else "neutral"
        },
        "timing": timing,
        "notes": "Rule-based prototype plan. Replace with curated ISL resources for research-grade use."
    }

SYSTEM_PROMPT = """You are a planning engine for a research prototype that converts text into a simplified ISL-style wireframe sign plan.
Return ONLY valid JSON with these keys:
input_text, lang, planner, gloss, emotion, intensity, non_manuals, timing, notes

Rules:
- gloss must be a list of uppercase tokens
- emotion must be one of: happy, neutral, sad
- intensity must be one of: normal, high
- non_manuals must include eyebrows and mouth
- timing must be a list of objects with token, start_frame, end_frame
- use compact simplified glosses suitable for prototype animation
- do not include markdown
"""

def _extract_first_json(text: str):
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model response")
    return json.loads(text[start:end+1])

def qwen_plan(text: str, lang: str = "en", model_name: str = "Qwen/Qwen2.5-3B-Instruct", max_new_tokens: int = 300):
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
    except Exception as e:
        raise RuntimeError(f"Transformers/Torch not available: {e}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype="auto",
        device_map="auto"
    )

    user_prompt = f"""Input text: {text}
Language: {lang}

Return a simplified ISL-style gloss plan in JSON.
For the sentence 'I am very happy with the progress', a good prototype gloss would be:
["PROGRESS", "I", "HAPPY", "VERY"]
"""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None
        )
    text_out = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    plan = _extract_first_json(text_out)

    # basic normalization
    plan["input_text"] = text
    plan["lang"] = lang
    plan["planner"] = f"qwen:{model_name}"
    plan["gloss"] = [str(x).upper() for x in plan.get("gloss", ["I"])]

    if "timing" not in plan or not isinstance(plan["timing"], list) or not plan["timing"]:
        timing = []
        start = 0
        for token in plan["gloss"]:
            timing.append({"token": token, "start_frame": start, "end_frame": start + 23})
            start += 24
        plan["timing"] = timing

    if "non_manuals" not in plan:
        plan["non_manuals"] = {"eyebrows": "neutral", "mouth": "neutral"}

    plan.setdefault("emotion", "neutral")
    plan.setdefault("intensity", "normal")
    plan.setdefault("notes", "Qwen-generated prototype plan.")
    return plan

def build_plan(text: str, lang: str = "en", use_qwen: bool = False, model_name: str = "Qwen/Qwen2.5-3B-Instruct"):
    if use_qwen:
        try:
            return qwen_plan(text=text, lang=lang, model_name=model_name)
        except Exception as e:
            plan = rule_plan(text=text, lang=lang)
            plan["notes"] += f" Fallback used because Qwen planning failed: {e}"
            plan["planner"] = "rules-fallback"
            return plan
    return rule_plan(text=text, lang=lang)
