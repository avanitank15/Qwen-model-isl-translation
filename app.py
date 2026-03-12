import json
import os
import streamlit as st

from src.planner import build_plan
from src.renderer import render_sign_animation

st.set_page_config(page_title="Qwen ISL Wireframe Animator", layout="wide")
st.title("Qwen-Connected ISL Wireframe Research Prototype")
st.caption("Text -> optional Qwen gloss planner -> neon wireframe animation")

text = st.text_area("Input text", "I am very happy with the progress", height=120)
lang = st.selectbox("Language", ["en", "hi"], index=0)
use_qwen = st.checkbox("Use local Qwen planner", value=False)
model_name = st.text_input("Qwen model", "Qwen/Qwen2.5-0.5B-Instruct")
fps = st.slider("FPS", 8, 24, 12)
frames_per_sign = st.slider("Frames per sign", 12, 40, 24)

if st.button("Generate"):
    os.makedirs("outputs", exist_ok=True)
    plan = build_plan(text=text, lang=lang, use_qwen=use_qwen, model_name=model_name)
    gif_path = os.path.join("outputs", "streamlit_qwen_demo.gif")
    json_path = os.path.join("outputs", "streamlit_qwen_demo.json")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

    render_sign_animation(plan=plan, out_gif=gif_path, fps=fps, frames_per_sign=frames_per_sign)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Plan JSON")
        st.json(plan)
    with c2:
        st.subheader("Animation")
        st.image(gif_path)

    with open(gif_path, "rb") as f:
        st.download_button("Download GIF", f, file_name="isl_animation.gif", mime="image/gif")
    with open(json_path, "rb") as f:
        st.download_button("Download JSON", f, file_name="isl_plan.json", mime="application/json")
