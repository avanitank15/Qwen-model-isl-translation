import argparse
import csv
import json
import os

from .planner import build_plan
from .renderer import render_sign_animation

def run_single(text, lang, use_qwen, model_name, gif_path, json_path, fps, frames_per_sign):
    plan = build_plan(text=text, lang=lang, use_qwen=use_qwen, model_name=model_name)
    os.makedirs(os.path.dirname(gif_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    render_sign_animation(plan=plan, out_gif=gif_path, fps=fps, frames_per_sign=frames_per_sign)
    return gif_path, json_path

def run_batch(csv_path, outdir, lang, use_qwen, model_name, fps, frames_per_sign):
    os.makedirs(outdir, exist_ok=True)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            text = row.get("text", "").strip()
            if not text:
                continue
            stem = f"sample_{idx+1:03d}"
            gif_path = os.path.join(outdir, stem + ".gif")
            json_path = os.path.join(outdir, stem + ".json")
            run_single(text, lang, use_qwen, model_name, gif_path, json_path, fps, frames_per_sign)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", type=str, default=None)
    p.add_argument("--lang", type=str, default="en")
    p.add_argument("--use-qwen", action="store_true")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--gif", type=str, default="outputs/demo.gif")
    p.add_argument("--json", type=str, default="outputs/demo.json")
    p.add_argument("--csv", type=str, default=None)
    p.add_argument("--outdir", type=str, default="outputs/batch")
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--frames-per-sign", type=int, default=24)
    args = p.parse_args()

    if args.csv:
        run_batch(args.csv, args.outdir, args.lang, args.use_qwen, args.model, args.fps, args.frames_per_sign)
        print("Batch outputs written to:", args.outdir)
    else:
        text = args.text or "I am very happy with the progress"
        gif_path, json_path = run_single(text, args.lang, args.use_qwen, args.model, args.gif, args.json, args.fps, args.frames_per_sign)
        print("GIF:", gif_path)
        print("JSON:", json_path)

if __name__ == "__main__":
    main()
