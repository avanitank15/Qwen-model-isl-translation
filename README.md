# Qwen-Connected ISL Wireframe Research Prototype

This project is a ready-to-run research prototype for:

- text -> gloss planning
- optional local **Qwen** planning
- gloss JSON -> neon wireframe sign animation
- Streamlit UI
- CLI single-text and batch CSV mode

## What Qwen does here

Qwen is used as the **planning layer**. It converts text into a structured gloss plan:
- gloss sequence
- emotion
- intensity
- non-manual markers
- timing

The renderer then converts that plan into a wireframe animation.

## Install

```bash
pip install -r requirements.txt
```

## Streamlit

```bash
streamlit run app.py
```

## CLI: rule-based fallback

```bash
python -m src.cli --text "I am very happy with the progress" --gif outputs/demo.gif --json outputs/demo.json
```

## CLI: use local Qwen

```bash
python -m src.cli --text "I am very happy with the progress" --use-qwen --model Qwen/Qwen2.5-3B-Instruct --gif outputs/qwen.gif --json outputs/qwen.json
```

## Batch CSV

Prepare a CSV with a `text` column.

```bash
python -m src.cli --csv data/sample_inputs.csv --use-qwen --model Qwen/Qwen2.5-3B-Instruct --outdir outputs/batch
```

## Notes

- This is a **research scaffold**, not a linguistically validated full ISL system.
- If Qwen is unavailable locally, the planner automatically falls back to a small rule-based planner.
- Replace the prototype gloss rules with a curated ISL lexicon for stronger research quality.
