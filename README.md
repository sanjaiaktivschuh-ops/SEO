
# Minimal SEO Generator — DeepSeek edition

Uses **SerpAPI** for keyword expansion and **DeepSeek** (OpenAI-compatible) for text generation.

## Install
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Environment
```bash
export SERPAPI_KEY=your_serpapi_key
export DEEPSEEK_API_KEY=your_deepseek_key
# optional, choose model:
export DEEPSEEK_MODEL=deepseek-chat   # or deepseek-reasoner
```

## Run
```bash
python seo_generate_deepseek.py --brand "Skechers" --category "Damenschuhe > Sneaker"
```

## Notes
- DeepSeek's API is **OpenAI-compatible** (set `base_url=https://api.deepseek.com`). Models include `deepseek-chat` (V3) and `deepseek-reasoner` (R1).
