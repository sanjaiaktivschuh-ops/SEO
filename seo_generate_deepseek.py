#!/usr/bin/env python3
"""
Minimal SEO generator (DeepSeek edition)
- Input: brand, category
- Uses SerpAPI to expand keywords and scores them
- Picks the best keyword
- Generates a German description using DeepSeek via OpenAI-compatible API

Setup:
  pip install -r requirements.txt
  export SERPAPI_KEY=...
  export DEEPSEEK_API_KEY=...
  # optional: choose model: deepseek-chat (V3) or deepseek-reasoner (R1)
  export DEEPSEEK_MODEL=deepseek-chat

Run:
  python seo_generate_deepseek.py --brand "Skechers" --category "Damenschuhe > Sneaker"
"""

import os, sys, argparse, math, requests
from urllib.parse import urlencode

BIG_DOMAINS = ["amazon.", "zalando.", "deichmann.", "otto.", "aboutyou.", "snipes.", "adidas.", "nike.", "skechers.", "puma."]

def serp_related_searches(query: str, api_key: str, gl="de", hl="de", num=10):
    params = {"engine":"google","q":query,"gl":gl,"hl":hl,"num":num,"api_key":api_key}
    url = "https://serpapi.com/search.json?" + urlencode(params)
    r = requests.get(url, timeout=20); r.raise_for_status()
    data = r.json()
    ideas = []
    for item in (data.get("related_searches") or []):
        q = item.get("query"); 
        if q: ideas.append(q)
    for item in (data.get("organic_results") or [])[:num]:
        t = item.get("title","")
        if t and 2 <= len(t.split()) <= 6: ideas.append(t)
    seen, out = set(), []
    for s in ideas:
        s2 = " ".join(s.lower().split())
        if s2 not in seen:
            seen.add(s2); out.append(s2)
    return out[:40]

def serp_difficulty_proxy(query: str, api_key: str, gl="de", hl="de", num=10) -> float:
    params = {"engine":"google","q":query,"gl":gl,"hl":hl,"num":num,"api_key":api_key}
    url = "https://serpapi.com/search.json?" + urlencode(params)
    r = requests.get(url, timeout=20); r.raise_for_status()
    data = r.json()
    total = 0; hits = 0
    for item in (data.get("organic_results") or []):
        link = item.get("link",""); 
        if not link: continue
        total += 1
        if any(b in link for b in BIG_DOMAINS): hits += 1
    if total == 0: return 0.5
    return hits/total

def jaccard(a: set, b: set) -> float:
    if not a or not b: return 0.0
    return len(a & b)/len(a | b)

def score_keyword(term: str, brand: str, category: str, difficulty01: float) -> float:
    tok = lambda s: set(s.lower().replace(">", " ").split())
    rel = jaccard(tok(term), tok(brand + " " + category))
    demand_proxy = 1.0/(1 + 0.15*len(term.split()))
    if brand.lower() in term: demand_proxy *= 1.1
    comp = 1.0 - max(0.0, min(1.0, difficulty01))
    return 0.5*rel + 0.3*demand_proxy + 0.2*comp

def pick_best_keyword(brand: str, category: str, api_key: str) -> str:
    seeds = [
        f"{brand} {category.split('>')[-1].strip()}",
        f"{brand} {category}",
        f"{brand} damen", f"{brand} herren",
        f"{brand} neuheiten"
    ]
    pool = []
    for s in seeds: pool += serp_related_searches(s, api_key=api_key)
    uniq, seen = [], set()
    for p in pool:
        if 2 <= len(p.split()) <= 5 and p not in seen:
            seen.add(p); uniq.append(p)
    scored = []
    for t in uniq[:30]:
        diff = serp_difficulty_proxy(t, api_key=api_key)
        s = score_keyword(t, brand, category, diff)
        scored.append((s, t))
    scored.sort(reverse=True)
    return scored[0][1] if scored else f"{brand} {category.split('>')[-1].strip()}"

def generate_with_deepseek(brand: str, category: str, best_kw: str) -> str:
    # DeepSeek uses OpenAI-compatible API with base_url=https://api.deepseek.com
    from openai import OpenAI
    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    if not api_key:
        print("ERROR: DEEPSEEK_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    sys_msg = ("Du bist ein deutscher E-Commerce-SEO-Texter. "
               "Schreibe 180–260 Wörter, natürlich und hilfreich. "
               "Vermeide Keyword-Stuffing; nenne Nutzen, Passform, Pflege. "
               "Baue das Fokus-Keyword organisch ein.")
    user_msg = f"""
Marke: {brand}
Kategorie: {category}
Fokus-Keyword: {best_kw}
Abschnitte:
- Einleitung (1–2 Sätze, klarer Nutzen)
- Eigenschaften/Modelle (falls plausibel, ohne Erfindungen)
- Größe & Passform (kurze Tipps)
- Schluss mit CTA (neutral; keine Preis- oder Bestandsgarantie)
Stil: du-Form, sachlich-positiv, DE.
"""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"system","content":sys_msg},
                  {"role":"user","content":user_msg}],
        temperature=0.7, max_tokens=350
    )
    return resp.choices[0].message.content.strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brand", required=True)
    ap.add_argument("--category", required=True)
    args = ap.parse_args()

    serp_key = os.getenv("SERPAPI_KEY")
    if not serp_key:
        print("ERROR: SERPAPI_KEY is not set.", file=sys.stderr); sys.exit(1)

    best_kw = pick_best_keyword(args.brand, args.category, api_key=serp_key)
    desc = generate_with_deepseek(args.brand, args.category, best_kw)

    print("\n=== Best Keyword ===")
    print(best_kw)
    print("\n=== German Description (DeepSeek) ===")
    print(desc)

if __name__ == "__main__":
    main()
