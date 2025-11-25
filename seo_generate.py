b#!/usr/bin/env python3
"""
Category-aware SerpAPI -> candidates -> DeepSeek keyword verify (Top-N)
-> DeepSeek content (short meta or long structured page) -> tidy & QA.

Env vars:
  SERPAPI_KEY
  DEEPSEEK_API_KEY
  (optional) DEEPSEEK_MODEL = deepseek-chat | deepseek-reasoner
  (optional) SITE_NAME = Schuh-Club

Examples:
  # Long structured English category page:
  python seo_generate_deepseek.py \
    --brand "Skechers" --category "Damenschuhe > Sneaker" \
    --mode long --lang en --top_n 4 --verbose

  # Short German meta:
  python seo_generate_deepseek.py \
    --brand "Skechers" --category "Damenschuhe > Sneaker" \
    --mode short --lang de --top_n 4
"""

from __future__ import annotations

import os
import re
import sys
import csv
import math
import time
import html
import json
import argparse
from typing import List, Dict, Tuple, Optional

import requests
from bs4 import BeautifulSoup

# ----------------------- Config & constants -----------------------

SIM_DUP = 0.92
SIM_FILL = 0.96

THRESHOLDS = {
    "relevance_min": 0.35,
    "popularity_min": 0.18,
    "ease_min": 0.20,
    "intent_min": 0.00,
    "generality_min": 0.45,
}

WEIGHTS = {
    "relevance": 0.40,
    "popularity": 0.25,
    "ease": 0.15,
    "intent": 0.12,
    "headness": 0.08,
}

BIG_DOMAINS = {
    "amazon.", "zalando.", "deichmann.", "otto.", "aboutyou.",
    "snipes.", "adidas.", "nike.", "skechers.", "puma."
}

BLOCK_DOMAINS_BRAND_FINDER = {
    "amazon.", "zalando.", "de.wikipedia.org", "facebook.", "instagram.",
    "twitter.", "x.com", "youtube.", "linkedin.", "otto.", "aboutyou.",
    "deichmann.", "snipes.", "puma.com", "nike.com", "adidas.",
    "footlocker."
}

COMPETITOR_TERMS = {
    "adidas", "nike", "puma", "reebok", "asics", "new balance",
    "converse", "vans", "timberland", "birkenstock", "dr martens",
    "ugg", "crocs", "clarks", "geox", "ecco", "tamaris", "gabor",
    "bugatti", "ara", "rieker", "boss", "tommy hilfiger", "lacoste",
    "le coq sportif", "deichmann", "snipes", "foot locker", "zalando",
    "otto", "about you"
}

KIDS_TOKENS = {
    "kinder", "kids", "junior", "mädchen", "maedchen",
    "jungen", "boys", "girls", "teen"
}

COLOR_TERMS = {
    "schwarz", "weiß", "weiss", "beige", "braun", "grau", "blau",
    "hellblau", "dunkelblau", "grün", "gruen", "khaki", "rot",
    "weinrot", "rosa", "pink", "lila", "violett", "gelb", "orange",
    "gold", "silber", "multicolor", "bunt"
}

SALES_TERMS = {
    "sale", "rabatt", "angebote", "angebot", "deals", "reduziert",
    "discount", "outlet", "günstig", "billig", "sparen",
    "preisvergleich", "black friday", "cyber monday"
}

SIZE_TERMS = {"größe", "groesse", "größen", "groeßen", "size",
              "eu", "uk", "us"}
SIZE_RE = re.compile(r"\b(3[5-9]|4[0-9]|50)(?:\.5)?\b")

TOO_SPECIFIC_MODS = {
    "neuheiten", "neue", "kollektion", "collection", "neu",
    "2023", "2024", "2025", "schmal", "weit", "weite", "extraweit",
    "wide", "narrow", "pfennigabsatz", "plateau", "chunky",
    "high-top", "low-top"
}

# Material / tech stems (lowercase, umlaut-folded)
MATERIAL_STEMS = {
    "leder", "wildleder", "nubuk", "textil", "mesh", "gummi",
    "kunstleder", "canvas", "baumwoll", "woll", "gore tex", "gore-tex",
    "sympatex", "primaloft", "memory foam", "arch fit", "skech air",
    "skech-air", "gel", "fresh foam", "boost", "flyknit", "zoomx",
    "react", "adiwear"
}

MATERIAL_STEM_RE = re.compile(
    r"(?i)\b(" + "|".join(re.escape(s) for s in MATERIAL_STEMS) + r")\w*\b"
)

GERMAN_STOP = {
    "der", "die", "das", "den", "des", "dem", "ein", "eine",
    "einer", "einem", "einen", "und", "oder", "mit", "ohne", "für",
    "im", "in", "an", "am", "auf", "von", "zu", "zum", "zur",
    "neu", "neue", "neuen", "neuer", "neues"
}

TRANSACTIONAL_HINTS = {
    "kaufen", "shop", "online", "bestellen", "angebot", "preis",
    "groeßen", "groesse", "größen", "damen", "herren"
}
AVOID_WEAK = {"was ist", "bedeutung", "geschichte", "wiki", "bewertung"}

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

BLOCK_PREP_RE = re.compile(r"\b(für|fur|fuer|von)\b", re.I)

# -------------------------- Category awareness -----------------------

def _umlaut_fold(s: str) -> str:
    return (s.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
            .replace("Ä", "ae").replace("Ö", "oe").replace("Ü", "ue")
            .replace("ß", "ss"))

def _normalize_text(s: str) -> str:
    s = _umlaut_fold(s.lower()).replace(">", " ")
    keep = (ch if ch.isalnum() or ch.isspace() else " " for ch in s)
    return "".join(keep)

def _canon(s: str) -> str:
    s = _normalize_text(s)
    s = re.sub(r"\s+", " ", s).strip()
    if ">" in s:
        s = s.split(">")[-1].strip()
    if " - " in s:
        s = s.split(" - ")[-1].strip()
    return s

CANON_MAP = {
    "sneaker": "sneakers",
    "sneakers": "sneakers",
    "turnschuhe": "sneakers",
    "laufschuhe": "running",
    "running": "running",
    "joggingschuhe": "running",
    "stiefel": "boots",
    "boots": "boots",
    "stiefeletten": "boots",
    "sandalen": "sandals",
    "sandals": "sandals",
    "pantoletten": "sandals",
    "loafer": "loafers",
    "slipper": "loafers",
    "mokassins": "loafers",
    "pumps": "heels",
    "high heels": "heels",
    "absatzschuhe": "heels",
}

CATEGORY_PROFILES = {
    "sneakers": {
        "seed_terms": {"sneaker", "sneakers", "schuhe"},
        "prefer_stems": {"sneaker", "komfort", "alltag", "freizeit"},
        "ban_stems": {"lauf", "trail", "wander"},
        "intent_boost": {"kaufen", "online", "shop"},
        "min_tokens": 2, "max_tokens": 5, "headness_target": 2
    },
    "running": {
        "seed_terms": {"running", "lauf", "laufschuhe"},
        "prefer_stems": {"daempf", "tempo", "training"},
        "ban_stems": {"leder", "elegant", "fashion"},
        "intent_boost": {"kaufen", "online"},
        "min_tokens": 2, "max_tokens": 5, "headness_target": 3
    },
    "boots": {
        "seed_terms": {"stiefel", "boots", "stiefeletten"},
        "prefer_stems": {"robust", "wetterschutz", "alltag"},
        "ban_stems": {"lauf", "running"},
        "intent_boost": {"kaufen", "online"},
        "min_tokens": 2, "max_tokens": 5, "headness_target": 2
    },
    "sandals": {
        "seed_terms": {"sandalen", "sandals", "pantoletten"},
        "prefer_stems": {"sommer", "leicht", "komfort"},
        "ban_stems": {"lauf", "trail"},
        "intent_boost": {"kaufen", "online"},
        "min_tokens": 2, "max_tokens": 5, "headness_target": 2
    },
    "loafers": {
        "seed_terms": {"loafer", "slipper", "mokassins"},
        "prefer_stems": {"smart", "komfort", "alltag"},
        "ban_stems": {"lauf", "running", "trail"},
        "intent_boost": {"kaufen", "online"},
        "min_tokens": 2, "max_tokens": 5, "headness_target": 2
    },
    "heels": {
        "seed_terms": {"pumps", "high heels", "absatzschuhe"},
        "prefer_stems": {"elegant", "abend", "anlass"},
        "ban_stems": {"lauf", "running", "trail"},
        "intent_boost": {"kaufen", "online"},
        "min_tokens": 2, "max_tokens": 5, "headness_target": 3
    },
}

def _category_profile(category: str) -> tuple[str, dict]:
    last = _canon(category)
    key = CANON_MAP.get(last, last)
    prof = CATEGORY_PROFILES.get(key, CATEGORY_PROFILES.get("sneakers"))
    return (key, prof)

# ------------------------------ NLP bits -----------------------------

def _stem_like(token: str) -> str:
    if len(token) > 4:
        suf = ("innen", "heiten", "ungen", "chen", "lein", "heit",
               "keit", "ung", "eren", "ern", "en", "er", "em", "es",
               "e", "s")
        for x in suf:
            if token.endswith(x) and len(token) - len(x) >= 4:
                return token[: -len(x)]
    return token

def _tokens(s: str) -> List[str]:
    raw = _normalize_text(s).split()
    tks = [_stem_like(t) for t in raw if t]
    return [t for t in tks if t not in GERMAN_STOP]

def _token_set(s: str) -> set:
    return set(_tokens(s))

def _bigrams(s: str) -> set:
    s2 = _normalize_text(s).replace(" ", "")
    return {s2[i:i+2] for i in range(len(s2)-1)} if len(s2) > 1 else set()

def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0

def _dice_bigram(a: str, b: str) -> float:
    A, B = _bigrams(a), _bigrams(b)
    if not A or not B:
        return 0.0
    return 2 * len(A & B) / (len(A) + len(B))

def term_similarity(a: str, b: str) -> float:
    return max(_jaccard(_token_set(a), _token_set(b)), _dice_bigram(a, b))

def _headness(term: str) -> float:
    n = len(_tokens(term))
    if n == 2:
        return 1.0
    if n == 3:
        return 0.8
    if n == 4:
        return 0.5
    if n <= 1 or n > 6:
        return 0.0
    return 0.3

def _prefer_stem_bonus(term_norm: str, stems: set[str]) -> float:
    hits = sum(1 for s in stems if s in term_norm)
    if hits == 0:
        return 0.0
    return min(0.10, 0.05 * hits)

# --------------------------- Policy checks ---------------------------

def is_color_specific(term: str) -> bool:
    t = _normalize_text(term)
    return any(f" {c} " in f" {t} " for c in COLOR_TERMS)

def has_too_specific_mod(term: str) -> bool:
    t = _normalize_text(term)
    return any(f" {m} " in f" {t} " for m in TOO_SPECIFIC_MODS)

def _contains_kids(term: str) -> bool:
    t = _normalize_text(term)
    return any(k in t.split() for k in KIDS_TOKENS)

def _contains_competitor(term: str, brand: str) -> bool:
    t = _normalize_text(term)
    bnorm = _umlaut_fold(brand.lower())
    for comp in COMPETITOR_TERMS:
        comp_norm = _umlaut_fold(comp.lower())
        if comp_norm == bnorm:
            continue
        if re.search(rf"(^|\s){re.escape(comp_norm)}(\s|$)", t):
            return True
    return False

def _contains_sales(term: str) -> bool:
    t = _normalize_text(term)
    if any(f" {s} " in f" {t} " for s in SALES_TERMS):
        return True
    return "%" in t

def _contains_sizes(term: str) -> bool:
    t = _normalize_text(term)
    if any(f" {s} " in f" {t} " for s in SIZE_TERMS):
        return True
    return bool(SIZE_RE.search(t))

def _gender_from_category(category: str) -> Optional[str]:
    c = _normalize_text(category)
    if "damen" in c or "damenschuh" in c:
        return "damen"
    if "herren" in c or "herrenschuh" in c:
        return "herren"
    return None

# ------------------------------ SerpAPI ------------------------------

def _serp_get(params: dict) -> dict:
    key = os.getenv("SERPAPI_KEY")
    if not key:
        raise ValueError("Missing SERPAPI_KEY")
    base = "https://serpapi.com/search.json"
    params.update({"engine": "google", "api_key": key})
    r = requests.get(base, params=params, timeout=25)
    r.raise_for_status()
    return r.json()

def serp_related_searches(query: str, num: int = 10) -> List[str]:
    js = _serp_get({"q": query, "hl": "de", "gl": "de", "num": num})
    ideas: List[str] = []
    for it in js.get("related_searches") or []:
        q = it.get("query")
        if q:
            ideas.append(q)
    for it in (js.get("organic_results") or [])[:num]:
        t = it.get("title", "")
        if t and 2 <= len(t.split()) <= 6:
            ideas.append(t)
    seen, out = set(), []
    for s in ideas:
        s2 = " ".join(s.lower().split())
        if s2 not in seen:
            seen.add(s2)
            out.append(s2)
    return out[:60]

def serp_total_results_popularity(term: str) -> float:
    js = _serp_get({"q": term, "hl": "de", "gl": "de", "num": 1})
    info = js.get("search_information", {})
    tot = info.get("total_results")
    if tot is None:
        tot = len(js.get("organic_results") or [])
    try:
        val = float(str(tot).replace(",", ""))
    except Exception:
        val = 0.0
    if val <= 0:
        return 0.0
    return min(1.0, math.log10(val + 1) / 5.0)

def serp_difficulty_proxy(term: str) -> float:
    js = _serp_get({"q": term, "hl": "de", "gl": "de", "num": 10})
    total, hits = 0, 0
    for it in js.get("organic_results") or []:
        link = it.get("link", "")
        if not link:
            continue
        total += 1
        if any(d in link for d in BIG_DOMAINS):
            hits += 1
    if total == 0:
        return 0.5
    return hits / total

def serp_find_brand_store(brand: str) -> Optional[str]:
    js = _serp_get({"q": brand, "hl": "de", "gl": "de", "num": 10})
    for it in js.get("organic_results") or []:
        link = it.get("link", "")
        if not link:
            continue
        host = link.lower()
        if any(b in host for b in BLOCK_DOMAINS_BRAND_FINDER):
            continue
        if _umlaut_fold(brand.lower())[:4] in host:
            return link
    return None

# -------------------------- Brand site scrape -------------------------

def fetch_brand_text(url: str, max_chars: int = 1200) -> str:
    if not url:
        return ""
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=20)
        r.raise_for_status()
    except Exception:
        return ""
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "img",
                     "video", "picture", "header", "footer", "nav",
                     "form", "aside"]):
        tag.decompose()
    text = " ".join(soup.get_text(" ").split())
    text = html.unescape(text)
    if len(text) > max_chars:
        text = text[:max_chars]
    return text

# ------------------------- Metrics & thresholds -----------------------

def _category_thresholds(category: str) -> dict:
    key, _ = _category_profile(category)
    base = THRESHOLDS.copy()
    if key == "running":
        base["relevance_min"] = 0.40
        base["generality_min"] = 0.50
    if key == "heels":
        base["popularity_min"] = 0.20
    return base

def _passes_th(m: Dict, category: str) -> bool:
    th = _category_thresholds(category)
    return (m["relevance"] >= th["relevance_min"] and
            m["popularity"] >= th["popularity_min"] and
            m["ease"] >= th["ease_min"] and
            m["intent"] >= th["intent_min"] and
            m["generality"] >= th["generality_min"])

def intent_bonus(term: str, prof: Optional[dict] = None) -> float:
    ts = _token_set(term)
    base = 0.0
    if ts & TRANSACTIONAL_HINTS:
        base += 0.12
    if prof:
        txt = _normalize_text(term)
        if any(p in txt for p in prof.get("intent_boost", set())):
            base += 0.06
    if any(w in term for w in AVOID_WEAK):
        base -= 0.15
    return base

def _metric_dict(term: str,
                 brand: str,
                 category: str) -> Dict:
    _key, prof = _category_profile(category)
    cat_last = _canon(category)

    rel = _jaccard(_token_set(term),
                   _token_set(f"{brand} {category}"))
    pop = serp_total_results_popularity(term)
    diff = serp_difficulty_proxy(term)
    ease = 1.0 - max(0.0, min(1.0, diff))
    ib = intent_bonus(term, prof)
    inten = max(0.0, min(1.0, (ib + 0.20) / 0.38))
    gen = term_similarity(term, f"{brand} {cat_last}")
    head = _headness(term)

    tnorm = " ".join(_normalize_text(term).split())
    prefer_b = _prefer_stem_bonus(tnorm, prof.get("prefer_stems", set()))

    score = (WEIGHTS["relevance"] * rel +
             WEIGHTS["popularity"] * pop +
             WEIGHTS["ease"] * ease +
             WEIGHTS["intent"] * inten +
             WEIGHTS["headness"] * head +
             prefer_b)

    return {
        "relevance": round(rel, 3),
        "popularity": round(pop, 3),
        "ease": round(ease, 3),
        "intent": round(inten, 3),
        "generality": round(gen, 3),
        "headness": round(head, 3),
        "score": round(score, 3),
        "search_volume": 0,
        "competition_index": round(1.0 - ease, 3)
    }

# ------------------------------ Utils -------------------------------

def _ranked_block(ranked: List[Dict], limit: int = 25) -> str:
    rows = ranked[:limit]
    head = ["keyword", "score", "relevance", "popularity",
            "ease", "intent", "generality", "headness",
            "search_volume", "competition_index"]
    lines = [" | ".join(head)]
    for r in rows:
        line = " | ".join([
            r["keyword"], str(r["score"]), str(r["relevance"]),
            str(r["popularity"]), str(r["ease"]), str(r["intent"]),
            str(r["generality"]), str(r["headness"]),
            str(r["search_volume"]), str(r["competition_index"])
        ])
        lines.append(line)
    return "\n".join(lines)

def _scrub_competitors(text: str, brand: str) -> str:
    out = text
    bnorm = _umlaut_fold(brand.lower())
    for comp in COMPETITOR_TERMS:
        comp_norm = _umlaut_fold(comp.lower())
        if comp_norm == bnorm:
            continue
        out = re.sub(rf"(?i)\b{re.escape(comp)}\b", " ", out)
        out = re.sub(rf"(?i)\b{re.escape(comp_norm)}\b", " ", out)
    return re.sub(r"\s{2,}", " ", out).strip()

def _tidy_commas(text: str) -> str:
    t = re.sub(r"\s+,", ",", text)
    t = re.sub(r",\s*,", ", ", t)
    t = re.sub(r",\s*\.", ".", t)
    t = re.sub(r"\(\s*,\s*", "(", t)
    t = re.sub(r",\s*\)", ")", t)
    t = re.sub(r"(?i)\b(mit|und|sowie)\s*,", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()

def _scrub_blocked_generic(text: str) -> str:
    out = text
    for k in KIDS_TOKENS:
        out = re.sub(rf"(?i)\b{re.escape(k)}\b", " ", out)
    for s in SALES_TERMS:
        out = re.sub(rf"(?i)\b{re.escape(s)}\b", " ", out)
    for s in SIZE_TERMS:
        out = re.sub(rf"(?i)\b{re.escape(s)}\b", " ", out)
    out = SIZE_RE.sub(" ", out)
    out = re.sub(r"[®™]", " ", out)
    out = _tidy_commas(out)
    return re.sub(r"\s{2,}", " ", out).strip()

def _scrub_blocked_short(text: str) -> str:
    out = _scrub_blocked_generic(text)
    for c in COLOR_TERMS:
        out = re.sub(rf"(?i)\b{re.escape(c)}\b", " ", out)
    out = MATERIAL_STEM_RE.sub(" ", out)
    return re.sub(r"\s{2,}", " ", out).strip()

def _scrub_blocked_long(text: str) -> str:
    # Long mode: allow generic materials (breathable fabrics, etc.)
    out = _scrub_blocked_generic(text)
    # Still avoid *hard colors* to keep it general.
    for c in COLOR_TERMS:
        out = re.sub(rf"(?i)\b{re.escape(c)}\b", " ", out)
    return re.sub(r"\s{2,}", " ", out).strip()

# ----------------- Keyword policy predicate (refactor) ----------------

def keyword_policy_violation(term_norm: str,
                             brand: str,
                             cat_last_norm: str,
                             gender: Optional[str]) -> bool:
    if BLOCK_PREP_RE.search(term_norm):
        return True
    if _contains_kids(term_norm):
        return True
    if _contains_competitor(term_norm, brand):
        return True
    if is_color_specific(term_norm):
        return True
    if has_too_specific_mod(term_norm):
        return True
    if _contains_sales(term_norm) or _contains_sizes(term_norm):
        return True
    if (_umlaut_fold(brand.lower()) not in term_norm and
            cat_last_norm not in term_norm):
        return True
    if gender == "damen" and "herren" in term_norm:
        return True
    if gender == "herren" and "damen" in term_norm:
        return True
    # ban materials/tech in keywords list (keep category-general)
    if MATERIAL_STEM_RE.search(term_norm):
        return True
    return False

# ---------------------- Keyword extraction pipeline -------------------

def _seed_phrases(brand: str, category: str) -> List[str]:
    canon_key, prof = _category_profile(category)
    cat_last = _canon(category)
    seeds = [f"{brand} {cat_last}", f"{brand} {category}"]

    gender = _gender_from_category(category)
    if gender is None:
        seeds += [f"{brand} damen", f"{brand} herren"]

    for t in prof["seed_terms"]:
        seeds.append(f"{brand} {t}")

    seeds += [
        f"{brand} {cat_last} online",
        f"{brand} {cat_last} kaufen",
        f"{brand} {canon_key}"
    ]
    return list(dict.fromkeys(seeds))

def ideas_from_serpapi(brand: str, category: str) -> List[str]:
    seeds = _seed_phrases(brand, category)
    pool: List[str] = []
    for q in seeds:
        pool.extend(serp_related_searches(q, num=10))
        time.sleep(0.25)
    return pool

def _filtered_terms(ideas: List[str],
                    brand: str,
                    category: str,
                    pool_cap: int) -> List[str]:
    _key, prof = _category_profile(category)
    seen_norm = set()
    out: List[str] = []
    cat_last_norm = _normalize_text(_canon(category))
    gender = _gender_from_category(category)

    for kw in ideas:
        term_norm = " ".join(_normalize_text(kw).split())
        n = len(term_norm.split())
        if n < prof["min_tokens"] or n > prof["max_tokens"]:
            continue
        if keyword_policy_violation(term_norm, brand,
                                    cat_last_norm, gender):
            continue
        if any(stem in term_norm for stem in prof["ban_stems"]):
            continue
        if (_umlaut_fold(brand.lower()) not in term_norm and
                cat_last_norm not in term_norm):
            continue
        if term_norm in seen_norm:
            continue
        seen_norm.add(term_norm)
        out.append(kw)
        if len(out) >= pool_cap:
            break
    return out

def _is_dup(term: str, selected: List[str], thr: float) -> bool:
    return any(term_similarity(term, s) >= thr for s in selected)

def extract_keywords_with_metrics(brand: str,
                                  category: str,
                                  pool_cap: int,
                                  verbose: bool
                                  ) -> Tuple[List[Dict], List[str]]:
    pool = ideas_from_serpapi(brand, category)
    if verbose:
        print(f"[SERP] ideas: {len(pool)}", file=sys.stderr)

    terms = _filtered_terms(pool, brand, category, pool_cap)
    if verbose:
        print(f"[PIPE] filtered: {len(terms)}", file=sys.stderr)

    scored: List[Tuple[str, Dict]] = []
    for t in terms:
        md = _metric_dict(t, brand, category)
        if not _passes_th(md, category):
            continue
        scored.append((t, md))

    pruned: List[Tuple[str, Dict]] = []
    for t, md in sorted(scored, key=lambda x: x[1]["score"],
                        reverse=True):
        if any(term_similarity(t, u) >= 0.84 for u, _ in pruned):
            continue
        pruned.append((t, md))

    full_ranked = [{"keyword": t, **md}
                   for t, md in sorted(pruned,
                                       key=lambda x: x[1]["score"],
                                       reverse=True)]

    full_ranked = [
        r for r in full_ranked
        if not BLOCK_PREP_RE.search(_normalize_text(r["keyword"]))
    ]

    base_top = [row["keyword"] for row in full_ranked[:10]]
    return full_ranked, base_top[:4]

# ---------------------- DeepSeek: keyword choose ----------------------

def _deepseek_keyword_sysmsg() -> str:
    return (
        "Du bist Senior-SEO. Deine Aufgabe: Wähle die besten Keywords "
        "für eine Marken-Kategorieseite eines Online-Shops. "
        "Ziele & Priorität: (1) Hohe Relevanz zu Marke & Kategorie, "
        "(2) Starke Kaufintention (transaktional: kaufen, bestellen, "
        "sneaker etc.), (3) Hohe Nachfrage/Popularität, (4) Machbare "
        "Konkurrenz (niedriger competition_index), (5) Bevorzuge Head- "
        "und Mid-Terms. Verbote: Kinder/Kids, Farben, Größen, Sale, "
        "Rabatt, Outlet, %, Wettbewerber, lokale Queries ('shop in der "
        "nähe', 'filiale', 'store'), und Wörter 'für', 'fur', 'fuer', "
        "'von'. Normalisierung: trimme, kleinschreibe, entferne "
        "Duplikate, wähle gebräuchlichste Wortstellung. Heuristik: "
        "sortiere primär nach Score, dann nach Relevanz, Intent, "
        "Popularität, niedriger Konkurrenz, Headness, Ease. Ausgabe: "
        "nur valides JSON im Format { 'top_keywords': ['k1','k2','k3',"
        "'k4'], 'notes': 'kurze Begründung (<=160 Zeichen, DE)' }. "
        "Genau N eindeutige Keywords, keine zusätzliche Erklärung oder "
        "Markdown."
    )

def _clean_deepseek_keywords(kws: List[str],
                             want: int,
                             verbose: bool) -> List[str]:
    cleaned: List[str] = []
    for kw in kws:
        if not isinstance(kw, str):
            continue
        norm = " ".join(_normalize_text(kw).split())
        if BLOCK_PREP_RE.search(norm):
            continue
        if _contains_kids(norm):
            continue
        if _contains_sales(norm) or _contains_sizes(norm):
            continue
        if is_color_specific(norm) or has_too_specific_mod(norm):
            continue
        if MATERIAL_STEM_RE.search(norm):
            continue
        if any(term_similarity(kw, x) >= 0.9 for x in cleaned):
            continue
        cleaned.append(kw)
        if len(cleaned) >= want:
            break
    if verbose:
        print(f"[DS] kept {len(cleaned)} of requested {want}",
              file=sys.stderr)
    return cleaned

def deepseek_choose_keywords(brand: str,
                             category: str,
                             ranked: List[Dict],
                             want: int,
                             verbose: bool) -> List[str]:
    from openai import OpenAI
    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    sys_msg = _deepseek_keyword_sysmsg()

    tab = _ranked_block(ranked, limit=25)
    canon_key, _ = _category_profile(category)
    user_msg = (
        f"Marke: {brand}\n"
        f"Kategorie: {category} (kanonisch: {canon_key})\n\n"
        "Kandidaten mit Metriken (Top 25):\n"
        f"{tab}\n\n"
        "JSON gefordert:\n"
        "{ 'top_keywords': ['k1','k2','k3','k4'], 'notes': '...'}\n"
        f"Anzahl: genau {want} eindeutige Keywords."
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": sys_msg},
                  {"role": "user", "content": user_msg}],
        temperature=0.3,
        max_tokens=400
    )
    raw = resp.choices[0].message.content.strip()

    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        if verbose:
            print("[DS] no JSON found, using baseline.", file=sys.stderr)
        return []

    try:
        data = json.loads(m.group(0))
    except Exception:
        if verbose:
            print("[DS] JSON parse error, using baseline.", file=sys.stderr)
        return []

    kws = data.get("top_keywords", [])
    return _clean_deepseek_keywords(kws, want, verbose)

# --------------------------- DeepSeek generation ----------------------

def _parse_meta_blocks(text: str) -> Tuple[str, str, str]:
    desc = ""
    mt = ""
    md = ""
    m1 = re.search(r"(?is)\bDESC:\s*(.+?)\s*(?:META_TITLE:|$)", text)
    if m1:
        desc = m1.group(1).strip()
    m2 = re.search(r"(?is)\bMETA_TITLE:\s*(.+?)\s*(?:META_DESCRIPTION:|$)",
                   text)
    if m2:
        mt = m2.group(1).strip()
    m3 = re.search(r"(?is)\bMETA_DESCRIPTION:\s*(.+)$", text)
    if m3:
        md = m3.group(1).strip()
    return desc, mt, md

def _gen_short_sysmsg(site: str) -> str:
    return (
        "Du bist ein deutscher E-Commerce-SEO-Texter. Erstelle: "
        "1) Kategoriebeschreibung (max. 155 Zeichen, vollständiger Satz), "
        "2) META_TITLE (50–60 Zeichen, ' | " + site + "' anhängen), "
        "3) META_DESCRIPTION (140–160 Zeichen). Nutze AUSSCHLIESSLICH "
        "die Top-4 Keywords (Reihenfolge behalten). WICHTIG: Keine Farben, "
        "keine Materialien, keine Größen, keine Modellnamen oder "
        "Technologien. Copy bleibt allgemein für die Kategorie. Du-Form, "
        "positiv; am Ende ein CTA mit 'bestellen'."
    )

def _gen_long_sysmsg(lang: str) -> str:
    if lang.lower().startswith("de"):
        return (
            "Du bist ein erfahrener SEO-Kategorietexter. "
            "Erstelle einen strukturierten, gut lesbaren Kategorietext "
            "(ca. 300–450 Wörter) mit Zwischenüberschriften (##), "
            "Einleitung, Features/Vorteile, Vielseitigkeit/Anlässe, "
            "Pflege & Passform (allgemein), Nachhaltigkeit/Haltbarkeit "
            "(allgemein) und einem dezenten CTA am Ende. "
            "Keine Preise, keine konkreten Modelle, keine Größen, "
            "keine harten Farbennennungen, keine Wettbewerber. "
            "Allgemeine Material-/Technologiebegriffe sind erlaubt "
            "(z. B. atmungsaktive Materialien, ergonomisches Design). "
            "Baue die Top-Keywords natürlich ein (ohne Stuffing). "
            "Sprache: sachlich-positiv, du-Form."
        )
    return (
        "You are an expert SEO category copywriter. "
        "Write a structured, readable category description "
        "(~300–450 words) with clear subheadings (##), including: "
        "intro, features/benefits, versatility/occasions, care & fit "
        "(general), sustainability/durability (general), and a soft CTA "
        "at the end. No prices, no exact models, no sizes, no explicit "
        "color mentions, no competitors. General materials/technology "
        "phrases are allowed (e.g., breathable fabrics, ergonomic "
        "design). Weave the Top-4 keywords naturally (no stuffing). "
        "Tone: helpful, confident, lifestyle-positive."
    )

def _gen_long_user_msg(brand: str,
                       category: str,
                       topk: List[str],
                       inspo: str,
                       lang: str) -> str:
    joined = ", ".join(topk)
    if len(inspo) > 600:
        inspo = inspo[:600]
    if lang.lower().startswith("de"):
        return (
            f"Marke: {brand}\nKategorie: {category}\n"
            f"Top-Keywords: {joined}\n\n"
            "Inspiration/Anmutung (nicht kopieren):\n"
            f"{inspo}\n\n"
            "Hinweise:\n"
            "- allgemeiner Kategorietext; keine Modelle/Seriennamen\n"
            "- keine Preise, Größen, Sales, harten Farben\n"
            "- am Ende sanfter CTA (online bestellen)\n"
            "- Überschriften mit '##'\n"
        )
    return (
        f"Brand: {brand}\nCategory: {category}\n"
        f"Top keywords: {joined}\n\n"
        "Inspiration/tone (do not copy):\n"
        f"{inspo}\n\n"
        "Notes:\n"
        "- general category text; no specific model series\n"
        "- avoid prices, sizes, sales, hard color words\n"
        "- finish with a soft CTA (order online)\n"
        "- use '##' for headings\n"
    )

def generate_with_deepseek_short(brand: str,
                                 category: str,
                                 topk: List[str],
                                 brand_inspo: str) -> Tuple[str, str, str]:
    from openai import OpenAI
    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    site = os.getenv("SITE_NAME", "Schuh-Club")
    sys_msg = _gen_short_sysmsg(site)

    inspo = (brand_inspo or "").strip()
    if len(inspo) > 400:
        inspo = inspo[:400]

    user_msg = (
        f"Marke: {brand}\n"
        f"Kategorie: {category}\n\n"
        f"Top-Keywords (nur diese, Reihenfolge beibehalten): "
        f"{', '.join(topk)}\n\n"
        "Inspiration (nicht kopieren, nur Ton/Struktur):\n"
        f"{inspo}\n\n"
        "ANTWORTFORMAT:\n"
        "DESC: <max 155 Zeichen, vollständiger Satz + CTA>\n"
        f"META_TITLE: <50–60 Zeichen, ' | {site}'>\n"
        "META_DESCRIPTION: <140–160 Zeichen, allgemein>\n"
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": sys_msg},
                  {"role": "user", "content": user_msg}],
        temperature=0.5,
        max_tokens=420
    )
    raw = resp.choices[0].message.content.strip()
    desc, meta_t, meta_d = _parse_meta_blocks(raw)

    desc = _scrub_competitors(desc, brand)
    desc = _scrub_blocked_short(desc)
    meta_t = _scrub_competitors(meta_t, brand)
    meta_t = _scrub_blocked_short(meta_t)
    meta_d = _scrub_competitors(meta_d, brand)
    meta_d = _scrub_blocked_short(meta_d)

    return desc, meta_t, meta_d

def generate_with_deepseek_long(brand: str,
                                category: str,
                                topk: List[str],
                                brand_inspo: str,
                                lang: str) -> Tuple[str, str, str]:
    from openai import OpenAI
    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    sys_msg = _gen_long_sysmsg(lang)

    inspo = (brand_inspo or "").strip()
    user_msg = _gen_long_user_msg(brand, category, topk, inspo, lang)

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": sys_msg},
                  {"role": "user", "content": user_msg}],
        temperature=0.6,
        max_tokens=900
    )
    content = resp.choices[0].message.content.strip()

    # No meta blocks here; we'll auto-build metas from long copy.
    body = _scrub_competitors(content, brand)
    body = _scrub_blocked_long(body)

    # Build simple meta from H1/first sentence.
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    h_like = next((ln for ln in lines if ln.startswith("##")), "")
    h_txt = h_like.replace("#", "").strip() if h_like else ""
    site = os.getenv("SITE_NAME", "Schuh-Club")

    if not h_txt:
        h_txt = f"{brand} { _canon(category).title() }"

    meta_title = f"{h_txt} | {site}"
    if len(meta_title) > 60:
        meta_title = meta_title[:60].rstrip(" .,-–—")

    first_sent = re.split(r"(?<=[.!?])\s", body, 1)[0]
    meta_desc = first_sent
    if len(meta_desc) > 160:
        meta_desc = meta_desc[:160].rstrip(" .,-–—")

    return body, meta_title, meta_desc

# --------------------- Final grammar/CTA/SERP fit ---------------------

def _hyphenate_terms(text: str) -> str:
    text = re.sub(r"(?i)\bherren\s+slip[-\s]?on\b", "Herren-Slip-On", text)
    text = re.sub(r"(?i)\bdamen\s+slip[-\s]?on\b", "Damen-Slip-On", text)
    return text

def _trim_to_sentence(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text.strip()
    cut = text[:limit]
    end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    if end >= 60:
        return cut[: end + 1].strip()
    return cut.rstrip(" .,-–—")

def _ensure_human_phrase(text: str) -> str:
    if re.search(r"(?i)alltag\s*&?\s*freizeit", text):
        return text
    if len(text) <= 130:
        return (text + " – ideal für Alltag & Freizeit").strip()
    return text

def _ensure_cta_short(text: str) -> str:
    if re.search(r"(?i)(jetzt|online)\s+kaufen|bestellen", text):
        return text
    add = " Jetzt online kaufen – bequem bestellen."
    if len(text) + len(add) <= 155:
        return (text + add).strip()
    short = " Jetzt bequem bestellen."
    if len(text) + len(short) <= 155:
        return (text + short).strip()
    return text

def _refine_desc_short(desc: str) -> str:
    d = desc.strip()
    d = _hyphenate_terms(d)
    d = _ensure_human_phrase(d)
    d = _ensure_cta_short(d)
    d = _trim_to_sentence(d, 155)
    return d

def _refine_meta_title(meta_t: str, brand: str) -> str:
    site = os.getenv("SITE_NAME", "Schuh-Club")
    t = meta_t.strip()
    if f" | {site}" not in t:
        t = f"{t} | {site}"
    if not t.lower().startswith(brand.lower()):
        t = f"{brand} – {t}"
    if len(t) > 60:
        t = t[:60].rstrip(" .,-–—")
    return t

def _refine_meta_desc(meta_d: str) -> str:
    d = meta_d.strip()
    if len(d) > 160:
        d = d[:160].rstrip(" .,-–—")
    d = _hyphenate_terms(d)
    d = re.sub(r"[®™]", " ", d)
    d = _tidy_commas(d)
    d = re.sub(r"\s{2,}", " ", d).strip()
    return d

# --------------------------------- CLI helpers ------------------------

def _print_table(rows: List[Dict], max_rows: int | None) -> None:
    cols = ["rank", "keyword", "score", "relevance", "popularity",
            "ease", "intent", "generality", "headness",
            "search_volume", "competition_index"]
    print("\n=== Keyword Metrics (ranked) ===")
    print(" | ".join(cols))
    print("-" * 110)
    show = rows if max_rows is None else rows[:max_rows]
    for i, r in enumerate(show, 1):
        print(" | ".join([
            str(i), r["keyword"], str(r["score"]), str(r["relevance"]),
            str(r["popularity"]), str(r["ease"]), str(r["intent"]),
            str(r["generality"]), str(r["headness"]),
            str(r["search_volume"]), str(r["competition_index"])
        ]))

def _save_csv(rows: List[Dict], path: str) -> None:
    cols = ["rank", "keyword", "score", "relevance", "popularity",
            "ease", "intent", "generality", "headness",
            "search_volume", "competition_index"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, r in enumerate(rows, 1):
            w.writerow([
                i, r["keyword"], r["score"], r["relevance"],
                r["popularity"], r["ease"], r["intent"],
                r["generality"], r["headness"],
                r["search_volume"], r["competition_index"]
            ])

def deepseek_review_text(brand: str,
                         category: str,
                         topk: List[str],
                         desc: str,
                         meta_t: str,
                         meta_d: str) -> Tuple[str, str, str]:
    from openai import OpenAI
    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    if not api_key:
        return desc, meta_t, meta_d
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    sys_msg = (
        "Du bist SEO-QA. Prüfe: Natürlichkeit, Meta-Längen, "
        "klare Nutzenkommunikation. Minimale Korrekturen. "
        "Keine Wettbewerber, keine Preise."
    )
    user_msg = (
        f"Marke: {brand}\nKategorie: {category}\n"
        f"Top-Keywords: {', '.join(topk)}\n\n"
        f"DESC:\n{desc}\n\nMETA_TITLE:\n{meta_t}\n\n"
        f"META_DESCRIPTION:\n{meta_d}\n\n"
        "ANTWORTFORMAT:\n"
        "DESC: <final>\nMETA_TITLE: <final>\nMETA_DESCRIPTION: <final>\n"
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": sys_msg},
                  {"role": "user", "content": user_msg}],
        temperature=0.2,
        max_tokens=420
    )
    raw = resp.choices[0].message.content.strip()
    d2, t2, md2 = _parse_meta_blocks(raw)
    return d2 or desc, t2 or meta_t, md2 or meta_d

def build_topk(brand: str,
               category: str,
               ranked: List[Dict],
               base_top: List[str],
               want: int,
               verbose: bool) -> List[str]:
    top = []
    try:
        ds = deepseek_choose_keywords(brand, category, ranked,
                                      want, verbose)
    except Exception as e:
        if verbose:
            print(f"[DS] verify error: {e}", file=sys.stderr)
        ds = []
    for kw in ds + base_top:
        norm = " ".join(_normalize_text(kw).split())
        if BLOCK_PREP_RE.search(norm):
            continue
        if any(term_similarity(kw, x) >= 0.9 for x in top):
            continue
        top.append(kw)
        if len(top) >= want:
            break

    if len(top) < want:
        base = _canon(category)
        safe = [
            f"{brand} {base}",
            f"{brand} schuhe",
            f"{brand} sneaker",
            f"{brand} {base} online",
        ]
        for sv in safe:
            if len(top) >= want:
                break
            norm = " ".join(_normalize_text(sv).split())
            if BLOCK_PREP_RE.search(norm):
                continue
            if any(term_similarity(sv, x) >= 0.9 for x in top):
                continue
            top.append(sv)
    return top

def resolve_inspo(brand: str, brand_url: str, verbose: bool) -> str:
    url = brand_url.strip()
    if not url:
        try:
            url = serp_find_brand_store(brand) or ""
        except Exception:
            url = ""
        if verbose:
            print(f"[SERP] brand url: {url}", file=sys.stderr)
    return fetch_brand_text(url) if url else ""

def print_and_save(ranked: List[Dict], save_csv: str) -> None:
    _print_table(ranked, max_rows=50)
    if save_csv:
        try:
            _save_csv(ranked, save_csv)
            print(f"\nSaved CSV: {save_csv}")
        except Exception as e:
            print(f"\nWARN: failed saving CSV: {e}", file=sys.stderr)

def generate_and_refine_short(brand: str,
                              category: str,
                              topk: List[str],
                              inspo: str) -> Tuple[str, str, str]:
    desc, meta_t, meta_d = generate_with_deepseek_short(
        brand, category, topk, inspo
    )
    try:
        desc, meta_t, meta_d = deepseek_review_text(
            brand, category, topk, desc, meta_t, meta_d
        )
    except Exception:
        pass
    desc = _refine_desc_short(desc)
    meta_t = _refine_meta_title(meta_t, brand)
    meta_d = _refine_meta_desc(meta_d)
    return desc, meta_t, meta_d

def generate_and_refine_long(brand: str,
                             category: str,
                             topk: List[str],
                             inspo: str,
                             lang: str) -> Tuple[str, str, str]:
    body, meta_t, meta_d = generate_with_deepseek_long(
        brand, category, topk, inspo, lang
    )
    # For long mode we keep body as-is after scrubs.
    meta_t = _refine_meta_title(meta_t, brand)
    meta_d = _refine_meta_desc(meta_d)
    return body, meta_t, meta_d

# --------------------------------- CLI --------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brand", required=True)
    ap.add_argument("--category", required=True)
    ap.add_argument("--brand_url", default="",
                    help="Optional: direct URL of brand store.")
    ap.add_argument("--mode", choices=["short", "long"],
                    default="short",
                    help="short: German meta; long: structured page.")
    ap.add_argument("--lang", choices=["de", "en"],
                    default=None,
                    help="Language for content (default depends on mode).")
    ap.add_argument("--top_n", type=int, default=4,
                    help="Use top N in description (default 4).")
    ap.add_argument("--save_csv", type=str, default="",
                    help="Optional path to save CSV.")
    ap.add_argument("--verbose", action="store_true",
                    help="Print pipeline diagnostics.")
    args = ap.parse_args()

    # Default language per mode (can be overridden).
    if args.lang is None:
        args.lang = "en" if args.mode == "long" else "de"

    ranked, base_top = extract_keywords_with_metrics(
        args.brand, args.category, pool_cap=250, verbose=args.verbose
    )

    want = max(1, args.top_n)
    topk = build_topk(args.brand, args.category, ranked,
                      base_top, want, args.verbose)

    inspo = resolve_inspo(args.brand, args.brand_url, args.verbose)
    print_and_save(ranked, args.save_csv)

    try:
        if args.mode == "long":
            body, meta_t, meta_d = generate_and_refine_long(
                args.brand, args.category, topk, inspo, args.lang
            )
        else:
            body, meta_t, meta_d = generate_and_refine_short(
                args.brand, args.category, topk, inspo
            )
    except Exception as e:
        print(f"\nDeepSeek generation skipped: {e}", file=sys.stderr)
        return

    print("\n=== DeepSeek-Verified Top Keywords ===")
    for i, kw in enumerate(topk, 1):
        print(f"{i}. {kw}")

    if args.mode == "long":
        print("\n=== Structured Category Copy ===")
        print(body)
    else:
        print("\n=== SERP-Optimized Description (≤155 Zeichen) ===")
        print(body)

    print("\n=== Suggested Meta Title (≤60) ===")
    print(meta_t)

    print("\n=== Suggested Meta Description (≤160) ===")
    print(meta_d)

if __name__ == "__main__":
    main()
