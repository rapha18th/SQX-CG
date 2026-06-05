"""
utility.py — SmartQx AI processing layer

SDK:    google-genai  (from google import genai)
Models:
  - gemini-3.1-flash-lite          — NLP: intent, language, translation, codegen
  - gemini-robotics-er-1.6-preview — Vision: counting, quality, segmentation

Accounting conventions:
  stock_in  — goods purchased to resell (COGS / inventory asset)
  sale      — revenue from selling goods
  expense   — operating costs (rent, airtime, transport, wages)
  asset     — fixed assets (equipment, furniture)
  loan      — money borrowed or lent

Storage:
  stock_batches  — current inventory (quantity_remaining, price_each, expires_at)
  transactions   — full audit trail (stock_in, sale, expense, asset, loan)
"""

import os
import re
import json
import uuid
import logging
import base64
import traceback
from typing import Optional, Any, Dict, List, Tuple
from datetime import datetime, timedelta, timezone

from google import genai
from google.genai import types as genai_types

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from firebase_admin import firestore

logger = logging.getLogger(__name__)

# ── Gemini clients ─────────────────────────────────────────────────────────────
_GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("gemini_key")
if not _GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY / gemini_key env var not set")

_client = genai.Client(api_key=_GEMINI_API_KEY)

MODEL_NLP    = "gemini-3.1-flash-lite"
MODEL_VISION = "gemini-robotics-er-1.6-preview"

TTS_MAX_CHARS = 500

# ── User currency ──────────────────────────────────────────────────────────────

def get_user_currency(db, mobile: str) -> Optional[str]:
    try:
        norm = mobile if mobile.startswith("+") else f"+{mobile}"
        doc  = db.collection("users").document(norm).get()
        if doc.exists:
            d = doc.to_dict()
            return d.get("currency") or d.get("settings", {}).get("currency")
        return None
    except Exception as e:
        logger.warning(f"get_user_currency: {e}")
        return None


def set_user_currency(db, mobile: str, currency: str) -> None:
    try:
        norm = mobile if mobile.startswith("+") else f"+{mobile}"
        db.collection("users").document(norm).set(
            {"currency": currency.strip().upper()}, merge=True
        )
    except Exception as e:
        logger.warning(f"set_user_currency: {e}")


CURRENCY_PROMPT = (
    "Before we start, what currency do you use?\n"
    "Reply with the symbol or code e.g. *R*, *USD*, *ZWG*, *KES*, *NGN*."
)

# ── Perishable shelf-life (days) ───────────────────────────────────────────────
SHELF_LIFE_DAYS: Dict[str, int] = {
    "tomato": 5, "tomatoes": 5, "spinach": 2, "rape": 2, "covo": 2,
    "kale": 3, "cabbage": 7, "lettuce": 3, "onion": 14, "onions": 14,
    "potato": 14, "potatoes": 14, "carrot": 10, "carrots": 10,
    "pepper": 5, "peppers": 5, "cucumber": 5, "avocado": 3, "mushroom": 3,
    "banana": 3, "bananas": 3, "mango": 4, "mangoes": 4,
    "orange": 7, "oranges": 7, "apple": 10, "apples": 10,
    "pear": 5, "pineapple": 4, "pawpaw": 3, "papaya": 3,
    "guava": 4, "strawberry": 2, "strawberries": 2,
    "egg": 21, "eggs": 21, "milk": 3, "cheese": 7,
    "chicken": 2, "fish": 1, "kapenta": 1, "meat": 2, "beef": 2,
    "bread": 3, "roll": 2, "rolls": 2,
    "herb": 4, "herbs": 4, "coriander": 3, "parsley": 3, "mint": 4,
}


def get_shelf_life(item_name: str) -> Optional[int]:
    key = item_name.lower().strip()
    if key in SHELF_LIFE_DAYS:
        return SHELF_LIFE_DAYS[key]
    for k, v in SHELF_LIFE_DAYS.items():
        if k in key or key in k:
            return v
    return None

# ── Language helpers ───────────────────────────────────────────────────────────

# Tokens that are always English regardless of how they look
_ALWAYS_ENGLISH = {
    # Currency codes and symbols
    "r", "usd", "zwg", "zig", "kes", "ngn", "ghs", "eur", "gbp",
    "mwk", "tzs", "ugx", "zmw", "bwp", "mzn", "zar", "rand", "rands",
    "dollar", "dollars", "euro", "euros", "pound", "pounds",
    "kwacha", "shilling", "pula", "cedi",
    # Common short replies
    "yes", "no", "ok", "skip", "confirm", "cancel", "hi", "hello",
    "hey", "thanks", "thank you",
}

# Minimum text length before we attempt language detection
_MIN_DETECT_LEN = 8


def detect_and_translate_input(text: str) -> Dict[str, str]:
    """
    Detect language and translate to English.
    
    Guards:
    - Very short strings (< 8 chars) → assume English to avoid random detection
    - Known currency codes/symbols → always English, no API call
    - Single word that looks like a currency/code → English
    """
    if not text or not text.strip():
        return {"detected_lang": "English", "english_text": text}

    stripped = text.strip()

    # Guard: currency codes, symbols, and short known tokens
    if stripped.lower() in _ALWAYS_ENGLISH:
        return {"detected_lang": "English", "english_text": stripped}

    # Guard: very short text — too ambiguous for reliable detection
    if len(stripped) < _MIN_DETECT_LEN:
        return {"detected_lang": "English", "english_text": stripped}

    # Guard: looks like a price reply (e.g. "banana: 3.50") — always English
    if re.match(r'^[a-zA-Z\s]+:\s*[\d.]+', stripped):
        return {"detected_lang": "English", "english_text": stripped}

    prompt = (
        'Detect the language of the following text and translate it to English.\n'
        'If the text is already in English, set detected_lang to "English".\n'
        'Return ONLY a JSON object: {"detected_lang": "...", "english_text": "..."}\n'
        'No explanation, no markdown.\n\n'
        f'Text: {stripped}'
    )
    try:
        resp = _client.models.generate_content(
            model=MODEL_NLP, contents=prompt,
            config=genai_types.GenerateContentConfig(temperature=0.05, max_output_tokens=512),
        )
        result = json.loads(_strip_fences(resp.text))
        detected = result.get("detected_lang", "English")
        english  = result.get("english_text", stripped)

        # Sanity: if english_text came back empty or shorter than 1 char, use original
        if not english or len(english.strip()) == 0:
            english = stripped

        return {"detected_lang": detected, "english_text": english}
    except Exception as e:
        logger.warning(f"detect_and_translate_input: {e}")
        return {"detected_lang": "English", "english_text": stripped}


def translate_output(text: str, target_lang: str) -> str:
    """
    Translate bot response to target language.
    Guards:
    - English or very short detected → skip
    - target_lang looks like a currency code → skip (language was misdetected)
    """
    if not text:
        return text

    # Normalise
    lang = (target_lang or "English").strip()

    # Skip if English
    if lang.lower() in ("english", "en", ""):
        return text

    # Guard: if detected_lang looks like a currency code/symbol, it was misdetected
    if lang.upper() in {
        "R", "USD", "ZWG", "ZIG", "KES", "NGN", "GHS", "EUR", "GBP",
        "MWK", "TZS", "UGX", "ZMW", "BWP", "MZN", "ZAR",
        "RAND", "RANDS", "DOLLAR", "DOLLARS", "KWACHA", "SHILLING",
    }:
        logger.info(f"translate_output: skipping — detected_lang='{lang}' is a currency code")
        return text

    # Guard: very short target_lang strings are likely misdetections
    if len(lang) <= 2 and lang not in ("zu", "sn", "nd", "sw", "yo", "ig", "ha",
                                        "fr", "pt", "es", "de", "ar", "zh"):
        logger.info(f"translate_output: skipping — detected_lang='{lang}' too short/ambiguous")
        return text

    try:
        resp = _client.models.generate_content(
            model=MODEL_NLP,
            contents=(
                f"Translate the following text to {lang}.\n"
                "Return ONLY the translated text — no explanation, no quotes.\n\n"
                f"Text: {text}"
            ),
            config=genai_types.GenerateContentConfig(temperature=0.1, max_output_tokens=1024),
        )
        return resp.text.strip()
    except Exception as e:
        logger.warning(f"translate_output: {e}")
        return text


def cap_for_tts(text: str) -> str:
    if len(text) <= TTS_MAX_CHARS:
        return text
    return text[:TTS_MAX_CHARS - 3] + "..."

# ── Intent parsing ─────────────────────────────────────────────────────────────

_INTENT_SYSTEM = """You are a financial transaction parser for a small business WhatsApp ledger.

ACCOUNTING CONVENTIONS — follow strictly:
  stock_in : Vendor BOUGHT goods TO RESELL (inventory purchase / cost of goods).
             Examples: "bought 10 tomatoes", "restocked bananas", "got 5kg oranges from supplier"
             This is NOT an expense — it is an inventory asset.
  sale     : Vendor SOLD goods to a customer for revenue.
  expense  : Operating costs NOT related to inventory.
             Examples: rent, airtime, transport, electricity, wages, packaging.
  asset    : Fixed assets — equipment, furniture, vehicle.
  loan     : Money borrowed or lent.

STRUCTURE — one business event = one transaction document:
  intent           : "create" | "read" | "update" | "delete" | "reset_account"
  transaction_type : "stock_in" | "sale" | "expense" | "asset" | "loan" | "query" | "other"
  details:
    items       : array of {item, quantity, unit, price_per_unit} — for multi-item events
    description : human-readable summary e.g. "10 apples, 5 oranges"
    amount      : total monetary value
    amount_paid : what was actually paid/received (if different from amount)
    currency    : currency code/symbol — leave null if unknown, never default
    category    : sub-category for expenses (rent | transport | airtime | wages | other)
    party       : customer name, supplier name, lender name if mentioned

PRICE INTELLIGENCE — always infer when possible:
- If total AND quantity given → price_per_unit = total / quantity. Always compute it.
- If price_per_unit AND quantity given → amount = price_per_unit * quantity. Always compute it.
- "5 bananas for $1" → amount=1.0, items=[{item:banana, quantity:5, unit:each, price_per_unit:0.20}]
- "bananas $0.20 each, sold 5" → price_per_unit=0.20, quantity=5, amount=1.00
- "sold 5 bananas" with no price → amount=null, price_per_unit=null (do not guess)
- Keywords signalling price_per_unit: "each", "apiece", "per piece", "per unit", "/each", "@"
- Keywords signalling total: "for", "total", "altogether", "in total", "paid"
- If customer paid MORE than total → amount_paid = what they paid, change = amount_paid - amount
- If customer paid LESS than total → amount_paid = what they paid, credit = amount - amount_paid (debt)

CUSTOMER DETECTION:
- Detect customer names from phrases like "John bought", "sold to Mary", "Mai Chisomo took",
  "customer John owes", "Fatima paid"
- Store in details.customer = name
- If they owe money (credit/debt): details.customer_credit = amount owed
- If change is owed back to them: details.customer_change = amount of change

RULES:
- ONE business event = ONE transaction object. Never split a single event into multiple objects.
- For multi-item stock_in or sale, use the items array.
- Multiple SEPARATE events in one message = multiple objects.
- For queries: intent="read", transaction_type="query", details.query=<the question>.
- For reset: intent="reset_account".
- Return ONLY a valid JSON array. No markdown. No explanation.
"""


def generateResponse(text: str, currency: str = "?") -> str:
    cur_note = (
        f"User currency: {currency}. Use it in all amounts."
        if currency and currency not in ("?", "null", "None")
        else "Currency unknown — set details.currency to null."
    )
    # Enforce English for all item/product names in output
    # regardless of the language the user typed in.
    # Translation happens at the display layer, not the storage layer.
    eng_note = (
        "CRITICAL: All item names, product names, and descriptions in the JSON "
        "output MUST be in English. The database language is English. "
        "The user message may be in any language — translate item names to English."
    )
    try:
        resp = _client.models.generate_content(
            model=MODEL_NLP,
            contents=f"{cur_note}\n{eng_note}\n\nMessage: {text}",
            config=genai_types.GenerateContentConfig(
                system_instruction=_INTENT_SYSTEM,
                temperature=0.1,
                max_output_tokens=2048,
            ),
        )
        return resp.text.strip()
    except Exception as e:
        logger.error(f"generateResponse: {e}")
        return "[]"


def parse_multiple_transactions(llm_response: str) -> List[Dict]:
    if not llm_response:
        return []
    try:
        raw = _strip_fences(llm_response.strip())
        result = json.loads(raw)
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            return [result]
        return []
    except Exception as e:
        logger.warning(f"parse_multiple_transactions: {e}")
        return []

# ── Codegen (replaces PandasAI) ────────────────────────────────────────────────

_CODEGEN_SYSTEM = """You are a Python/pandas analyst for a small business ledger.
Generate Python code to answer a question using provided DataFrames.

SCHEMA NOTES (handle both old and new records):
- Old records: flat details with direct 'item', 'quantity', 'amount' columns.
- New records: 'items' column contains a list of dicts [{item, quantity, unit, price_per_unit}],
  'description' contains human-readable summary, 'amount' is the total.
- Always handle both: if 'items' column exists and contains lists, explode it.
- For stock/inventory: also check 'stock_batches' DataFrame (quantity_remaining, price_each).

STRICT RULES:
1. Code MUST end with: result = {"type": "...", "value": ...}
   Types: "dataframe" | "string" | "number" | "plot"
2. For plots: ALWAYS filter NaN before plotting. Use .dropna(). 
   plt.savefig('/home/user/app/exports/charts/temp_chart.png', dpi=100, bbox_inches='tight')
   result = {"type": "plot", "value": "/home/user/app/exports/charts/temp_chart.png"}
3. Return ONLY raw Python. No markdown. No explanation.
4. pd, plt, np already imported.
5. Treat 'stock_in' transactions as inventory purchases (not expenses).
6. Format currency to 2 decimal places.
7. For inventory queries: combine stock_in from transactions + stock_batches.
8. Never output raw Python objects — convert lists/dicts to strings.
9. customers DataFrame columns: name, total_purchases, outstanding_credit,
   outstanding_change, visit_count, currency.
   outstanding_credit = money they owe the vendor.
   outstanding_change = change vendor still owes them.
10. For "sales today" queries: filter transactions where type='sale' and
    timestamp >= today 00:00 UTC. Show description + amount. Handle both
    old schema (item/quantity/amount) and new (description/items/amount).
11. Before any multiplication, convert numeric columns with pd.to_numeric(errors='coerce').fillna(0).
12. Before grouping product names, lowercase, strip whitespace, and singularise obvious plurals such as bananas->banana, oranges->orange, apples->apple, mangoes->mango.
"""


def _build_df_context(dfs: List[pd.DataFrame], names: List[str]) -> str:
    lines = ["Available DataFrames:"]
    for name, df in zip(names, dfs):
        if not df.empty:
            cols = ", ".join(df.columns.tolist())
            lines.append(f"  * {name}: columns = [{cols}], rows = {len(df)}")
    today = datetime.now(timezone.utc)
    lines += [
        f"\nToday: {today.strftime('%Y-%m-%d')} (UTC)",
        f"Yesterday: {(today - timedelta(days=1)).strftime('%Y-%m-%d')}",
        f"Week started: {(today - timedelta(days=today.weekday())).strftime('%Y-%m-%d')}",
    ]
    return "\n".join(lines)


def _execute_generated_code(code: str, dfs: List[pd.DataFrame],
                             names: List[str]) -> Any:
    os.makedirs('/home/user/app/exports/charts', exist_ok=True)
    namespace = {"pd": pd, "plt": plt, "np": np, "os": os, "json": json}
    for name, df in zip(names, dfs):
        namespace[name] = df
    namespace["dfs"] = dfs
    exec(compile(code, "<codegen>", "exec"), namespace)  # noqa: S102
    return namespace.get("result", {"type": "string", "value": "No result."})


def run_data_query(question: str, dfs: List[pd.DataFrame],
                   names: List[str], currency: str = "?") -> Any:
    df_context = _build_df_context(dfs, names)
    cur_note   = f"Currency: {currency}." if currency and currency not in ("?", "null") else ""
    plot_kws   = ["plot", "chart", "graph", "bar", "pie", "line",
                  "show", "diagram", "visuali", "histogram"]
    wants_plot = any(k in question.lower() for k in plot_kws)

    os.makedirs("/home/user/app/exports/charts", exist_ok=True)

    if wants_plot:
        mode = (
            "MANDATORY: Generate a matplotlib chart. Do NOT return a dataframe.\n"
            "Steps:\n"
            "  1. Handle both old and new schema:\n"
            "     - New: 'items' column has lists [{item,quantity}], 'amount' is total\n"
            "     - Old: flat 'item', 'quantity', 'amount' columns\n"
            "     Check: if 'items' in df.columns and df['items'].dropna().apply(lambda x: isinstance(x, list)).any():\n"
            "       explode and normalise before aggregating\n"
            "  2. Filter NaN: df = df.dropna(subset=['amount']) before plotting.\n"
            "  3. Aggregate with groupby().sum() or .count().\n"
            "  4. If result df is empty after filtering, create a text result instead.\n"
            "  5. Create chart with plt, add title and axis labels.\n"
            "  6. plt.tight_layout()\n"
            "  7. plt.savefig('/home/user/app/exports/charts/temp_chart.png', "
            "dpi=100, bbox_inches='tight')\n"
            "  8. plt.close()\n"
            "  9. result = {'type': 'plot', "
            "'value': '/home/user/app/exports/charts/temp_chart.png'}\n"
        )
    else:
        mode = (
            "Return a clean DataFrame (type='dataframe') or string (type='string').\n"
            "If any column contains lists or dicts, expand them into readable rows.\n"
            "Do NOT include raw Python objects in the output.\n"
        )

    prompt = (
        f"{df_context}\n{cur_note}\n\n"
        f"{mode}\n"
        "RULES:\n"
        "1. Use timezone-aware Timestamps for date comparisons.\n"
        "2. Code MUST end with a result dict.\n"
        "3. Always filter NaN values before aggregating.\n"
        "4. Format amounts to 2 decimal places.\n"
        "5. Inventory = stock_in transactions + stock_batches combined.\n"
        f"\nQuestion: {question}"
    )

    try:
        resp = _client.models.generate_content(
            model=MODEL_NLP,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=_CODEGEN_SYSTEM,
                temperature=0.1,
                max_output_tokens=2048,
            ),
        )
        code = _strip_fences(resp.text.strip())
        logger.info(f"Codegen:\n{code}")
        result  = _execute_generated_code(code, dfs, names)
        insight = _synthesize_insight(question, result, currency)
        if isinstance(result, dict) and insight:
            result["insight"] = insight
        return result
    except Exception as e:
        logger.error(f"run_data_query: {e}\n{traceback.format_exc()}")
        return {"type": "string", "value": f"Sorry, I couldn't compute that: {e}"}


def _synthesize_insight(question: str, result: Any, currency: str = "?") -> Optional[str]:
    try:
        if not isinstance(result, dict):
            return None
        rtype = result.get("type")
        rval  = result.get("value")
        if rtype == "plot":
            summary = "A chart was generated."
        elif rtype == "dataframe" and isinstance(rval, pd.DataFrame):
            summary = rval.head(5).to_string(index=False)
        elif rtype in ("string", "number"):
            summary = str(rval)
        else:
            return None

        cur_note = f"Currency: {currency}." if currency and currency not in ("?", "null") else ""
        resp = _client.models.generate_content(
            model=MODEL_NLP,
            contents=(
                f"You are a practical business coach for a street vendor in Africa. "
                f"{cur_note} The vendor asked: '{question}'. "
                f"Here is the data result:\n{summary}\n\n"
                "CRITICAL GROUNDING RULE: ONLY mention items, amounts, and dates that appear in the data result above. Never invent products such as mangoes unless they are explicitly shown.\n"
                "Write exactly 2 sentences — no more, no less:\n"
                "1. State one SPECIFIC finding from the data (name actual items, amounts, "
                "   or dates — never speak in generalities like 'some products').\n"
                "2. Give one concrete action they can do TODAY or THIS WEEK to improve.\n"
                "Tone: direct, warm, like a trusted market friend. "
                "Plain English. No jargon. No emojis. No preamble. Max 55 words total. "
                "Return ONLY the 2 sentences."
            ),
            config=genai_types.GenerateContentConfig(temperature=0.2, max_output_tokens=80),
        )
        return resp.text.strip()
    except Exception as e:
        logger.warning(f"_synthesize_insight: {e}")
        return None

# ── Vision pipeline ────────────────────────────────────────────────────────────

_VISION_INVENTORY_PROMPT = """You are an AI inventory assistant for a street vendor.

Analyse this image. For every distinct product visible:
1. Count individually — never use collective nouns (5 bananas NOT 1 bunch).
2. Assess visual quality honestly.
3. Suggest a discount percentage only if quality warrants it.

Return ONLY this JSON — no markdown, no explanation:
{
  "items": [
    {
      "name": "item name (singular, lowercase)",
      "quantity": <integer>,
      "unit": "each | kg | bag | box | crate | other",
      "quality": "fresh | good | selling | discount | urgent_move | discard",
      "quality_notes": "brief observation",
      "suggested_discount_pct": <0|10|20|30|50>
    }
  ],
  "total_items_counted": <integer>,
  "image_quality": "good | poor | partial",
  "confidence": "high | medium | low",
  "scene_description": "one-line description"
}

Rules:
- Count every visible item individually, even if partially obscured.
- Do NOT estimate or suggest prices — that is the vendor's job.
- Do NOT use 'bunch' as a unit — count individual items.
- quality 'discount': minor damage but sellable with price cut.
- quality 'urgent_move': must sell today or tomorrow.
- suggested_discount_pct=0 for fresh/good.
- Return ONLY the JSON.
- All item names MUST be in English regardless of image language.
"""

_VISION_SALE_PROMPT = """You are an AI assistant helping a street vendor log a sale.

Identify every distinct item type visible and its quantity. Use the caption for context.

Caption: {caption}

Return EXACTLY this format — one ITEM line per product, then TOTAL:

ITEM: [item name] | QTY: [number] | UNIT: each
ITEM: [item name] | QTY: [number] | UNIT: each
TOTAL: [amount with currency symbol, or "unknown"] | PAID: [amount paid, or "unknown"]

Example:
ITEM: banana | QTY: 3 | UNIT: each
ITEM: orange | QTY: 2 | UNIT: each
TOTAL: R45 | PAID: R50

Only include items clearly visible or mentioned in caption.
Return ONLY the structured lines above — no explanation.
All item names MUST be in English."""


def process_image_and_generate_query(image_bytes: bytes,
                                     caption: Optional[str] = None,
                                     mode: str = "auto") -> str:
    if not image_bytes:
        return "Error: No image data received."

    mime_type  = "image/png" if image_bytes[:8] == b'\x89PNG\r\n\x1a\n' else "image/jpeg"
    image_part = genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

    if mode == "auto":
        sale_kws  = ["sold", "sale", "customer", "paid", "selling", "sell"]
        stock_kws = ["count", "how many", "stock", "inventory", "items",
                     "quantity", "stall", "all", "everything", "list", "restock"]
        cap_lower = (caption or "").lower()
        if any(k in cap_lower for k in sale_kws):
            mode = "sale"
        elif not caption or any(k in cap_lower for k in stock_kws):
            mode = "stock_in"
        else:
            mode = "stock_in"

    try:
        if mode == "stock_in":
            logger.info("Vision: stock_in mode — ER 1.6")
            inv_prompt = _VISION_INVENTORY_PROMPT
            if caption and caption.strip():
                inv_prompt = (
                    f"Vendor note: {caption.strip()}\n"
                    "Use this as additional context. "
                    "Return all item names in English regardless of caption language.\n\n"
                ) + _VISION_INVENTORY_PROMPT
            resp = _client.models.generate_content(
                model=MODEL_VISION,
                contents=[image_part, inv_prompt],
                config=genai_types.GenerateContentConfig(
                    temperature=0.1, max_output_tokens=2048,
                    thinking_config=genai_types.ThinkingConfig(thinking_level="low"),
                ),
            )
            raw = _strip_fences(resp.text.strip())
            logger.info(f"Vision stock_in raw length: {len(raw)}")
            try:
                data = json.loads(raw)
                return "INVENTORY_JSON:" + json.dumps(data)
            except json.JSONDecodeError:
                logger.warning("Vision: ER 1.6 returned non-JSON, passing through")
                return raw
        else:
            logger.info("Vision: sale mode — ER 1.6")
            prompt = _VISION_SALE_PROMPT.format(caption=caption or "")
            resp = _client.models.generate_content(
                model=MODEL_VISION,
                contents=[image_part, prompt],
                config=genai_types.GenerateContentConfig(
                    temperature=0.2, max_output_tokens=512,
                    thinking_config=genai_types.ThinkingConfig(thinking_level="low"),
                ),
            )
            raw = resp.text.strip()
            logger.info(f"Vision sale raw: {raw}")
            return _vision_sale_to_text(raw)

    except Exception as e:
        logger.error(f"process_image_and_generate_query: {e}", exc_info=True)
        return f"Error: Could not analyse the image. {e}"


def _vision_sale_to_text(raw: str) -> str:
    lines = [l.strip() for l in raw.strip().splitlines() if l.strip()]
    items, total, paid = [], "", ""
    for line in lines:
        if line.upper().startswith("ITEM:"):
            parts = {p.split(":")[0].strip().upper(): p.split(":", 1)[1].strip()
                     for p in line.split("|") if ":" in p}
            name = parts.get("ITEM", "").strip()
            qty  = parts.get("QTY", "").strip()
            unit = parts.get("UNIT", "each").strip()
            if name and qty:
                items.append(f"{qty} {normalise_item_name(name)} {unit}")
        elif line.upper().startswith("TOTAL:"):
            parts = {p.split(":")[0].strip().upper(): p.split(":", 1)[1].strip()
                     for p in line.split("|") if ":" in p}
            t = parts.get("TOTAL", "unknown")
            p = parts.get("PAID",  "unknown")
            if t.lower() not in ("unknown", ""):
                total = t
            if p.lower() not in ("unknown", ""):
                paid = p
    if not items:
        return raw
    desc = "Sold " + ", ".join(items)
    if total:
        desc += f" for {total} total"
    if paid:
        desc += f", customer paid {paid}"
    logger.info(f"Vision sale → text: {desc}")
    return desc


def parse_vision_sale_transactions(vision_text: str,
                                   currency: str = "?") -> List[Dict]:
    """Parse structured vision sale text into ONE transaction document."""
    text = vision_text.strip()
    if not text.startswith("Sold "):
        return []

    body         = text[5:]
    total_amount = None
    paid_amount  = None

    for_m  = re.search(r"for\s+([^\s,]+)\s+total", body, re.IGNORECASE)
    paid_m = re.search(r"customer\s+paid\s+([^\s,]+)", body, re.IGNORECASE)
    if for_m:
        try:
            total_amount = float(re.sub(r"[^0-9.]", "", for_m.group(1)))
        except ValueError:
            pass
    if paid_m:
        try:
            paid_amount = float(re.sub(r"[^0-9.]", "", paid_m.group(1)))
        except ValueError:
            pass

    items_text = re.sub(r"\s+for\s+[^\s,]+\s+total.*$", "", body,
                        flags=re.IGNORECASE).strip()
    item_parts = [p.strip().rstrip(",") for p in re.split(r",\s*", items_text)
                  if p.strip()]
    items = []
    for part in item_parts:
        m = re.match(
            r"^(\d+(?:\.\d+)?)\s+(.+?)(?:\s+(each|kg|g|bag|box|crate))?$",
            part, re.IGNORECASE
        )
        if m:
            items.append({
                "item":     normalise_item_name(m.group(2)),
                "quantity": float(m.group(1)),
                "unit":     (m.group(3) or "each").lower(),
            })

    if not items:
        return []

    cur = currency if currency and currency not in ("?", "null", "None") else None
    description = ", ".join(f"{it['quantity']:.0f} {it['item']}" for it in items)
    details: Dict[str, Any] = {
        "items":       items,
        "description": description,
        "amount":      total_amount,
        "currency":    cur,
    }
    if paid_amount is not None:
        details["amount_paid"] = paid_amount

    return [{"intent": "create", "transaction_type": "sale", "details": details}]


def parse_inventory_json(raw: str) -> Optional[Dict]:
    if raw.startswith("INVENTORY_JSON:"):
        try:
            return json.loads(raw[len("INVENTORY_JSON:"):])
        except Exception:
            return None
    return None


def format_inventory_message(data: Dict) -> Tuple[str, List]:
    items      = data.get("items", [])
    scene      = data.get("scene_description", "")
    confidence = data.get("confidence", "medium")
    total      = data.get("total_items_counted", 0)

    if not items:
        return "I couldn't identify any items. Please try a clearer photo.", []

    lines = [f"\U0001f4e6 *Inventory Count* ({confidence} confidence)"]
    if scene:
        lines.append(f"_{scene}_\n")

    discount_items = []
    for item in items:
        name    = item.get("name", "Unknown")
        qty     = item.get("quantity", 0)
        unit    = item.get("unit", "each")
        quality = item.get("quality", "good")
        notes   = item.get("quality_notes", "")
        disc    = item.get("suggested_discount_pct", 0)

        icon = {
            "fresh": "\U0001f7e2", "good": "\U0001f7e2",
            "selling": "\U0001f7e1", "discount": "\U0001f7e0",
            "urgent_move": "\U0001f534", "discard": "\u26ab",
        }.get(quality, "\U0001f7e1")

        line = f"{icon} {name}: *{qty}* {unit}"
        if quality in ("discount", "urgent_move") and disc > 0:
            line += f" \u26a0\ufe0f {disc}% off suggested"
        lines.append(line)
        if notes:
            lines.append(f"   _{notes}_")

        if quality in ("discount", "urgent_move") and disc > 0:
            discount_items.append({
                "name": name, "discount_pct": disc,
                "quality": quality, "quantity": qty,
            })

    lines.append(f"\n*Total: {total} items*")
    if confidence == "low":
        lines.append("\u26a0\ufe0f Low confidence — please verify counts.")

    return "\n".join(lines), discount_items


def _lookup_item_price(db, mobile: str, name: str) -> Optional[float]:
    try:
        batches = db.collection("users").document(mobile) \
                    .collection("stock_batches") \
                    .where("name", "==", name).get()
        prices = [d.to_dict().get("price_each") for d in batches
                  if d.to_dict().get("price_each") is not None]
        if prices:
            return float(prices[-1])
        txns = db.collection("users").document(mobile) \
                  .collection("transactions") \
                  .where("details.item", "==", name).get()
        for txn in txns:
            d = txn.to_dict().get("details", {})
            amt = d.get("amount") or d.get("price")
            qty = d.get("quantity", 1)
            if amt and qty:
                try:
                    return round(float(amt) / float(qty), 2)
                except Exception:
                    pass
        return None
    except Exception as e:
        logger.warning(f"_lookup_item_price {name}: {e}")
        return None


def confirm_stock_in(db, mobile: str, inventory_data: Dict,
                     currency: str = "?") -> str:
    items = inventory_data.get("items", [])
    if not items:
        return "No items to save."

    batch_id = str(uuid.uuid4())[:8]
    now      = datetime.now(timezone.utc)
    saved, perishable_alerts, needs_price = [], [], []

    stock_items = []  # for the transactions audit trail
    for item in items:
        name    = normalise_item_name(item.get("name", "unknown"))
        qty     = item.get("quantity", 0)
        unit    = item.get("unit", "each")
        quality = item.get("quality", "good")

        shelf_days = get_shelf_life(name)
        expires_at = (now + timedelta(days=shelf_days)).isoformat() if shelf_days else None
        existing_price = _lookup_item_price(db, mobile, name)

        # Write to stock_batches (live inventory)
        db.collection("users").document(mobile).collection("stock_batches").add({
            "batch_id": batch_id, "name": name,
            "quantity": qty, "quantity_remaining": qty,
            "unit": unit, "price_each": existing_price,
            "quality": quality, "stocked_at": now.isoformat(),
            "expires_at": expires_at, "mobile": mobile,
        })

        stock_items.append({"item": name, "quantity": qty, "unit": unit,
                            "price_per_unit": existing_price})
        saved.append(f"{qty} {name}")
        if shelf_days and shelf_days <= 3:
            perishable_alerts.append(f"\u26a0\ufe0f {name} ({shelf_days}d shelf life)")
        if existing_price is None:
            needs_price.append((name, unit))

    # Write ONE stock_in transaction to audit trail
    description = ", ".join(saved)
    cur = currency if currency and currency not in ("?", "null") else None
    db.collection("users").document(mobile).collection("transactions").add({
        "type":        "stock_in",
        "transaction_type": "stock_in",
        "details": {
            "items":       stock_items,
            "description": description,
            "currency":    cur,
            "batch_id":    batch_id,
        },
        "settled":    True,
        "created_at": firestore.SERVER_TIMESTAMP,
        "mobile":     mobile,
    })

    lines = [f"\u2705 Stock saved: {description}"]
    if perishable_alerts:
        lines.append("\n\U0001f550 *Perishable items \u2014 I'll remind you:*")
        lines.extend(perishable_alerts)
    if needs_price:
        cur_sym = currency if currency and currency not in ("?", "null") else ""
        lines.append("\n\U0001f4b0 *What are your selling prices?*")
        lines.append("Reply like this (one per line):")
        for name, unit in needs_price:
            lines.append(f"  {name}: {cur_sym}[price] per {unit}")
        lines.append("\nOr reply *skip* to set prices later.")

    return "\n".join(lines)


def apply_price_override(db, mobile: str, item_name: str,
                         original_price: float, discount_pct: int) -> float:
    new_price  = round(original_price * (1 - discount_pct / 100), 2)
    expires_at = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()
    db.collection("users").document(mobile) \
      .collection("price_overrides").document(item_name.lower()).set({
          "item_name": item_name.lower(), "original_price": original_price,
          "discount_pct": discount_pct, "new_price": new_price,
          "expires_at": expires_at, "created_at": firestore.SERVER_TIMESTAMP,
      })
    return new_price


def get_active_price_overrides(db, mobile: str) -> Dict[str, float]:
    now = datetime.now(timezone.utc).isoformat()
    overrides = {}
    try:
        docs = db.collection("users").document(mobile) \
                  .collection("price_overrides").get()
        for doc in docs:
            d = doc.to_dict()
            if d.get("expires_at", "") > now:
                overrides[d["item_name"]] = d["new_price"]
    except Exception as e:
        logger.warning(f"get_active_price_overrides: {e}")
    return overrides


def check_expiry_nudge(db, mobile: str) -> Optional[str]:
    try:
        now       = datetime.now(timezone.utc)
        threshold = (now + timedelta(hours=36)).isoformat()
        today_key = now.strftime("%Y-%m-%d")

        all_docs = db.collection("users").document(mobile) \
                     .collection("stock_batches").get()
        batches  = [doc for doc in all_docs
                    if (isinstance(doc.to_dict().get("expires_at"), str)
                        and doc.to_dict().get("expires_at", "9999") <= threshold
                        and doc.to_dict().get("quantity_remaining", 0) > 0)]

        nudges = []
        for doc in batches:
            d          = doc.to_dict()
            item_name  = d.get("name", "item")
            qty        = d.get("quantity_remaining", 0)
            expires_at = d.get("expires_at", "")
            price      = d.get("price_each")

            nudge_key = f"nudge_{item_name}_{today_key}"
            nudge_ref = db.collection("users").document(mobile) \
                          .collection("nudge_log").document(nudge_key)
            if nudge_ref.get().exists:
                continue

            try:
                exp_dt = datetime.fromisoformat(expires_at)
                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                hours_left = (exp_dt - now).total_seconds() / 3600
            except Exception:
                hours_left = 24

            if hours_left <= 12:
                urgency = "\U0001f534 *expires TODAY*"
                disc    = 50
            elif hours_left <= 24:
                urgency = "\U0001f7e0 *expires tomorrow*"
                disc    = 30
            else:
                urgency = "\U0001f7e1 *expires in 2 days*"
                disc    = 20

            price_str = ""
            if price:
                discounted = round(float(price) * (1 - disc / 100), 2)
                currency = get_user_currency(db, mobile) or ""
                price_str  = f" \u2014 suggest {currency}{discounted:.2f} ({disc}% off)"

            nudges.append(f"• {qty} {normalise_item_name(item_name)} {urgency}{price_str}")
            nudge_ref.set({"nudged_at": firestore.SERVER_TIMESTAMP})

        if not nudges:
            return None
        lines = ["\u26a0\ufe0f *Stock alert before we continue:*"]
        lines.extend(nudges)
        lines.append("Reply *'move [item]'* to mark as on sale, or continue.")
        return "\n".join(lines)
    except Exception as e:
        logger.warning(f"check_expiry_nudge: {e}")
        return None


def reduce_stock_quantity(db, mobile: str, item_name: str, qty_sold: int) -> None:
    try:
        all_batches = db.collection("users").document(mobile) \
                        .collection("stock_batches") \
                        .where("name", "==", normalise_item_name(item_name)).get()
        batches = sorted(
            [d for d in all_batches if d.to_dict().get("quantity_remaining", 0) > 0],
            key=lambda d: d.to_dict().get("stocked_at", "")
        )
        remaining = qty_sold
        for doc in batches:
            if remaining <= 0:
                break
            current = doc.to_dict().get("quantity_remaining", 0)
            deduct  = min(current, remaining)
            doc.reference.update({"quantity_remaining": current - deduct})
            remaining -= deduct
    except Exception as e:
        logger.warning(f"reduce_stock_quantity {item_name}: {e}")

# ── Firestore helpers ──────────────────────────────────────────────────────────

def persist_temporary_transaction(transactions: List[Dict], mobile: str) -> bool:
    try:
        from firebase_admin import firestore as fs
        db = fs.client()
        db.collection("users").document(mobile) \
          .collection("temp_transactions").document("pending").set({
              "transactions": transactions,
              "created_at":   fs.SERVER_TIMESTAMP,
          })
        logger.info(f"Persisted {len(transactions)} temp transaction(s) for {mobile}")
        return True
    except Exception as e:
        logger.error(f"persist_temporary_transaction: {e}", exc_info=True)
        return False


def persist_pending_image(mobile: str, image_bytes: bytes,
                          caption: Optional[str], db) -> bool:
    try:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        db.collection("users").document(mobile) \
          .collection("temp_image").document("pending").set({
              "image_b64": b64, "caption": caption or "",
              "created_at": firestore.SERVER_TIMESTAMP,
          })
        return True
    except Exception as e:
        logger.error(f"persist_pending_image: {e}", exc_info=True)
        return False


def retrieve_pending_image(mobile: str, db) -> Tuple[Optional[bytes], Optional[str]]:
    try:
        ref = db.collection("users").document(mobile) \
                .collection("temp_image").document("pending")
        doc = ref.get()
        if not doc.exists:
            return None, None
        d = doc.to_dict()
        image_bytes = base64.b64decode(d.get("image_b64", ""))
        caption     = d.get("caption") or None
        ref.delete()
        return image_bytes, caption
    except Exception as e:
        logger.error(f"retrieve_pending_image: {e}", exc_info=True)
        return None, None


def process_intent(transactions: List[Dict], mobile: str,
                   force_settled: bool = False) -> Any:
    try:
        from firebase_admin import firestore as fs
        db = fs.client()
        results = []

        for txn in transactions:
            intent   = txn.get("intent", "").lower()
            txn_type = txn.get("transaction_type", "").lower()
            details  = txn.get("details", {})

            if intent == "reset_account":
                _reset_account(db, mobile)
                results.append(("PLAIN", "Account reset successfully."))
                continue

            if intent == "create":
                result = _create_transaction(db, mobile, txn_type, details, force_settled)
                results.append(result)

                if txn_type == "sale":
                    items_list = details.get("items", [])
                    if items_list:
                        for it in items_list:
                            iname = it.get("item", it.get("name", ""))
                            iqty  = int(it.get("quantity", 1))
                            if iname:
                                reduce_stock_quantity(db, mobile, iname, iqty)
                    else:
                        iname = details.get("item", "")
                        iqty  = int(details.get("quantity", 1))
                        if iname:
                            reduce_stock_quantity(db, mobile, iname, iqty)

                if txn_type == "stock_in":
                    items_list = details.get("items", [])
                    for it in items_list:
                        iname = it.get("item", it.get("name", ""))
                        iqty  = int(it.get("quantity", 1))
                        iunit = it.get("unit", "each")
                        if iname:
                            iname = normalise_item_name(iname)
                            shelf = get_shelf_life(iname)
                            now   = datetime.now(timezone.utc)
                            db.collection("users").document(mobile) \
                              .collection("stock_batches").add({
                                  "name": iname.lower(), "quantity": iqty,
                                  "quantity_remaining": iqty, "unit": iunit,
                                  "price_each": it.get("price_per_unit"),
                                  "quality": "fresh", "stocked_at": now.isoformat(),
                                  "expires_at": (now + timedelta(days=shelf)).isoformat() if shelf else None,
                                  "mobile": mobile,
                              })

            elif intent == "read":
                # Flag customer-related queries so codegen uses customers df
                query_text = details.get("query", "").lower()
                customer_kws = ["customer", "top customer", "who owes", "credit",
                                "owe me", "change owe", "best customer", "loyal"]
                if any(kw in query_text for kw in customer_kws):
                    details["include_customers"] = True
                read_result = _read_transactions(db, mobile, details)
                results.append(("READ", read_result))

            elif intent == "update":
                results.append(("PLAIN", _update_transaction(db, mobile, details)))

            elif intent == "delete":
                results.append(("PLAIN", _delete_transaction(db, mobile, details)))

            else:
                results.append(("PLAIN", f"Unrecognised intent: {intent}"))

        # Route results
        for r in results:
            if isinstance(r, tuple) and r[0] == "READ":
                read_val = r[1]
                if isinstance(read_val, tuple) and len(read_val) == 2:
                    return read_val  # (plot_path, insight)
                return read_val

        # TX_CONFIRMED results
        main_msgs, tx_ids = [], []
        for r in results:
            if isinstance(r, tuple) and r[0] == "TX_CONFIRMED":
                main_msgs.append(r[1])
                tx_ids.append(r[2])
            elif isinstance(r, tuple) and r[0] == "PLAIN":
                main_msgs.append(r[1])
            else:
                main_msgs.append(str(r))

        combined = "\n\n".join(main_msgs) if main_msgs else "Done."
        if tx_ids:
            return ("TX_IDS", combined, tx_ids)
        return combined

    except Exception as e:
        logger.error(f"process_intent: {e}", exc_info=True)
        return "Sorry, something went wrong processing your transaction."


def _infer_prices(details: Dict) -> Dict:
    """
    Infer missing price_per_unit or amount from available data.
    Runs at write time — never writes null prices when they can be computed.
    """
    items = details.get("items", [])
    amount = details.get("amount")

    def to_float(v):
        try:
            return float(v) if v is not None else None
        except (ValueError, TypeError):
            return None

    total = to_float(amount)

    if items:
        # Per-item inference
        for it in items:
            if it.get("item") or it.get("name"):
                canonical = normalise_item_name(it.get("item") or it.get("name"))
                it["item"] = canonical
                it.pop("name", None)
            qty = to_float(it.get("quantity"))
            ppu = to_float(it.get("price_per_unit") or it.get("price_each"))
            itm_amt = to_float(it.get("amount"))

            if qty and qty > 0:
                if ppu and not itm_amt:
                    it["amount"] = round(ppu * qty, 2)
                elif itm_amt and not ppu:
                    it["price_per_unit"] = round(itm_amt / qty, 2)
                elif total and not ppu and len(items) == 1:
                    # Single item — infer from total
                    it["price_per_unit"] = round(total / qty, 2)
                    it["amount"] = total

        # Infer overall amount from items if missing
        if not total:
            computed = sum(
                to_float(it.get("amount")) or 0
                for it in items
                if to_float(it.get("amount"))
            )
            if computed > 0:
                details["amount"] = round(computed, 2)

    else:
        # Single-item flat structure
        qty = to_float(details.get("quantity"))
        ppu = to_float(details.get("price_per_unit") or details.get("price_each"))

        if qty and qty > 0:
            if ppu and not total:
                details["amount"] = round(ppu * qty, 2)
            elif total and not ppu:
                details["price_per_unit"] = round(total / qty, 2)

    return details


def _create_transaction(db, mobile: str, txn_type: str,
                        details: Dict, force_settled: bool) -> Tuple:
    # Infer missing prices before writing
    details = _infer_prices(details)

    collection = db.collection("users").document(mobile).collection("transactions")

    # Apply price override for sales
    if txn_type == "sale":
        try:
            overrides = get_active_price_overrides(db, mobile)
            items_list = details.get("items", [])
            if items_list and overrides:
                for it in items_list:
                    iname = it.get("item", "").lower()
                    if iname in overrides and it.get("quantity"):
                        it["amount"] = round(overrides[iname] * float(it["quantity"]), 2)
                        details["price_override_applied"] = True
        except Exception:
            pass

    doc = {
        "type":       txn_type,
        "transaction_type": txn_type,
        "details":    details,
        "settled":    force_settled,
        "created_at": firestore.SERVER_TIMESTAMP,
        "mobile":     mobile,
    }
    ref    = collection.add(doc)
    txn_id = ref[1].id

    # Upsert customer record if customer was detected
    customer = details.get("customer", "")
    if customer and txn_type == "sale":
        try:
            amount_val   = float(details.get("amount") or 0)
            credit_val   = float(details.get("customer_credit") or 0)
            change_val   = float(details.get("customer_change") or 0)
            currency_val = details.get("currency", "")
            _upsert_customer(db, mobile, customer,
                             sale_amount=amount_val,
                             credit=credit_val,
                             change=change_val,
                             currency=currency_val)
        except Exception as e:
            logger.warning(f"Customer upsert failed: {e}")

    # Build summary
    items_list  = details.get("items", [])
    description = details.get("description", "")
    amount      = details.get("amount") or details.get("total")
    currency    = details.get("currency") or ""
    if not description and items_list:
        description = ", ".join(
            f"{it.get('quantity','')} {it.get('item', it.get('name',''))}"
            for it in items_list
        )

    amount_str = f"{currency}{amount:.2f}" if isinstance(amount, float) else (
                 f"{currency}{amount}" if amount else "")
    status = "settled" if force_settled else "pending"
    override = " *(discounted)*" if details.get("price_override_applied") else ""
    summary = f"\u2705 {txn_type.title()}: {description} \u2014 {amount_str}{override} ({status})"

    return ("TX_CONFIRMED", summary, txn_id)


def _upsert_customer(db, mobile: str, customer_name: str,
                     sale_amount: float = 0,
                     credit: float = 0,
                     change: float = 0,
                     currency: str = "") -> None:
    """
    Upsert a customer record.
    Tracks: total purchases, outstanding credit (money they owe),
    outstanding change (money vendor owes them), visit count.
    """
    if not customer_name or customer_name.strip() == "":
        return
    try:
        name_key = customer_name.strip().lower().replace(" ", "_")
        ref = db.collection("users").document(mobile)                 .collection("customers").document(name_key)
        doc = ref.get()

        if doc.exists:
            existing = doc.to_dict()
            ref.update({
                "name":               customer_name.strip(),
                "total_purchases":    existing.get("total_purchases", 0) + sale_amount,
                "outstanding_credit": round(existing.get("outstanding_credit", 0) + credit, 2),
                "outstanding_change": round(existing.get("outstanding_change", 0) + change, 2),
                "visit_count":        existing.get("visit_count", 0) + (1 if sale_amount > 0 else 0),
                "last_seen":          firestore.SERVER_TIMESTAMP,
                "currency":           currency or existing.get("currency", ""),
            })
        else:
            ref.set({
                "name":               customer_name.strip(),
                "name_key":           name_key,
                "total_purchases":    sale_amount,
                "outstanding_credit": round(credit, 2),
                "outstanding_change": round(change, 2),
                "visit_count":        1 if sale_amount > 0 else 0,
                "first_seen":         firestore.SERVER_TIMESTAMP,
                "last_seen":          firestore.SERVER_TIMESTAMP,
                "currency":           currency,
            })
        logger.info(f"Customer upserted: {customer_name} for {mobile}")
    except Exception as e:
        logger.warning(f"_upsert_customer failed: {e}")


def _get_customers(db, mobile: str) -> List[Dict]:
    """Return all customers sorted by total_purchases descending."""
    try:
        docs = db.collection("users").document(mobile)                   .collection("customers").get()
        customers = [d.to_dict() for d in docs]
        return sorted(customers, key=lambda x: x.get("total_purchases", 0), reverse=True)
    except Exception as e:
        logger.warning(f"_get_customers failed: {e}")
        return []



def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return default
        return float(value)
    except (ValueError, TypeError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(round(_safe_float(value, default)))
    except Exception:
        return default


def _sales_line_items_from_df(txn_df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts old and new transaction schemas into clean sale line items.
    Output columns: timestamp, item, quantity, price_per_unit, total_sales, currency, settled.
    """
    if txn_df.empty:
        return pd.DataFrame(columns=["timestamp", "item", "quantity", "price_per_unit", "total_sales", "currency", "settled"])

    rows: List[Dict[str, Any]] = []
    sales = txn_df[txn_df.get("type", "").astype(str).str.lower().eq("sale")].copy() if "type" in txn_df.columns else txn_df.copy()

    for _, row in sales.iterrows():
        ts = row.get("timestamp")
        row_currency = row.get("currency") or ""
        row_amount = _safe_float(row.get("amount"), 0.0)
        settled = bool(row.get("settled", False))
        items_val = row.get("items") if "items" in sales.columns else None

        if isinstance(items_val, list) and items_val:
            clean_items = [it for it in items_val if isinstance(it, dict)]
            fallback_total_qty = sum(_safe_float(it.get("quantity"), 0.0) for it in clean_items) or 0.0
            for it in clean_items:
                item = normalise_item_name(str(it.get("item") or it.get("name") or "unknown"))
                qty = _safe_float(it.get("quantity"), 0.0)
                ppu = _safe_float(it.get("price_per_unit") or it.get("price_each"), 0.0)
                line_amount = _safe_float(it.get("amount"), 0.0)

                if line_amount <= 0 and ppu > 0 and qty > 0:
                    line_amount = round(qty * ppu, 2)
                if ppu <= 0 and line_amount > 0 and qty > 0:
                    ppu = round(line_amount / qty, 2)
                if line_amount <= 0 and row_amount > 0 and len(clean_items) == 1:
                    line_amount = row_amount
                    if qty > 0:
                        ppu = round(row_amount / qty, 2)
                elif line_amount <= 0 and row_amount > 0 and fallback_total_qty > 0 and qty > 0:
                    # Fair fallback split when old rows stored only total amount for multiple items.
                    line_amount = round(row_amount * (qty / fallback_total_qty), 2)
                    ppu = round(line_amount / qty, 2) if qty else 0.0

                rows.append({
                    "timestamp": ts,
                    "item": item,
                    "quantity": qty,
                    "price_per_unit": ppu,
                    "total_sales": line_amount,
                    "currency": row_currency,
                    "settled": settled,
                })
        else:
            item_raw = row.get("item") or row.get("description") or "unknown"
            item = normalise_item_name(str(item_raw))
            qty = _safe_float(row.get("quantity"), 0.0)
            ppu = _safe_float(row.get("price_per_unit"), 0.0)
            amount = row_amount
            if amount <= 0 and ppu > 0 and qty > 0:
                amount = round(ppu * qty, 2)
            if ppu <= 0 and amount > 0 and qty > 0:
                ppu = round(amount / qty, 2)
            rows.append({
                "timestamp": ts,
                "item": item,
                "quantity": qty,
                "price_per_unit": ppu,
                "total_sales": amount,
                "currency": row_currency,
                "settled": settled,
            })

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "item", "quantity", "price_per_unit", "total_sales", "currency", "settled"])

    df["item"] = df["item"].fillna("unknown").astype(str).apply(normalise_item_name)
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0.0)
    df["price_per_unit"] = pd.to_numeric(df["price_per_unit"], errors="coerce").fillna(0.0)
    df["total_sales"] = pd.to_numeric(df["total_sales"], errors="coerce").fillna(0.0)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    return df


def _filter_sales_period(lines_df: pd.DataFrame, question: str) -> pd.DataFrame:
    if lines_df.empty or "timestamp" not in lines_df.columns:
        return lines_df
    q = (question or "").lower()
    now = pd.Timestamp.now(tz="UTC")
    if "today" in q:
        start = now.normalize()
        return lines_df[lines_df["timestamp"] >= start]
    if "yesterday" in q:
        start = (now - pd.Timedelta(days=1)).normalize()
        end = now.normalize()
        return lines_df[(lines_df["timestamp"] >= start) & (lines_df["timestamp"] < end)]
    if "week" in q or "weekly" in q:
        start = (now - pd.Timedelta(days=now.weekday())).normalize()
        return lines_df[lines_df["timestamp"] >= start]
    if "month" in q or "monthly" in q:
        start = pd.Timestamp(year=now.year, month=now.month, day=1, tz="UTC")
        return lines_df[lines_df["timestamp"] >= start]
    return lines_df


def _aggregate_sales(lines_df: pd.DataFrame) -> pd.DataFrame:
    if lines_df.empty:
        return pd.DataFrame(columns=["item", "quantity", "total_sales", "avg_price_per_unit"])
    grouped = (
        lines_df.groupby("item", as_index=False)
        .agg(quantity=("quantity", "sum"), total_sales=("total_sales", "sum"))
    )
    grouped["avg_price_per_unit"] = grouped.apply(
        lambda r: round(float(r["total_sales"]) / float(r["quantity"]), 2) if float(r["quantity"] or 0) > 0 else 0.0,
        axis=1,
    )
    return grouped.sort_values(["total_sales", "quantity"], ascending=False).reset_index(drop=True)


def _format_sales_summary(agg: pd.DataFrame, currency: str, period_label: str = "") -> str:
    if agg.empty:
        return "No sales found for that period."
    cur = currency if currency and currency not in ("?", "null", "None") else ""
    title = f"📊 *Your Sales{period_label}:*" if period_label else "📊 *Your Sales:*"
    lines = [title]
    total = 0.0
    for _, row in agg.head(12).iterrows():
        qty = _safe_float(row.get("quantity"), 0.0)
        sales = _safe_float(row.get("total_sales"), 0.0)
        avg = _safe_float(row.get("avg_price_per_unit"), 0.0)
        total += sales
        qty_str = f"{qty:.0f}" if abs(qty - round(qty)) < 0.0001 else f"{qty:.2f}"
        if avg > 0:
            lines.append(f"• *{str(row['item']).title()}*: {qty_str} units @ {cur}{avg:.2f} avg — *{cur}{sales:.2f}*")
        else:
            lines.append(f"• *{str(row['item']).title()}*: {qty_str} units — *{cur}{sales:.2f}*")
    lines.append(f"\n*Total sales:* {cur}{agg['total_sales'].sum():.2f}")
    return "\n".join(lines)


def _grounded_sales_insight(agg: pd.DataFrame, currency: str = "?") -> str:
    if agg.empty:
        return "No sales were found for that period, so there is nothing solid to recommend yet. Record a few sales first, then ask again."
    cur = currency if currency and currency not in ("?", "null", "None") else ""
    top = agg.iloc[0]
    item = str(top["item"]).title()
    amount = _safe_float(top.get("total_sales"), 0.0)
    qty = _safe_float(top.get("quantity"), 0.0)
    qty_str = f"{qty:.0f}" if abs(qty - round(qty)) < 0.0001 else f"{qty:.2f}"
    return (
        f"{item} is your strongest recorded seller here, with {qty_str} units bringing in {cur}{amount:.2f}. "
        f"Keep it visible and restock it first before slower items."
    )


def _create_sales_chart(agg: pd.DataFrame, question: str, currency: str = "?") -> Optional[str]:
    if agg.empty:
        return None
    os.makedirs('/home/user/app/exports/charts', exist_ok=True)
    chart_path = '/home/user/app/exports/charts/temp_chart.png'
    q = (question or "").lower()
    plot_df = agg.head(10).copy()
    plt.figure(figsize=(7, 4.5))
    if "pie" in q:
        positive = plot_df[plot_df["total_sales"] > 0]
        if positive.empty:
            positive = plot_df[plot_df["quantity"] > 0]
            if positive.empty:
                return None
            plt.pie(positive["quantity"], labels=positive["item"].str.title(), autopct="%1.1f%%")
            plt.title("Sales Quantity Share by Item")
        else:
            plt.pie(positive["total_sales"], labels=positive["item"].str.title(), autopct="%1.1f%%")
            plt.title("Sales Value Share by Item")
    else:
        metric = "quantity" if "quantity" in q or "units" in q else "total_sales"
        plt.bar(plot_df["item"].str.title(), plot_df[metric])
        plt.title("Total Sales Quantity by Item" if metric == "quantity" else "Total Sales Value by Item")
        plt.xlabel("Item")
        plt.ylabel("Units" if metric == "quantity" else f"Sales ({currency})")
        plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(chart_path, dpi=100, bbox_inches="tight")
    plt.close()
    return chart_path


def _handle_deterministic_sales_query(question: str, txn_df: pd.DataFrame, currency: str = "?") -> Optional[Any]:
    q = (question or "").lower()
    if "sale" not in q and "sold" not in q and "revenue" not in q:
        return None

    lines = _sales_line_items_from_df(txn_df)
    lines = _filter_sales_period(lines, question)
    agg = _aggregate_sales(lines)

    period_label = " This Week" if "week" in q or "weekly" in q else (" Today" if "today" in q else (" This Month" if "month" in q else ""))
    wants_plot = any(k in q for k in ["plot", "chart", "graph", "bar", "pie", "visual"])
    if wants_plot:
        path = _create_sales_chart(agg, question, currency)
        if path:
            return (f"PLOT:{path}", _grounded_sales_insight(agg, currency))
        return "No valid sales data found for a chart."

    return _format_sales_summary(agg, currency, period_label=period_label)


def mark_item_on_sale(db, mobile: str, item_name: str, discount_pct: int = 20) -> str:
    """Marks active stock batches for an item as on sale using the user's own currency."""
    item = normalise_item_name(item_name)
    if not item or item == "unknown":
        return "Please say which item to move. Example: move apples"

    try:
        docs = db.collection("users").document(mobile).collection("stock_batches").get()
        matches = []
        for doc in docs:
            data = doc.to_dict()
            batch_name = normalise_item_name(data.get("name", ""))
            qty_left = _safe_float(data.get("quantity_remaining"), 0.0)
            if batch_name == item and qty_left > 0:
                matches.append((doc, data))

        if not matches:
            return f"I couldn't find active stock for *{item.title()}*. Check the item name or add stock first."

        currency = get_user_currency(db, mobile) or ""
        updated_lines = []
        for doc, data in matches:
            old_price = _safe_float(data.get("price_each"), 0.0)
            update_data = {
                "quality": "urgent_move",
                "on_sale": True,
                "discount_pct": discount_pct,
                "sale_marked_at": datetime.now(timezone.utc).isoformat(),
            }
            if old_price > 0:
                new_price = round(old_price * (1 - discount_pct / 100), 2)
                update_data["sale_price_each"] = new_price
                update_data["price_each"] = new_price
                updated_lines.append(f"• {data.get('quantity_remaining', 0)} {item} → {currency}{new_price:.2f} each ({discount_pct}% off)")
            else:
                updated_lines.append(f"• {data.get('quantity_remaining', 0)} {item} marked on sale ({discount_pct}% off once price is set)")
            doc.reference.update(update_data)

        return "✅ Marked as on sale:\n" + "\n".join(updated_lines)
    except Exception as e:
        logger.warning(f"mark_item_on_sale failed for {item_name}: {e}")
        return f"I couldn't mark *{item.title()}* as on sale. Please try again."

def _read_transactions(db, mobile: str, details: Dict) -> Any:
    try:
        docs = db.collection("users").document(mobile) \
                  .collection("transactions") \
                  .order_by("created_at", direction=firestore.Query.DESCENDING) \
                  .limit(500).get()

        records = []
        for doc in docs:
            d    = doc.to_dict()
            flat = {
                "id":      doc.id,
                "type":    d.get("transaction_type", d.get("type", "")),
                "settled": d.get("settled", False),
            }
            det = d.get("details", {})
            # Support both old flat schema and new items-array schema
            flat["description"] = det.get("description", "") or det.get("item", "")
            flat["items"]       = det.get("items", [])
            flat["item"]        = det.get("item", "")  # old flat schema
            flat["quantity"]    = det.get("quantity")  # old flat schema
            flat["currency"]    = det.get("currency", "")
            flat["amount"]      = det.get("amount") or det.get("total")
            flat["amount_paid"] = det.get("amount_paid")
            flat["category"]    = det.get("category", "")
            flat["party"]       = det.get("party", "")
            ts = d.get("created_at")
            if ts:
                flat["timestamp"] = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
            records.append(flat)

        stock_docs = db.collection("users").document(mobile) \
                       .collection("stock_batches").get()
        stock_records = []
        for doc in stock_docs:
            d = doc.to_dict()
            stock_records.append({
                "id": doc.id, "name": d.get("name", ""),
                "quantity_remaining": d.get("quantity_remaining", 0),
                "unit": d.get("unit", "each"),
                "price_each": d.get("price_each"),
                "quality": d.get("quality", ""),
                "expires_at": d.get("expires_at", ""),
                "stocked_at": d.get("stocked_at", ""),
            })

        # Pull customers for customer-related queries
        customer_records = _get_customers(db, mobile)

        if not records:
            return "No transactions found."

        txn_df   = pd.DataFrame(records)
        stock_df = pd.DataFrame(stock_records) if stock_records else pd.DataFrame()

        for col in ["amount", "amount_paid"]:
            if col in txn_df.columns:
                txn_df[col] = pd.to_numeric(txn_df[col], errors="coerce")
        if "timestamp" in txn_df.columns:
            txn_df["timestamp"] = pd.to_datetime(txn_df["timestamp"], utc=True, errors="coerce")

        currency = details.get("currency", "?")
        question = details.get("query", details.get("description",
                               "Summarise all transactions"))

        deterministic_sales_result = _handle_deterministic_sales_query(question, txn_df, currency=currency)
        if deterministic_sales_result is not None:
            return deterministic_sales_result

        customer_df = pd.DataFrame(customer_records) if customer_records else pd.DataFrame()
        dfs   = [txn_df]
        names = ["transactions"]
        if not stock_df.empty:
            dfs.append(stock_df); names.append("stock_batches")
        if not customer_df.empty:
            dfs.append(customer_df); names.append("customers")
        result = run_data_query(question, dfs, names, currency=currency)

        if isinstance(result, dict):
            rtype   = result.get("type", "string")
            rval    = result.get("value")
            insight = result.get("insight", "")
            if rtype == "dataframe" and isinstance(rval, pd.DataFrame):
                text = _format_dataframe(rval, currency=currency)
                return (text + "\n\n\U0001f4a1 " + insight) if insight else text
            elif rtype == "plot":
                return (f"PLOT:{rval}", insight)
            else:
                text = str(rval)
                return (text + "\n\n\U0001f4a1 " + insight) if insight else text
        return str(result)

    except Exception as e:
        logger.error(f"_read_transactions: {e}", exc_info=True)
        return f"Could not retrieve transactions: {e}"


def _format_dataframe(df: pd.DataFrame, currency: str = "") -> str:
    """
    Format DataFrame as WhatsApp-native bulleted list.
    No raw tables. One readable line per row.
    Handles both old flat schema (item/quantity/amount) and
    new items-array schema (details.items[]).
    """
    if df.empty:
        return "No data found."

    df   = df.head(20).copy()
    lines = []

    for _, row in df.iterrows():
        parts = []

        # Items array (new schema)
        items_val = row.get("items") if "items" in df.columns else None
        if isinstance(items_val, list) and items_val:
            items_str = ", ".join(
                f"{it.get('quantity', '')} {it.get('item', it.get('name', ''))}".strip()
                for it in items_val if isinstance(it, dict)
            )
            if items_str:
                parts.append(items_str)
        elif "description" in df.columns and pd.notna(row.get("description", "")) and row.get("description", ""):
            parts.append(str(row["description"]))
        elif "item" in df.columns and pd.notna(row.get("item", "")):
            item_str = str(row["item"])
            if "quantity" in df.columns and pd.notna(row.get("quantity")):
                try:
                    item_str += f" x{float(row['quantity']):.0f}"
                except Exception:
                    pass
            parts.append(item_str)
        elif "name" in df.columns and pd.notna(row.get("name", "")):
            name_str = str(row["name"])
            if "quantity_remaining" in df.columns and pd.notna(row.get("quantity_remaining")):
                try:
                    name_str += f": {float(row['quantity_remaining']):.0f} left"
                except Exception:
                    pass
            parts.append(name_str)

        # Monetary value
        for col in ["amount", "total_cost", "total", "value", "price_each"]:
            if col in df.columns and pd.notna(row.get(col)):
                try:
                    v = float(row[col])
                    if v > 0:
                        parts.append(f"{currency}{v:.2f}")
                        break
                except (ValueError, TypeError):
                    pass

        # Type / category
        for col in ["type", "transaction_type", "category"]:
            if col in df.columns and pd.notna(row.get(col)) and str(row.get(col, "")).strip():
                parts.append(f"[{row[col]}]")
                break

        # Date
        if "timestamp" in df.columns and pd.notna(row.get("timestamp")):
            try:
                ts = pd.to_datetime(row["timestamp"], utc=True)
                parts.append(ts.strftime("%d %b"))
            except Exception:
                pass

        if parts:
            lines.append("• " + "  ".join(str(p) for p in parts if str(p).strip()))

    return "\n".join(lines) if lines else "No data found."


def _update_transaction(db, mobile: str, details: Dict) -> str:
    txn_id = details.get("transaction_id") or details.get("id")
    if not txn_id:
        return "Please provide the transaction ID to update."
    try:
        db.collection("users").document(mobile) \
          .collection("transactions").document(txn_id) \
          .update({"details": details, "updated_at": firestore.SERVER_TIMESTAMP})
        return f"\u2705 Transaction {txn_id[:8]}... updated."
    except Exception as e:
        return f"Update failed: {e}"


def _delete_transaction(db, mobile: str, details: Dict) -> str:
    txn_id = details.get("transaction_id") or details.get("id")
    if not txn_id:
        return "Please provide the transaction ID to delete."
    try:
        db.collection("users").document(mobile) \
          .collection("transactions").document(txn_id).delete()
        return f"\U0001f5d1\ufe0f Transaction {txn_id[:8]}... deleted."
    except Exception as e:
        return f"Delete failed: {e}"


def _reset_account(db, mobile: str) -> None:
    for col in ["transactions", "stock_batches", "price_overrides",
                "nudge_log", "pending_discounts"]:
        docs = db.collection("users").document(mobile).collection(col).get()
        for doc in docs:
            doc.reference.delete()
    logger.info(f"Account reset for {mobile}")

def format_transaction_response(transactions: List[Dict]) -> str:
    """Hybrid per-transaction breakdown for clear confirmation display."""
    if not transactions:
        return "No transactions to confirm."

    if isinstance(transactions, dict):
        transactions = [transactions]

    TYPE_ICONS = {
        "sale":     "💰",
        "expense":  "💸",
        "asset":    "🏦",
        "stock_in": "📦",
        "loan":     "🤝",
        "purchase": "🛒",
        "other":    "📝",
    }

    lines = []
    for i, txn in enumerate(transactions, 1):
        intent   = txn.get("intent", "unknown")
        txn_type = txn.get("transaction_type", "unknown").lower()
        details  = txn.get("details", {})

        icon = TYPE_ICONS.get(txn_type, "📝")
        title = f"{txn_type.replace('_', ' ').title()}"
        if len(transactions) > 1:
            lines.append(f"--- {icon} {title} {i} ---")
        else:
            lines.append(f"--- {icon} {title} ---")

        items_list  = details.get("items", [])
        
        raw_cur  = details.get("currency") or ""
        bad_vals = ("none", "null", "?", "nan", "")
        currency = raw_cur if raw_cur.lower() not in bad_vals else ""

        # Keys we format specially so we hide them from the flat list
        displayed_keys = set(["items", "currency"])
        
        # 1. Line-by-line item preview
        if items_list:
            lines.append("• Items:")
            for it in items_list:
                iname = it.get("item") or it.get("name", "")
                iqty  = it.get("quantity", "")
                iunit = it.get("unit", "")
                ippu  = it.get("price_per_unit") or it.get("price_each")
                
                line  = f"   - {iqty} {iunit} {iname}".replace("  ", " ").strip()
                
                # Check / infer item price
                ippu_val = ippu
                if not ippu_val or str(ippu_val).lower() in bad_vals:
                    qty_v = it.get("quantity")
                    amt_v = it.get("amount")
                    if qty_v and amt_v:
                        try:
                            ippu_val = round(float(amt_v) / float(qty_v), 2)
                        except Exception:
                            pass
                            
                if ippu_val and str(ippu_val).lower() not in bad_vals:
                    line += f" @ {currency}{ippu_val} each"
                
                lines.append(line)

        # 2. Legacy Flat List mapping
        key_order = [
            'transaction_id', 'description', 'category', 'amount', 'amount_paid', 
            'customer', 'customer_credit', 'customer_change', 'party', 'vendor', 
            'supplier', 'date', 'note'
        ]
        
        for key in key_order:
            if key in details and key not in displayed_keys:
                val = details[key]
                if val is not None and str(val).strip() != "" and str(val).lower() not in bad_vals:
                    # Append currency where appropriate
                    if key in ['amount', 'amount_paid', 'customer_credit', 'customer_change']:
                        lines.append(f"• {key.replace('_', ' ').title()}: {currency}{val}")
                    else:
                        lines.append(f"• {key.replace('_', ' ').title()}: {val}")
                displayed_keys.add(key)

        # Catch anything else the schema threw in
        for key, val in details.items():
            if key not in displayed_keys and val is not None and str(val).strip() != "" and str(val).lower() not in bad_vals:
                lines.append(f"• {key.replace('_', ' ').title()}: {val}")

        if i < len(transactions):
            lines.append("")

    return "\n".join(lines).strip()



def _strip_fences(text: str) -> str:
    text = re.sub(r'^```(?:json|python)?\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s*```$', '', text, flags=re.MULTILINE)
    return text.strip()


# Common irregular plurals
_IRREGULAR = {
    "tomatoes": "tomato", "potatoes": "potato", "mangoes": "mango",
    "bananas": "banana", "oranges": "orange", "apples": "apple",
    "onions": "onion", "carrots": "carrot", "peppers": "pepper",
    "cucumbers": "cucumber", "avocados": "avocado", "mushrooms": "mushroom",
    "spinach": "spinach", "cabbages": "cabbage", "lemons": "lemon",
    "grapes": "grape", "pears": "pear", "strawberries": "strawberry",
    "pineapples": "pineapple", "mangos": "mango",
    "dresses": "dress", "boxes": "box", "glasses": "glass",
    "knives": "knife", "leaves": "leaf",
    "eggs": "egg", "rolls": "roll",
}

_SIZE_PATTERN = re.compile(
    r'\b(\d+\s*(?:ml|l|kg|g|litre|liter|liters|litres|oz|lb|lbs|piece|pack|bottle|can|bag)s?)\b',
    re.IGNORECASE
)


def normalise_item_name(name: str) -> str:
    """
    Normalise item name to singular lowercase for consistent DB storage.

    Rules:
    1. Always lowercase.
    2. Singularise common plurals.
    3. PRESERVE size/variant qualifiers (500ml, 2L, 1kg, etc.) — these make
       the product distinct (Coke 500ml ≠ Coca Cola 2L).
    4. Strip leading/trailing whitespace.

    Examples:
      tomatoes      → tomato
      Bananas       → banana
      Coke 500ml    → coke 500ml   (preserved — distinct product)
      coca cola 2L  → coca cola 2l (lowercased, size preserved)
      dresses       → dress
    """
    if not name:
        return name
    n = name.strip().lower()

    # If it contains a size qualifier, preserve exactly (just lowercase)
    if _SIZE_PATTERN.search(n):
        return n

    # Check irregular map
    if n in _IRREGULAR:
        return _IRREGULAR[n]

    # Standard English plural rules (only for clean single-word items)
    if " " not in n:
        if n.endswith("ies") and len(n) > 4:
            return n[:-3] + "y"
        if n.endswith("ves") and len(n) > 4:
            return n[:-3] + "f"
        if n.endswith("ses") or n.endswith("xes") or n.endswith("zes"):
            return n[:-2]
        if n.endswith("s") and not n.endswith("ss") and len(n) > 3:
            return n[:-1]

    return n