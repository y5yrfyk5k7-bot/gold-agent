"""
وكيل مراقبة سوق الذهب: أسعار + أخبار + بيانات الفيدرالي، مع تصفية بالذكاء الاصطناعي وتنبيه تلغرام.

التثبيت:
    pip install yfinance feedparser requests anthropic

المتغيرات المطلوبة:
    export ANTHROPIC_API_KEY=...
    export TELEGRAM_TOKEN=...      # من @BotFather
    export TELEGRAM_CHAT_ID=...    # رقم محادثتك مع البوت

التشغيل:
    python gold_agent.py
"""
import json
import os
import re
import time
import urllib.parse

import feedparser
import requests
import yfinance as yf
from anthropic import Anthropic

TG_TOKEN = os.environ["TELEGRAM_TOKEN"]
TG_CHAT = os.environ["TELEGRAM_CHAT_ID"]
client = Anthropic()  # يقرأ ANTHROPIC_API_KEY تلقائيًا
MODEL = "claude-sonnet-5-5"

INTERVAL = 300          # كل 5 دقائق
STATE_FILE = "state.json"

# الأصول المراقبة: الاسم -> الرمز، ونسبة الحركة التي تستدعي تنبيهًا (%)
SYMBOLS = {
    "الذهب": ("GC=F", 0.5),
    "الفضة": ("SI=F", 1.0),
    "مؤشر الدولار": ("DX-Y.NYB", 0.4),
    "عائد سندات 10 سنوات": ("^TNX", 2.0),
    "صندوق GLD": ("GLD", 0.6),
    "البيتكوين": ("BTC-USD", 2.0),
}

# مصادر الأخبار
NEWS_QUERIES = [
    "gold price",
    "gold futures",
    "XAUUSD",
    "central bank gold purchases",
    "Federal Reserve interest rates",
    "US inflation CPI",
    "gold ETF holdings",
    "Bitcoin price",
    "Bitcoin ETF",
    "crypto regulation SEC",
]
EXTRA_FEEDS = [
    "https://www.federalreserve.gov/feeds/press_all.xml",
]


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"seen": [], "ref": {}, "initialized": False}


def save_state(state):
    state["seen"] = state["seen"][-3000:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)


def send(text):
    requests.post(
        f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
        data={"chat_id": TG_CHAT, "text": text, "disable_web_page_preview": True},
        timeout=20,
    )


def check_prices(state):
    for name, (sym, thr) in SYMBOLS.items():
        try:
            price = float(yf.Ticker(sym).fast_info["last_price"])
        except Exception as e:
            print("price error", sym, e)
            continue
        ref = state["ref"].get(sym)
        if ref is None:
            state["ref"][sym] = price
            continue
        change = (price - ref) / ref * 100
        if abs(change) >= thr:
            arrow = "🔺" if change > 0 else "🔻"
            send(f"{arrow} {name}: {price:,.2f} ({change:+.2f}% منذ آخر تنبيه)")
            state["ref"][sym] = price


def fetch_news():
    items = []
    urls = [
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(q + " when:1d")
        + "&hl=en-US&gl=US&ceid=US:en"
        for q in NEWS_QUERIES
    ] + EXTRA_FEEDS
    for url in urls:
        try:
            feed = feedparser.parse(url)
        except Exception as e:
            print("feed error", url, e)
            continue
        for e in feed.entries[:15]:
            items.append({"id": e.get("link"), "title": e.get("title", ""), "link": e.get("link")})
    return items


def triage(items):
    """يرسل العناوين لـ Claude ليحدد المهم منها ويلخصه بالعربية."""
    if not items:
        return []
    listing = "\n".join(f"{i}. {it['title']}" for i, it in enumerate(items))
    prompt = (
        "أنت محلل أسواق. هذه عناوين أخبار جديدة. حدد فقط ما قد يحرك سعر الذهب أو البيتكوين فعليًا "
        "(قرارات الفائدة، بيانات التضخم والوظائف، مشتريات البنوك المركزية، توترات جيوسياسية كبرى، "
        "حركة قوية في الدولار أو العوائد أو صناديق الذهب أو صناديق البيتكوين، قرارات تنظيمية كبرى للعملات الرقمية). "
        "تجاهل المكرر والضجيج والمقالات العامة.\n"
        "أعد JSON فقط بدون أي نص آخر، قائمة عناصر بالشكل:\n"
        '[{"i": رقم_العنوان, "asset": "ذهب|بيتكوين|كلاهما", "summary": "جملة عربية قصيرة", "impact": "صاعد|هابط|غير واضح"}]\n'
        "وإن لم يكن هناك شيء مهم أعد [].\n\n" + listing
    )
    resp = client.messages.create(
        model=MODEL,
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
    )
    text = resp.content[0].text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return []


def check_news(state):
    seen = set(state["seen"])
    fresh = []
    for it in fetch_news():
        if it["id"] and it["id"] not in seen:
            seen.add(it["id"])
            fresh.append(it)
    state["seen"] = list(seen)

    # أول تشغيل: نسجل القديم فقط حتى لا تصلك عشرات الرسائل دفعة واحدة
    if not state["initialized"]:
        state["initialized"] = True
        return

    for start in range(0, len(fresh), 40):
        batch = fresh[start:start + 40]
        for r in triage(batch):
            try:
                it = batch[int(r["i"])]
            except (KeyError, ValueError, IndexError):
                continue
            send(f"📰 [{r.get('asset', 'ذهب')}] {r.get('summary', it['title'])}\nالأثر: {r.get('impact', 'غير واضح')}\n{it['link']}")


def main():
    state = load_state()
    # وضع التشغيل مرة واحدة (GitHub Actions): ينفذ دورة واحدة ثم ينتهي
    if os.environ.get("RUN_ONCE") == "1":
        check_prices(state)
        check_news(state)
        save_state(state)
        return
    send("✅ وكيل الذهب بدأ العمل")
    while True:
        try:
            check_prices(state)
            check_news(state)
            save_state(state)
        except Exception as e:
            print("loop error", e)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
