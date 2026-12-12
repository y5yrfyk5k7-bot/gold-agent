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
import pandas as pd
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


SEND_FAILED = False


def send(text):
    global SEND_FAILED
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
            data={"chat_id": TG_CHAT, "text": text, "disable_web_page_preview": True},
            timeout=20,
        )
        if not r.ok:
            SEND_FAILED = True
            print("TELEGRAM ERROR:", r.status_code, r.text)
    except Exception as e:
        SEND_FAILED = True
        print("TELEGRAM ERROR:", e)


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


# المؤشرات الفنية (على الشمعة اليومية المغلقة)
TECH_SYMBOLS = {
    "الذهب": "GC=F",
    "البيتكوين": "BTC-USD",
}
RSI_OVER, RSI_UNDER = 70, 30


def _rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def check_technicals(state):
    tech = state.setdefault("tech", {})
    for name, sym in TECH_SYMBOLS.items():
        try:
            df = yf.Ticker(sym).history(period="2y", interval="1d")
            if df.empty:
                continue
            # نستبعد شمعة اليوم الجارية لتجنب الإشارات المتقلبة خلال اليوم
            if df.index[-1].date() == pd.Timestamp.now(tz=df.index.tz).date():
                df = df.iloc[:-1]
            close = df["Close"].dropna()
            if len(close) < 210:
                continue
        except Exception as e:
            print("tech error", sym, e)
            continue

        price = float(close.iloc[-1])
        rsi = float(_rsi(close).iloc[-1])
        sma50 = close.rolling(50).mean()
        sma200 = close.rolling(200).mean()
        macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        macd_sig = macd.ewm(span=9, adjust=False).mean()
        hi20 = float(close.iloc[-21:-1].max())
        lo20 = float(close.iloc[-21:-1].min())

        cur = {
            "ma": "above" if sma50.iloc[-1] > sma200.iloc[-1] else "below",
            "macd": "above" if macd.iloc[-1] > macd_sig.iloc[-1] else "below",
            "brk": "up" if price > hi20 else "down" if price < lo20 else "none",
        }
        prev = tech.get(sym)
        zone = (prev or {}).get("rsi_zone", "neutral")
        msgs = []

        if rsi >= RSI_OVER and zone != "over":
            zone = "over"
            msgs.append(f"RSI = {rsi:.0f}: منطقة تشبع شرائي (قد يسبق تصحيحًا)")
        elif rsi <= RSI_UNDER and zone != "under":
            zone = "under"
            msgs.append(f"RSI = {rsi:.0f}: منطقة تشبع بيعي (قد يسبق ارتدادًا)")
        elif 35 < rsi < 65:
            zone = "neutral"

        if prev:
            if cur["ma"] != prev["ma"]:
                if cur["ma"] == "above":
                    msgs.append("تقاطع صاعد: المتوسط 50 تجاوز المتوسط 200 (Golden Cross)")
                else:
                    msgs.append("تقاطع هابط: المتوسط 50 نزل تحت المتوسط 200 (Death Cross)")
            if cur["macd"] != prev["macd"]:
                msgs.append(
                    "تقاطع MACD صاعد" if cur["macd"] == "above" else "تقاطع MACD هابط"
                )
            if cur["brk"] != prev["brk"] and cur["brk"] != "none":
                if cur["brk"] == "up":
                    msgs.append(f"كسر أعلى مستوى في 20 يومًا ({hi20:,.2f})")
                else:
                    msgs.append(f"كسر أدنى مستوى في 20 يومًا ({lo20:,.2f})")
        else:
            msgs = []  # أول تشغيل: نسجل الحالة فقط بدون تنبيه

        tech[sym] = {**cur, "rsi_zone": zone}
        if msgs:
            send(
                f"📊 {name} ({price:,.2f})\n"
                + "\n".join("• " + m for m in msgs)
                + "\nإشارة فنية على الشمعة اليومية، وليست توصية."
            )


# مستويات الدعم والمقاومة للذهب
LEVELS_SYMBOL = ("الذهب", "GC=F")
NEAR_PCT = 0.2            # التنبيه عندما يقترب السعر من مستوى بهذه النسبة (%)
DAILY_SUMMARY_UTC_HOUR = 2  # 06:00 بتوقيت دبي


def compute_levels():
    name, sym = LEVELS_SYMBOL
    df = yf.Ticker(sym).history(period="1y", interval="1d")
    if df.empty:
        return None
    if df.index[-1].date() == pd.Timestamp.now(tz=df.index.tz).date():
        df = df.iloc[:-1]  # نستبعد شمعة اليوم الجارية
    if len(df) < 60:
        return None
    h, l, c = float(df["High"].iloc[-1]), float(df["Low"].iloc[-1]), float(df["Close"].iloc[-1])
    pp = (h + l + c) / 3
    close = df["Close"]
    levels = {
        "مقاومة 2 (R2)": pp + (h - l),
        "مقاومة 1 (R1)": 2 * pp - l,
        "المحور (Pivot)": pp,
        "دعم 1 (S1)": 2 * pp - h,
        "دعم 2 (S2)": pp - (h - l),
        "أعلى 20 يومًا": float(df["High"].iloc[-20:].max()),
        "أدنى 20 يومًا": float(df["Low"].iloc[-20:].min()),
        "أعلى 50 يومًا": float(df["High"].iloc[-50:].max()),
        "أدنى 50 يومًا": float(df["Low"].iloc[-50:].min()),
    }
    if len(close) >= 200:
        levels["المتوسط 200"] = float(close.rolling(200).mean().iloc[-1])
    levels["المتوسط 50"] = float(close.rolling(50).mean().iloc[-1])
    return levels, str(df.index[-1].date())


def check_levels(state):
    try:
        res = compute_levels()
        price = float(yf.Ticker(LEVELS_SYMBOL[1]).fast_info["last_price"])
    except Exception as e:
        print("levels error", e)
        return
    if not res:
        return
    levels, candle_date = res
    name = LEVELS_SYMBOL[0]
    st = state.setdefault("levels", {"summary_date": "", "hit": [], "hit_date": ""})
    now = pd.Timestamp.now(tz="UTC")
    today = str(now.date())

    ordered = sorted(levels.items(), key=lambda kv: -kv[1])

    # ملخص يومي واحد
    if st["summary_date"] != today and now.hour >= DAILY_SUMMARY_UTC_HOUR:
        above = [(n, v) for n, v in ordered if v > price]
        below = [(n, v) for n, v in ordered if v <= price]
        lines = [f"🗺 مستويات {name} (السعر الآن {price:,.2f})", "", "فوق السعر (مناطق مقاومة):"]
        lines += [f"• {n}: {v:,.2f}" for n, v in reversed(above[-4:])] or ["• لا يوجد قريب"]
        lines += ["", "تحت السعر (مناطق دعم):"]
        lines += [f"• {n}: {v:,.2f}" for n, v in below[:4]] or ["• لا يوجد قريب"]
        lines += ["", f"محسوبة من إغلاق {candle_date}. مستويات مرجعية وليست توصية شراء أو بيع."]
        send("\n".join(lines))
        st["summary_date"] = today

    # تنبيه الاقتراب (مرة لكل مستوى يوميًا)
    if st["hit_date"] != today:
        st["hit"], st["hit_date"] = [], today
    for n, v in ordered:
        if n in st["hit"]:
            continue
        if abs(price - v) / v * 100 <= NEAR_PCT:
            side = "قريب من مقاومة" if v >= price else "قريب من دعم"
            send(f"📍 {name} {price:,.2f}: {side} «{n}» عند {v:,.2f}\nقد يتفاعل السعر هنا، وليست توصية.")
            st["hit"].append(n)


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
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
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
        if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
            send("✅ تشغيل يدوي: الوكيل يعمل والاتصال بتلغرام سليم")
        check_prices(state)
        check_technicals(state)
        check_levels(state)
        try:
            check_news(state)
        except Exception as e:
            print("NEWS ERROR:", e)
        save_state(state)
        if SEND_FAILED:
            raise SystemExit("فشل إرسال رسالة تلغرام، راجع سطر TELEGRAM ERROR أعلاه")
        return
    send("✅ وكيل الذهب بدأ العمل")
    while True:
        try:
            check_prices(state)
            check_technicals(state)
            check_levels(state)
            try:
                check_news(state)
            except Exception as e:
                print("NEWS ERROR:", e)
            save_state(state)
        except Exception as e:
            print("loop error", e)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
