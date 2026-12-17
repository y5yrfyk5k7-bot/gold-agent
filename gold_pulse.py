"""نبض الذهب: كل ساعتين يرسل هل المؤشر صاعد أو نازل للساعات الجاية.
تحليل آلي للمعلومة فقط، وليس توصية استثمارية. لا ينفذ أي صفقة."""
import os
import requests
import pandas as pd

SYMBOL = "GC=F"      # عقود الذهب الآجلة (تختلف قليلا عن السعر الفوري XAUUSD)
HOURS = 3            # مدة القراءة بالساعات
COST = 0.5           # تكلفة تقديرية بالدولار لكل أونصة (سبريد)
MODEL = "claude-sonnet-5-5"
NAMES = {1: "صاعد 📈", -1: "نازل 📉", 0: "متذبذب ↔️ (بدون اتجاه)"}


def load():
    import yfinance as yf
    h = yf.Ticker(SYMBOL).history(period="1y", interval="1h")
    if h.empty:
        raise RuntimeError("ما وصلت أسعار من Yahoo")
    h.index = h.index.tz_convert("UTC")
    return h[["Open", "High", "Low", "Close"]].dropna()


def indicators(h):
    c = h["Close"]
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    d = h.copy()
    macd = ema(c, 12) - ema(c, 26)
    d["hist"] = macd - ema(macd, 9)
    up = c.diff().clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-c.diff().clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 * up / (up + dn)
    pc = c.shift()
    tr = pd.concat([h["High"] - h["Low"], (h["High"] - pc).abs(), (h["Low"] - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["hi"], d["lo"] = h["High"].rolling(24).max(), h["Low"].rolling(24).min()
    sign = lambda x: (x > 0).astype(int) - (x < 0).astype(int)
    d["score"] = (sign(c - ema(c, 50)) + sign(ema(c, 9) - ema(c, 21)) + sign(d["hist"])
                  + (d["rsi"] > 55).astype(int) - (d["rsi"] < 45).astype(int) + sign(c - c.shift(3)))
    d["dir"] = (d["score"] >= 3).astype(int) - (d["score"] <= -3).astype(int)
    return d.iloc[60:]


def history(d):
    """ماذا صار فعلا بعد كل إشارة خلال السنة (عينات غير متداخلة)."""
    s = d.iloc[::HOURS]
    move = (s["Close"].shift(-1) - s["Close"]) * s["dir"]
    return move[(s["dir"] != 0) & move.notna()]


def verdict(m):
    if len(m) < 100:
        return f"العينة صغيرة ({len(m)} إشارة)، ما تكفي للحكم."
    net = m - COST
    avg, err = net.mean(), net.std() / len(net) ** 0.5
    txt = f"{len(m)} إشارة، صح الاتجاه {100 * (m > 0).mean():.0f}%، الصافي {avg:+.2f}$ للأونصة.\n"
    if avg <= 0:
        return txt + "🔴 خسرانة بعد التكلفة، لا تدخل عليها لحالها."
    if avg < 2 * err:
        return txt + "🟡 الفرق صغير وممكن يكون صدفة."
    return txt + "🟢 موجبة تاريخيا، وهذا لا يضمن المستقبل."


def comment(facts):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return ""
    try:
        r = requests.post(
            "https://api.anthropic.com/v1/messages", timeout=60,
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json={"model": MODEL, "max_tokens": 1000, "messages": [{"role": "user", "content":
                "اشرح بالعربي في جملتين قصيرتين وبدون تنسيق هذه القراءة الفنية للذهب للساعات الجاية. اعتمد على الأرقام "
                "المعطاة فقط، لا تضف أخبارا أو أرقاما، ولا تعط توصية شخصية:\n" + facts}]})
        r.raise_for_status()
        return "".join(c.get("text", "") for c in r.json()["content"]).strip()
    except Exception as e:
        print("Claude:", e)
        return ""


def build(h, now=None):
    now = now or pd.Timestamp.now(tz="UTC")
    if now - h.index[-1] > pd.Timedelta(hours=3):
        return None                                   # السوق مغلق
    price = h["Close"].iloc[-1]
    closed = h[h.index + pd.Timedelta(hours=1) <= now]  # الشموع المكتملة فقط
    d = indicators(closed)
    x = d.iloc[-1]
    s = int(x["dir"])
    f = lambda v: f"{v:,.1f}"
    t = now.tz_convert("Asia/Dubai").strftime("%H:%M")
    L = [f"🥇 الذهب الآن: {NAMES[s]}", f"الساعة {t} دبي، القراءة لـ {HOURS} ساعات تقريبا",
         f"السعر (عقود آجلة): {f(price)}", f"قوة الإشارة: {abs(int(x['score']))} من 5", f"RSI: {x['rsi']:.0f}",
         f"أعلى 24 ساعة: {f(x['hi'])}", f"أقل 24 ساعة: {f(x['lo'])}"]
    if s:
        L.append(f"تلغى القراءة إذا {'نزل تحت' if s == 1 else 'طلع فوق'}: {f(x['Close'] - s * 1.5 * x['atr'])}")
    c = comment("\n".join(L))
    if c:
        L += ["", "🤖 " + c]
    L += ["", "📊 نفس الإشارة آخر سنة:", verdict(history(d)), "", "تحليل آلي، ليس توصية."]
    return "\n".join(L)


def send(text):
    r = requests.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendMessage", timeout=30,
                      json={"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": text[:4000]})
    if not r.ok:
        raise RuntimeError(f"Telegram {r.status_code}: {r.text}")


if __name__ == "__main__":
    msg = build(load())
    print(msg or "السوق مغلق، ما أرسلنا شي")
    if msg:
        send(msg)
