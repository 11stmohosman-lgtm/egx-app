"""جلب البيانات: أسعار ومؤشرات كل أسهم البورصة المصرية، التاريخ، والأخبار."""
from __future__ import annotations

import os
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

DEMO = os.environ.get("EGX_DEMO") == "1"

TV_URL = "https://scanner.tradingview.com/egypt/scan"
TV_HEADERS = {
    "accept": "application/json",
    "content-type": "application/json",
    "origin": "https://www.tradingview.com",
    "referer": "https://www.tradingview.com/",
    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
}

# الحقول اللي بنطلبها من TradingView. لو حقل مش مدعوم بيتشال تلقائيًا.
TV_COLUMNS = [
    "name", "description", "close", "change", "volume", "sector", "currency",
    "market_cap_basic", "price_earnings_ttm", "price_book_fq", "dividends_yield_current",
    "return_on_equity", "debt_to_equity",
    "earnings_per_share_diluted_yoy_growth_ttm", "total_revenue_yoy_growth_ttm",
    "Recommend.All", "Recommend.MA", "Recommend.Other", "RSI", "SMA50", "SMA200",
    "Perf.W", "Perf.1M", "Perf.3M", "Perf.6M", "Perf.Y", "Volatility.M",
    "average_volume_30d_calc", "price_52_week_high", "price_52_week_low",
    "recommendation_mark", "price_target_average",
]


def _load_ar_names() -> dict:
    path = os.path.join(BASE_DIR, "names_ar.csv")
    try:
        df = pd.read_csv(path, encoding="utf-8")
        return dict(zip(df["ticker"].str.strip(), df["name_ar"].str.strip()))
    except Exception:
        return {}


AR_NAMES = _load_ar_names()


# ---------------------------------------------------------------- TradingView
def fetch_market() -> pd.DataFrame:
    """كل أسهم البورصة المصرية مع المؤشرات (الأسعار متأخرة حوالي 15 دقيقة)."""
    if DEMO:
        return _demo_market()
    cols = list(TV_COLUMNS)
    for _ in range(len(TV_COLUMNS)):
        payload = {
            "filter": [
                {"left": "exchange", "operation": "equal", "right": "EGX"},
                {"left": "type", "operation": "equal", "right": "stock"},
            ],
            "markets": ["egypt"],
            "symbols": {"query": {"types": []}, "tickers": []},
            "options": {"lang": "en"},
            "columns": cols,
            "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
            "range": [0, 600],
        }
        r = requests.post(TV_URL, json=payload, headers=TV_HEADERS, timeout=30)
        if r.ok:
            js = r.json()
            rows = js.get("data") or []
            df = pd.DataFrame([[row["s"], *row["d"]] for row in rows], columns=["symbol", *cols])
            for c in TV_COLUMNS:
                if c not in df.columns:
                    df[c] = np.nan
            df["name_ar"] = df["name"].map(AR_NAMES).fillna("")
            missing = df["name_ar"] == ""
            if missing.any():
                ar = _arabic_names()
                df.loc[missing, "name_ar"] = df.loc[missing, "name"].map(ar).fillna("")
            return df
        m = re.search(r'[Uu]nknown field[^"\']*["\']([^"\']+)["\']', r.text)
        if m and m.group(1) in cols:
            cols.remove(m.group(1))
            continue
        r.raise_for_status()
    raise RuntimeError("تعذر جلب البيانات من TradingView")


def _arabic_names() -> dict:
    """أسماء الشركات بالعربي من TradingView (لو متاحة)."""
    try:
        payload = {
            "filter": [{"left": "exchange", "operation": "equal", "right": "EGX"}],
            "markets": ["egypt"], "symbols": {"query": {"types": []}, "tickers": []},
            "options": {"lang": "ar"}, "columns": ["name", "description"], "range": [0, 600],
        }
        r = requests.post(TV_URL, json=payload, headers=TV_HEADERS, timeout=30)
        out = {}
        for row in (r.json().get("data") or []):
            t, desc = row["d"][0], row["d"][1] or ""
            if re.search(r"[؀-ۿ]", desc):
                out[t] = desc
        return out
    except Exception:
        return {}


# ---------------------------------------------------------------- History
def fetch_history(ticker: str, start: date | None = None, end: date | None = None) -> pd.DataFrame:
    """تاريخ أسعار السهم من Yahoo Finance (رمز السهم + .CA)."""
    if DEMO:
        return _demo_history(ticker, start, end)
    import yfinance as yf
    start = start or (date.today() - timedelta(days=365 * 3))
    end = end or date.today() + timedelta(days=1)
    df = yf.download(f"{ticker}.CA", start=start, end=end, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index().rename(columns={"Date": "date"})
    return df[["date", "Open", "High", "Low", "Close", "Volume"]]


def price_on(ticker: str, day: date) -> tuple[date, float] | None:
    """سعر الإقفال في يوم معين (أو آخر يوم تداول قبله)."""
    h = fetch_history(ticker, day - timedelta(days=10), day + timedelta(days=1))
    if h.empty:
        return None
    h = h[pd.to_datetime(h["date"]).dt.date <= day]
    if h.empty:
        return None
    last = h.iloc[-1]
    return pd.to_datetime(last["date"]).date(), float(last["Close"])


# ---------------------------------------------------------------- News
def fetch_news(ticker: str, name_en: str = "", name_ar: str = "", limit: int = 15) -> list[dict]:
    """أخبار السهم من Google News (بتجمع من مباشر والمال وأموال الغد والبورصة وغيرهم)."""
    if DEMO:
        return _demo_news(ticker)
    import feedparser
    queries = []
    if name_ar:
        queries.append(f'"{name_ar}"')
    queries.append(f'{ticker} البورصة المصرية')
    if name_en:
        short = re.sub(r"\b(S\.?A\.?E\.?|Co\.?|Company|Holding|Group|Inc|Ltd)\b", "", name_en, flags=re.I).strip()
        queries.append(f'"{short}" Egypt')
    items, seen = [], set()
    for q in queries:
        url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(q + " when:30d")
               + "&hl=ar&gl=EG&ceid=EG:ar")
        try:
            feed = feedparser.parse(requests.get(url, timeout=15, headers={"user-agent": TV_HEADERS["user-agent"]}).content)
        except Exception:
            continue
        for e in feed.entries:
            title = e.get("title", "")
            if title in seen:
                continue
            seen.add(title)
            pub = e.get("published_parsed")
            items.append({
                "title": title,
                "link": e.get("link", ""),
                "source": (e.get("source") or {}).get("title", ""),
                "date": datetime(*pub[:6]) if pub else None,
            })
    items.sort(key=lambda x: x["date"] or datetime.min, reverse=True)
    return items[:limit]


def fetch_news_many(rows: pd.DataFrame, workers: int = 8) -> dict:
    def one(r):
        try:
            return r["name"], fetch_news(r["name"], r.get("description", ""), r.get("name_ar", ""))
        except Exception:
            return r["name"], []
    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, [r for _, r in rows.iterrows()]))


# ---------------------------------------------------------------- Score history
def save_scores(df: pd.DataFrame) -> str:
    path = os.path.join(DATA_DIR, f"scores_{date.today().isoformat()}.csv")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_score_history() -> pd.DataFrame:
    frames = []
    for f in sorted(os.listdir(DATA_DIR)):
        if f.startswith("scores_") and f.endswith(".csv"):
            d = f[7:17]
            try:
                x = pd.read_csv(os.path.join(DATA_DIR, f), usecols=["name", "score"])
                x["day"] = d
                frames.append(x)
            except Exception:
                pass
    return pd.concat(frames) if frames else pd.DataFrame(columns=["name", "score", "day"])


# ---------------------------------------------------------------- Demo data (للتجربة فقط)
def _demo_market() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    tickers = list(AR_NAMES.keys()) + [f"DEMO{i}" for i in range(40)]
    n = len(tickers)
    close = rng.uniform(2, 120, n).round(2)
    df = pd.DataFrame({
        "symbol": ["EGX:" + t for t in tickers], "name": tickers,
        "description": [f"{t} Company S.A.E" for t in tickers], "close": close,
        "change": rng.normal(0, 2, n).round(2), "volume": rng.integers(1e4, 5e7, n),
        "sector": rng.choice(["Finance", "Real Estate", "Industrials", "Consumer", "Materials"], n),
        "currency": "EGP", "market_cap_basic": rng.uniform(5e8, 4e11, n),
        "price_earnings_ttm": rng.normal(12, 8, n), "price_book_fq": rng.uniform(0.4, 5, n),
        "dividends_yield_current": rng.uniform(0, 12, n), "return_on_equity": rng.normal(15, 12, n),
        "debt_to_equity": rng.uniform(0, 3, n),
        "earnings_per_share_diluted_yoy_growth_ttm": rng.normal(20, 40, n),
        "total_revenue_yoy_growth_ttm": rng.normal(25, 30, n),
        "Recommend.All": rng.uniform(-1, 1, n), "Recommend.MA": rng.uniform(-1, 1, n),
        "Recommend.Other": rng.uniform(-1, 1, n), "RSI": rng.uniform(20, 85, n),
        "SMA50": close * rng.uniform(0.85, 1.15, n), "SMA200": close * rng.uniform(0.7, 1.3, n),
        "Perf.W": rng.normal(0, 4, n), "Perf.1M": rng.normal(2, 10, n), "Perf.3M": rng.normal(5, 20, n),
        "Perf.6M": rng.normal(10, 30, n), "Perf.Y": rng.normal(20, 40, n),
        "Volatility.M": rng.uniform(1, 8, n), "average_volume_30d_calc": rng.integers(1e4, 3e7, n),
        "price_52_week_high": close * rng.uniform(1, 1.6, n), "price_52_week_low": close * rng.uniform(0.5, 1, n),
        "recommendation_mark": np.where(rng.random(n) < 0.4, rng.uniform(1, 4, n), np.nan),
        "price_target_average": np.where(rng.random(n) < 0.4, close * rng.uniform(0.9, 1.5, n), np.nan),
    })
    df["name_ar"] = df["name"].map(AR_NAMES).fillna("")
    return df


def _demo_history(ticker, start, end):
    end = end or date.today()
    start = start or end - timedelta(days=365 * 3)
    days = pd.bdate_range(start, end)
    rng = np.random.default_rng(abs(hash(ticker)) % 2**32)
    close = 20 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, len(days))))
    return pd.DataFrame({"date": days, "Open": close, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Volume": rng.integers(1e4, 1e6, len(days))})


def _demo_news(ticker):
    t = datetime.now()
    return [
        {"title": f"توصية بشراء سهم {ticker} مع مستهدف سعري أعلى", "link": "#", "source": "تجربة", "date": t},
        {"title": f"ارتفاع أرباح {ticker} في الربع الثالث", "link": "#", "source": "تجربة", "date": t - timedelta(days=2)},
        {"title": f"تراجع سهم {ticker} مع جني الأرباح", "link": "#", "source": "تجربة", "date": t - timedelta(days=5)},
    ]
