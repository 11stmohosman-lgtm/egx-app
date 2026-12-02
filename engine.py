"""تشغيل التقييم اليومي: يجيب البيانات والأخبار، يحسب الدرجات، ويحفظها."""
from __future__ import annotations

import json
import os
from datetime import date, datetime

import pandas as pd

import config as C
import data as D
from scoring import score_market


def _news_cache_path() -> str:
    return os.path.join(D.DATA_DIR, f"news_{date.today().isoformat()}.json")


def load_or_fetch_news(market: pd.DataFrame, top_n: int | None = None, force: bool = False) -> dict:
    path = _news_cache_path()
    if os.path.exists(path) and not force:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return {k: [{**i, "date": datetime.fromisoformat(i["date"]) if i["date"] else None} for i in v]
                for k, v in raw.items()}
    top_n = top_n or C.NEWS_TOP_N
    m = market.copy()
    m["_val"] = pd.to_numeric(m["average_volume_30d_calc"], errors="coerce") * pd.to_numeric(m["close"], errors="coerce")
    top = m.sort_values("_val", ascending=False).head(top_n)
    news = D.fetch_news_many(top)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: [{**i, "date": i["date"].isoformat() if i["date"] else None} for i in v]
                   for k, v in news.items()}, f, ensure_ascii=False)
    return news


def run_daily(with_news: bool = True, **score_kwargs) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    market = D.fetch_market()
    news = load_or_fetch_news(market) if with_news else {}
    scored = score_market(market, news, **score_kwargs)
    D.save_scores(scored)
    return market, scored, news


def score_changes(scored: pd.DataFrame) -> pd.DataFrame:
    """فرق الدرجة عن آخر يوم محفوظ قبل النهارده."""
    hist = D.load_score_history()
    prev_days = sorted(d for d in hist["day"].unique() if d < date.today().isoformat())
    if not prev_days:
        scored["score_change"] = pd.NA
        return scored
    prev = hist[hist["day"] == prev_days[-1]].set_index("name")["score"]
    scored["score_change"] = (scored["score"] - scored["name"].map(prev)).round(1)
    return scored
