"""حساب درجة كل سهم من 100 وقرار شراء / احتفظ / بيع."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import config as C


def _rank(s: pd.Series, higher_better: bool = True) -> pd.Series:
    """ترتيب مئوي من 0 لـ 100 بين كل أسهم السوق (القيم الناقصة تفضل ناقصة)."""
    s = pd.to_numeric(s, errors="coerce")
    return (s if higher_better else -s).rank(pct=True) * 100


def _mean(parts: list[pd.Series]) -> pd.Series:
    return pd.concat(parts, axis=1).mean(axis=1, skipna=True)


def news_sentiment(items: list[dict]) -> tuple[float, int, int]:
    """(درجة من 0 لـ 100, عدد أخبار الخبراء, عدد الأخبار) — الأحدث وزنه أكبر."""
    if not items:
        return np.nan, 0, 0
    now = datetime.now()
    total, wsum, experts = 0.0, 0.0, 0
    for it in items:
        t = it["title"]
        pos = sum(w in t for w in C.POSITIVE_WORDS)
        neg = sum(w in t for w in C.NEGATIVE_WORDS)
        if any(w in t for w in C.EXPERT_WORDS):
            experts += 1
            pos += 1 if pos >= neg else 0
        age = (now - it["date"]).days if it.get("date") else 15
        w = 1.0 if age <= 7 else 0.6 if age <= 30 else 0.3
        total += w * np.sign(pos - neg)
        wsum += w
    return float(50 + 50 * total / wsum) if wsum else np.nan, experts, len(items)


def score_market(df: pd.DataFrame, news: dict | None = None, weights: dict | None = None,
                 buy_th: float | None = None, sell_th: float | None = None,
                 min_value: float | None = None) -> pd.DataFrame:
    weights = weights or C.WEIGHTS
    buy_th = C.BUY_THRESHOLD if buy_th is None else buy_th
    sell_th = C.SELL_THRESHOLD if sell_th is None else sell_th
    min_value = C.MIN_DAILY_VALUE_EGP if min_value is None else min_value
    d = df.copy()
    num = lambda c: pd.to_numeric(d.get(c), errors="coerce")

    # ---- القيمة والجودة
    pe = num("price_earnings_ttm")
    pe_score = _rank(pe.where(pe > 0), higher_better=False)
    pe_score = pe_score.where(~(pe <= 0), 10)  # شركة خسرانة
    sector_pe = pe.where(pe > 0).groupby(d["sector"]).transform("median")
    pe_vs_sector = _rank((pe / sector_pe).where(pe > 0), higher_better=False)
    d["s_value_quality"] = _mean([
        pe_score, pe_vs_sector,
        _rank(num("price_book_fq").where(num("price_book_fq") > 0), higher_better=False),
        _rank(num("return_on_equity")),
        _rank(num("debt_to_equity"), higher_better=False),
        _rank(num("earnings_per_share_diluted_yoy_growth_ttm")),
        _rank(num("total_revenue_yoy_growth_ttm")),
    ])

    # ---- التوزيعات
    d["s_dividends"] = _rank(num("dividends_yield_current").fillna(0))

    # ---- الفني والزخم
    close = num("close")
    rsi = num("RSI")
    rsi_score = pd.Series(np.select(
        [rsi < 30, rsi < 40, rsi <= 65, rsi <= 75], [45, 60, 85, 55], 25), index=d.index).where(rsi.notna())
    d["s_technical"] = _mean([
        (num("Recommend.All") + 1) * 50,
        pd.Series(np.where(close > num("SMA50"), 80, 25), index=d.index).where(num("SMA50").notna()),
        pd.Series(np.where(close > num("SMA200"), 80, 25), index=d.index).where(num("SMA200").notna()),
        rsi_score,
        _rank(num("Perf.1M")), _rank(num("Perf.3M")), _rank(num("Perf.6M")),
    ])

    # ---- السيولة والمخاطرة
    d["daily_value"] = num("average_volume_30d_calc") * close
    d["s_liquidity_risk"] = _mean([
        _rank(d["daily_value"]), _rank(d["daily_value"]),
        _rank(num("Volatility.M"), higher_better=False),
    ])

    # ---- الخبراء والأخبار
    rec = num("recommendation_mark")             # 1 = شراء قوي ... 5 = بيع قوي
    analyst = ((5 - rec) / 4 * 100).where(rec.notna())
    upside = (num("price_target_average") / close - 1) * 100
    d["upside_pct"] = upside
    upside_score = upside.clip(-20, 40).add(20).div(60).mul(100)
    sent, exp_cnt, news_cnt = [], [], []
    for t in d["name"]:
        s, e, n = news_sentiment((news or {}).get(t, []))
        sent.append(s); exp_cnt.append(e); news_cnt.append(n)
    d["news_score"], d["expert_news"], d["news_count"] = sent, exp_cnt, news_cnt
    d["s_experts_news"] = _mean([analyst, analyst, upside_score, d["news_score"]])

    # ---- الدرجة النهائية (لو مجموعة ناقصة، الوزن يتوزع على الباقي)
    groups = list(weights)
    # كل مجموعة تتحول لترتيب مئوي بين أسهم السوق عشان الدرجات تبقى واضحة ومش متكدسة حوالين 50
    for g in groups:
        d[f"s_{g}"] = _rank(d[f"s_{g}"]).round(1)
    S = d[[f"s_{g}" for g in groups]]
    W = pd.DataFrame({f"s_{g}": weights[g] for g in groups}, index=d.index).where(S.notna())
    d["score"] = ((S * W).sum(axis=1) / W.sum(axis=1)).round(1)
    d["coverage"] = (W.sum(axis=1) / sum(weights.values()) * 100).round(0)

    liquid = d["daily_value"].fillna(0) >= min_value
    d["decision"] = np.select(
        [(d["score"] >= buy_th) & liquid, d["score"] < sell_th], ["شراء", "بيع"], "احتفظ")
    d.loc[(d["score"] >= buy_th) & ~liquid, "decision"] = "احتفظ (سيولة ضعيفة)"
    return d.sort_values("score", ascending=False).reset_index(drop=True)


def expert_picks(d: pd.DataFrame, top: int = 20) -> pd.DataFrame:
    """أسهم عليها رأي إيجابي من المحللين أو أخبار توصيات."""
    rec = pd.to_numeric(d["recommendation_mark"], errors="coerce")
    mask = (rec <= 2.2) | (d["upside_pct"] >= 15) | (d["expert_news"] > 0)
    x = d[mask].copy()
    x["expert_rank"] = (
        ((5 - rec.fillna(3)) / 4 * 40)
        + d["upside_pct"].clip(-10, 50).fillna(0) * 0.8
        + d["expert_news"] * 6
        + d["score"] * 0.3
    )[mask]
    return x.sort_values("expert_rank", ascending=False).head(top)


def explain(row: pd.Series) -> list[str]:
    """أسباب مبسطة للدرجة."""
    out = []
    g = lambda k: row.get(k)
    if pd.notna(g("price_earnings_ttm")):
        pe = g("price_earnings_ttm")
        out.append(f"مكرر الربحية {pe:.1f}" + (" (الشركة خسرانة)" if pe <= 0 else ""))
    if pd.notna(g("dividends_yield_current")) and g("dividends_yield_current") > 0:
        out.append(f"عائد التوزيعات {g('dividends_yield_current'):.1f}%")
    if pd.notna(g("SMA200")) and pd.notna(g("close")):
        out.append("السعر فوق متوسط 200 يوم" if g("close") > g("SMA200") else "السعر تحت متوسط 200 يوم")
    if pd.notna(g("RSI")):
        r = g("RSI")
        out.append(f"القوة النسبية {r:.0f}" + (" (تشبع شراء)" if r > 70 else " (تشبع بيع)" if r < 30 else ""))
    if pd.notna(g("Perf.3M")):
        out.append(f"أداء آخر 3 شهور {g('Perf.3M'):+.1f}%")
    if pd.notna(g("recommendation_mark")):
        m = g("recommendation_mark")
        lbl = "شراء قوي" if m <= 1.5 else "شراء" if m <= 2.5 else "محايد" if m <= 3.5 else "بيع"
        out.append(f"إجماع المحللين: {lbl}")
    if pd.notna(g("upside_pct")):
        out.append(f"المستهدف السعري للمحللين {g('upside_pct'):+.1f}% عن السعر الحالي")
    if g("expert_news"):
        out.append(f"{int(g('expert_news'))} خبر فيه توصية أو مستهدف آخر 30 يوم")
    return out
