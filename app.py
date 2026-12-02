"""مساعد الأسهم المصرية — الواجهة. للتشغيل: streamlit run app.py"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as C
import data as D
import engine as E
from scoring import expert_picks, explain, score_market

st.set_page_config(page_title="مساعد الأسهم المصرية", page_icon="📈", layout="wide")
st.markdown("""
<style>
html, body, [class*="css"], .stMarkdown, .stText, p, h1, h2, h3, h4, label, li {direction: rtl; text-align: right;}
section[data-testid="stSidebar"] {direction: rtl;}
div[data-testid="stMetricValue"] {direction: ltr; text-align: right;}
.buy {color:#0a8a3a;font-weight:700} .sell {color:#c62828;font-weight:700} .hold {color:#b26a00;font-weight:700}
</style>""", unsafe_allow_html=True)

DECISION_COLORS = {"شراء": "#d7f5e1", "بيع": "#fbdada", "احتفظ": "#fff1cf", "احتفظ (سيولة ضعيفة)": "#f1f1f1"}

COLS_AR = {
    "name": "الرمز", "name_ar": "الاسم", "description": "الشركة", "close": "السعر", "change": "التغير %",
    "score": "الدرجة", "score_change": "تغير الدرجة", "decision": "القرار", "sector": "القطاع",
    "s_value_quality": "القيمة والجودة", "s_dividends": "التوزيعات", "s_technical": "الفني والزخم",
    "s_liquidity_risk": "السيولة والمخاطرة", "s_experts_news": "الخبراء والأخبار",
    "upside_pct": "المستهدف %", "expert_news": "أخبار توصيات", "daily_value": "قيمة التداول اليومية",
    "coverage": "اكتمال البيانات %",
}


# ------------------------------------------------------------------ data (cached)
@st.cache_data(ttl=300, show_spinner="بجيب أسعار كل أسهم البورصة...")
def get_market():
    return D.fetch_market()


@st.cache_data(ttl=3600, show_spinner="بجيب الأخبار لأكتر الأسهم سيولة (أول مرة في اليوم بتاخد دقيقة أو اتنين)...")
def get_news(_market, key):
    return E.load_or_fetch_news(_market)


@st.cache_data(ttl=1800, show_spinner=False)
def get_stock_news(t, en, ar):
    return D.fetch_news(t, en, ar, limit=20)


@st.cache_data(ttl=3600, show_spinner="بجيب تاريخ السعر...")
def get_history(t, start, end):
    return D.fetch_history(t, start, end)


# ------------------------------------------------------------------ sidebar settings
st.sidebar.title("📈 مساعد الأسهم المصرية")
page = st.sidebar.radio("الصفحة", ["لوحة السوق", "سهم معين", "ترشيحات الخبراء", "تقرير اليوم", "الإعدادات"])
if D.DEMO:
    st.sidebar.warning("وضع التجربة: البيانات وهمية")

if "weights" not in st.session_state:
    st.session_state.weights = dict(C.WEIGHTS)
    st.session_state.buy_th = C.BUY_THRESHOLD
    st.session_state.sell_th = C.SELL_THRESHOLD
    st.session_state.min_value = C.MIN_DAILY_VALUE_EGP

if st.sidebar.button("🔄 تحديث البيانات الآن"):
    st.cache_data.clear()
    st.rerun()

try:
    market = get_market()
except Exception as ex:
    st.error(f"مقدرتش أجيب البيانات من TradingView. اتأكد من النت وجرب تاني.\n\n{ex}")
    st.stop()

with_news = st.sidebar.checkbox("ضم الأخبار في التقييم", value=True)
news = get_news(market, date.today().isoformat()) if with_news else {}
scored = score_market(market, news, weights=st.session_state.weights, buy_th=st.session_state.buy_th,
                      sell_th=st.session_state.sell_th, min_value=st.session_state.min_value)
D.save_scores(scored)
scored = E.score_changes(scored)
st.sidebar.caption(f"عدد الأسهم: {len(scored)} — الأسعار متأخرة حوالي 15 دقيقة")
st.sidebar.caption("الأداة دي بتنفذ قواعد انت حددتها، ومش توصية استثمارية. القرار الأخير ليك.")


def color_decision(v):
    return f"background-color: {DECISION_COLORS.get(v, '')}"


def show_table(df, cols, height=600):
    x = df[[c for c in cols if c in df.columns]].rename(columns=COLS_AR)
    fmt = {COLS_AR[c]: "{:.1f}" for c in cols if c in ("score", "score_change", "change", "upside_pct",
           "s_value_quality", "s_dividends", "s_technical", "s_liquidity_risk", "s_experts_news")}
    fmt.update({"السعر": "{:.2f}", "قيمة التداول اليومية": "{:,.0f}"})
    for c in x.columns:
        if c in fmt:
            x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.astype(object).where(x.notna(), None)
    sty = x.style.format({k: v for k, v in fmt.items() if k in x.columns}, na_rep="—")
    sty = sty.format(lambda v: "—" if v is None else v,
                     subset=[c for c in x.columns if c not in fmt])
    if "القرار" in x.columns:
        sty = sty.map(color_decision, subset=["القرار"])
    st.dataframe(sty, width="stretch", height=height, hide_index=True)


def stock_label(r):
    return f"{r['name']} — {r['name_ar'] or r['description']}"


# ------------------------------------------------------------------ pages
if page == "لوحة السوق":
    st.header("لوحة السوق — درجة كل سهم النهارده")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("شراء", int((scored["decision"] == "شراء").sum()))
    c2.metric("احتفظ", int(scored["decision"].str.startswith("احتفظ").sum()))
    c3.metric("بيع", int((scored["decision"] == "بيع").sum()))
    c4.metric("متوسط درجة السوق", f"{scored['score'].mean():.1f}")

    f1, f2, f3 = st.columns([1, 1, 2])
    dec = f1.multiselect("القرار", ["شراء", "احتفظ", "احتفظ (سيولة ضعيفة)", "بيع"])
    sec = f2.multiselect("القطاع", sorted(scored["sector"].dropna().unique()))
    q = f3.text_input("دوّر باسم أو رمز")
    v = scored
    if dec: v = v[v["decision"].isin(dec)]
    if sec: v = v[v["sector"].isin(sec)]
    if q:
        ql = q.lower()
        v = v[v["name"].str.lower().str.contains(ql) | v["name_ar"].str.contains(q) |
              v["description"].str.lower().str.contains(ql)]
    show_table(v, ["name", "name_ar", "close", "change", "score", "score_change", "decision",
                   "s_value_quality", "s_dividends", "s_technical", "s_liquidity_risk",
                   "s_experts_news", "upside_pct", "sector", "coverage"])
    st.download_button("⬇️ تحميل الجدول Excel/CSV", v.to_csv(index=False).encode("utf-8-sig"),
                       f"egx_scores_{date.today()}.csv", "text/csv")

elif page == "سهم معين":
    labels = {stock_label(r): r["name"] for _, r in scored.iterrows()}
    choice = st.selectbox("اختار السهم (اكتب الاسم أو الرمز)", list(labels))
    t = labels[choice]
    row = scored[scored["name"] == t].iloc[0]
    st.header(choice)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("السعر الآن (متأخر ~15 دقيقة)", f"{row['close']:.2f}", f"{row['change']:+.2f}%")
    c2.metric("الدرجة", f"{row['score']:.1f} / 100",
              None if pd.isna(row.get("score_change")) else f"{row['score_change']:+.1f}")
    c3.markdown(f"### القرار: <span class='{ {'شراء':'buy','بيع':'sell'}.get(row['decision'],'hold') }'>{row['decision']}</span>",
                unsafe_allow_html=True)
    c4.metric("اكتمال البيانات", f"{row['coverage']:.0f}%")

    st.subheader("ليه الدرجة دي؟")
    left, right = st.columns([1, 1])
    parts = pd.DataFrame({"المجموعة": [C.GROUP_NAMES_AR[g] for g in st.session_state.weights],
                          "الدرجة": [row.get(f"s_{g}") for g in st.session_state.weights]})
    fig = go.Figure(go.Bar(x=parts["الدرجة"], y=parts["المجموعة"], orientation="h",
                           marker_color=["#0a8a3a" if (s or 0) >= 60 else "#b26a00" if (s or 0) >= 40 else "#c62828"
                                         for s in parts["الدرجة"]]))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), xaxis_range=[0, 100])
    left.plotly_chart(fig, width="stretch")
    right.markdown("\n".join(f"- {x}" for x in explain(row)) or "مفيش بيانات كفاية")

    st.subheader("السعر في أي يوم")
    d1, d2 = st.columns([1, 2])
    day = d1.date_input("اختار التاريخ", value=date.today() - timedelta(days=30),
                        min_value=date(2005, 1, 1), max_value=date.today())
    try:
        p = D.price_on(t, day)
        d2.metric(f"سعر الإقفال يوم {p[0]}" if p else "مفيش بيانات للتاريخ ده",
                  f"{p[1]:.2f}" if p else "—",
                  f"{(row['close'] / p[1] - 1) * 100:+.1f}% لحد النهارده" if p else None)
    except Exception as ex:
        d2.warning(f"مقدرتش أجيب السعر التاريخي: {ex}")

    period = st.radio("الفترة", ["3 شهور", "سنة", "3 سنين", "5 سنين"], horizontal=True, index=1)
    days = {"3 شهور": 92, "سنة": 365, "3 سنين": 1095, "5 سنين": 1826}[period]
    try:
        h = get_history(t, date.today() - timedelta(days=days + 300), date.today() + timedelta(days=1))
    except Exception:
        h = pd.DataFrame()
    if h.empty:
        st.info("مفيش تاريخ أسعار متاح للسهم ده من المصدر.")
    else:
        h["SMA50"] = h["Close"].rolling(50).mean()
        h["SMA200"] = h["Close"].rolling(200).mean()
        h = h[pd.to_datetime(h["date"]) >= pd.Timestamp(date.today() - timedelta(days=days))]
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=h["date"], open=h["Open"], high=h["High"], low=h["Low"],
                                     close=h["Close"], name="السعر"))
        fig.add_trace(go.Scatter(x=h["date"], y=h["SMA50"], name="متوسط 50", line=dict(width=1.5)))
        fig.add_trace(go.Scatter(x=h["date"], y=h["SMA200"], name="متوسط 200", line=dict(width=1.5)))
        fig.update_layout(height=450, xaxis_rangeslider_visible=False, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")

    hist = D.load_score_history()
    hs = hist[hist["name"] == t]
    if len(hs) > 1:
        st.subheader("تاريخ الدرجة")
        st.line_chart(hs.set_index("day")["score"])

    st.subheader("آراء الخبراء والأخبار")
    a1, a2 = st.columns(2)
    rec = row.get("recommendation_mark")
    a1.metric("إجماع المحللين على TradingView",
              "—" if pd.isna(rec) else ("شراء قوي" if rec <= 1.5 else "شراء" if rec <= 2.5 else "محايد" if rec <= 3.5 else "بيع"))
    a2.metric("متوسط المستهدف السعري",
              "—" if pd.isna(row.get("price_target_average")) else f"{row['price_target_average']:.2f}",
              None if pd.isna(row.get("upside_pct")) else f"{row['upside_pct']:+.1f}%")
    items = get_stock_news(t, row["description"], row["name_ar"])
    if not items:
        st.info("مفيش أخبار حديثة للسهم ده.")
    for it in items:
        star = "⭐ " if any(w in it["title"] for w in C.EXPERT_WORDS) else ""
        dt = it["date"].strftime("%Y-%m-%d") if it.get("date") else ""
        st.markdown(f"- {star}[{it['title']}]({it['link']}) — {it['source']} {dt}")
    st.caption("⭐ = خبر فيه توصية أو مستهدف سعري أو رأي محلل")

elif page == "ترشيحات الخبراء":
    st.header("الأسهم اللي الخبراء شايفين إنها ممكن تطلع")
    st.caption("مبنية على إجماع المحللين ومستهدفاتهم على TradingView + أخبار التوصيات آخر 30 يوم + درجتك. "
               "التغطية بتاعة المحللين في السوق المصري محدودة وأغلبها على الأسهم الكبيرة.")
    picks = expert_picks(scored)
    if picks.empty:
        st.info("مفيش ترشيحات النهارده.")
    else:
        show_table(picks, ["name", "name_ar", "close", "upside_pct", "expert_news", "score", "decision", "sector"], 500)
        for _, r in picks.head(10).iterrows():
            with st.expander(stock_label(r)):
                st.markdown("\n".join(f"- {x}" for x in explain(r)))
                for it in news.get(r["name"], [])[:5]:
                    if any(w in it["title"] for w in C.EXPERT_WORDS):
                        st.markdown(f"- ⭐ [{it['title']}]({it['link']}) — {it['source']}")

elif page == "تقرير اليوم":
    st.header(f"تقرير {date.today():%Y-%m-%d}")
    buys = scored[scored["decision"] == "شراء"].head(15)
    sells = scored[scored["decision"] == "بيع"].sort_values("score").head(15)
    st.subheader(f"🟢 أعلى أسهم شراء ({len(scored[scored['decision']=='شراء'])})")
    show_table(buys, ["name", "name_ar", "close", "score", "score_change", "upside_pct", "sector"], 400)
    if scored["score_change"].notna().any():
        st.subheader("📈 أكبر تحسن في الدرجة عن آخر يوم")
        show_table(scored.sort_values("score_change", ascending=False).head(10),
                   ["name", "name_ar", "score", "score_change", "decision"], 300)
        st.subheader("📉 أكبر تراجع في الدرجة")
        show_table(scored.sort_values("score_change").head(10),
                   ["name", "name_ar", "score", "score_change", "decision"], 300)
    st.subheader("🔴 أضعف الأسهم (بيع)")
    show_table(sells, ["name", "name_ar", "close", "score", "score_change", "sector"], 400)
    st.subheader("⭐ ترشيحات الخبراء")
    show_table(expert_picks(scored, 10), ["name", "name_ar", "upside_pct", "expert_news", "score", "decision"], 300)

elif page == "الإعدادات":
    st.header("الإعدادات")
    st.write("غيّر الأوزان والحدود وشوف الدرجات بتتغير إزاي. التغيير هنا للجلسة دي بس؛ "
             "عشان تثبته عدّل ملف config.py.")
    w = {}
    for g, name in C.GROUP_NAMES_AR.items():
        w[g] = st.slider(name, 0, 50, int(st.session_state.weights[g]))
    st.caption(f"مجموع الأوزان: {sum(w.values())} (مش لازم يبقى 100، النظام بيحسب النسبة)")
    b = st.slider("حد الشراء (الدرجة دي فأكتر)", 50, 95, int(st.session_state.buy_th))
    s = st.slider("حد البيع (أقل من الدرجة دي)", 10, 60, int(st.session_state.sell_th))
    mv = st.number_input("أقل قيمة تداول يومية للشراء (جنيه)", 0, 100_000_000, int(st.session_state.min_value), 500_000)
    if st.button("تطبيق"):
        st.session_state.weights, st.session_state.buy_th = w, b
        st.session_state.sell_th, st.session_state.min_value = s, mv
        st.rerun()
