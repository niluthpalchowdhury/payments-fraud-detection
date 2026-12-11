"""Fraud monitoring dashboard. Run: streamlit run app/streamlit_app.py"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from src.common import MODELS, PROC

st.set_page_config(page_title="Fraud monitor", layout="wide")

need = [PROC / "scored.parquet", PROC / "reasons.parquet", PROC / "features.parquet", MODELS / "thresholds.json"]
if any(not p.exists() for p in need):
    st.error("Model outputs not found. Run run_all.sh first.")
    st.stop()

BANDS = ["Approve", "Step-up (OTP)", "Review / hold"]
COLORS = ["#8fb8a8", "#e0a458", "#c0504d"]
BAND_SCALE = alt.Scale(domain=BANDS, range=COLORS)
INK = "#1c2530"

st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; max-width: 1280px;}
    [data-testid="stMetric"] {background: #fff; border: 1px solid #e3e5e0; border-radius: 6px; padding: 14px 16px;}
    [data-testid="stMetricLabel"] p {font-size: 0.78rem; color: #5b6770; text-transform: uppercase; letter-spacing: .04em;}
    [data-testid="stMetricValue"] {font-size: 1.7rem; font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load():
    sc = pd.read_parquet(PROC / "scored.parquet")
    sc = sc[sc.split == "test"].merge(pd.read_parquet(PROC / "reasons.parquet"), on="txn_id", how="left")
    sc["fraud_type"] = sc.fraud_type.fillna("none")
    sc["week"] = sc.txn_ts.dt.to_period("W").dt.start_time
    sc["flagged"] = sc.band != "Approve"
    return sc


@st.cache_data
def history():
    cols = ["txn_id", "customer_id", "txn_ts", "amount_inr", "category", "channel", "status"]
    return pd.read_parquet(PROC / "features.parquet", columns=cols)


def style(chart, h=260):
    return (chart.properties(height=h)
            .configure_view(strokeWidth=0)
            .configure_axis(grid=True, gridColor="#e6e8e3", domain=False, tickColor="#e6e8e3", labelColor="#5b6770", titleColor="#5b6770", labelFontSize=11, titleFontSize=11)
            .configure_title(anchor="start", fontSize=13, color=INK, fontWeight=600, offset=10)
            .configure_legend(orient="top", title=None, labelFontSize=11, symbolType="square"))


sc = load()
th = json.load(open(MODELS / "thresholds.json"))
fraud = sc[sc.is_fraud == 1]

overview, alerts = st.tabs(["Overview", "Alerts"])

with overview:
    k = st.columns(5)
    k[0].metric("Transactions", f"{len(sc):,}")
    k[1].metric("Fraud rate", f"{100 * sc.is_fraud.mean():.2f}%")
    k[2].metric("Fraud flagged", f"{100 * fraud.flagged.mean():.1f}%")
    k[3].metric("Sent to review", f"{100 * (sc.band == 'Review / hold').mean():.2f}%")
    k[4].metric("OTP step-up", f"{100 * (sc.band == 'Step-up (OTP)').mean():.2f}%")
    st.write("")

    a, b = st.columns([3, 2])
    wk = sc.groupby("week").agg(n=("is_fraud", "size"), fraud=("is_fraud", "sum"), caught=("flagged", lambda s: 0)).reset_index()
    wk["caught"] = sc[sc.is_fraud == 1].groupby("week").flagged.mean().reindex(wk.week).values
    wk["fraud_rate"] = wk.fraud / wk.n
    wk = wk.iloc[1:-1] if len(wk) > 4 else wk
    base = alt.Chart(wk).encode(x=alt.X("week:T", title=None, axis=alt.Axis(format="%b %d")))
    rate = base.mark_area(color="#d9dfe6", line={"color": "#9aa7b4"}).encode(
        y=alt.Y("fraud_rate:Q", title="Fraud rate", axis=alt.Axis(format=".1%")), tooltip=[alt.Tooltip("week:T"), alt.Tooltip("fraud_rate:Q", format=".2%")])
    capt = base.mark_line(color="#1f4e79", strokeWidth=2.5, point=alt.OverlayMarkDef(filled=True, size=45)).encode(
        y=alt.Y("caught:Q", title="Fraud flagged", axis=alt.Axis(format=".0%", orient="right"), scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("week:T"), alt.Tooltip("caught:Q", format=".1%", title="flagged")])
    a.altair_chart(style(alt.layer(rate, capt).resolve_scale(y="independent").properties(title="Weekly fraud rate (area) and share of fraud flagged (line)"), 280), width="stretch")

    bd = pd.concat([
        (sc.band.value_counts(normalize=True).rename("share").reset_index().assign(kind="Transactions")),
        (fraud.band.value_counts(normalize=True).rename("share").reset_index().assign(kind="Fraud")),
    ])
    bar = alt.Chart(bd).mark_bar(size=34).encode(
        y=alt.Y("kind:N", title=None, sort=["Transactions", "Fraud"]),
        x=alt.X("share:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("band:N", scale=BAND_SCALE, sort=BANDS),
        order=alt.Order("band:N", sort="ascending"),
        tooltip=["kind", "band", alt.Tooltip("share:Q", format=".2%")])
    b.altair_chart(style(bar.properties(title="Where volume and fraud end up"), 280), width="stretch")

    c, d = st.columns(2)
    ft = fraud.groupby("fraud_type").agg(n=("flagged", "size"), flagged=("flagged", "mean"), avg_amount=("amount_inr", "mean")).reset_index()
    ft["fraud_type"] = ft.fraud_type.str.replace("_", " ")
    fch = alt.Chart(ft).mark_bar(color="#1f4e79", cornerRadiusEnd=2).encode(
        y=alt.Y("fraud_type:N", sort="-x", title=None),
        x=alt.X("flagged:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=["fraud_type", alt.Tooltip("flagged:Q", format=".1%"), alt.Tooltip("n:Q", title="cases", format=","), alt.Tooltip("avg_amount:Q", title="avg amount (INR)", format=",.0f")])
    lbl = fch.mark_text(align="left", dx=4, color=INK, fontSize=11).encode(text=alt.Text("flagged:Q", format=".0%"))
    c.altair_chart(style((fch + lbl).properties(title="Share of each fraud type flagged"), 260), width="stretch")

    sc["bucket"] = pd.cut(sc.p, [0, .001, .003, .01, .03, .1, .3, .6, .9, 1.0001], include_lowest=True)
    cal = sc.groupby("bucket", observed=True).agg(predicted=("p", "mean"), observed=("is_fraud", "mean"), n=("is_fraud", "size")).reset_index(drop=True)
    cal = cal[cal.observed > 0]
    diag = alt.Chart(pd.DataFrame({"v": [1e-4, 1]})).mark_line(color="#9aa7b4", strokeDash=[4, 4]).encode(
        x=alt.X("v:Q", scale=alt.Scale(type="log", domain=[1e-4, 1])), y=alt.Y("v:Q", scale=alt.Scale(type="log", domain=[1e-4, 1])))
    pts = alt.Chart(cal).mark_circle(color="#1f4e79", opacity=.9).encode(
        x=alt.X("predicted:Q", scale=alt.Scale(type="log", domain=[1e-4, 1]), title="Predicted probability", axis=alt.Axis(format="%", values=[.0001,.001,.01,.1,1], grid=False)),
        y=alt.Y("observed:Q", scale=alt.Scale(type="log", domain=[1e-4, 1]), title="Observed fraud rate", axis=alt.Axis(format="%", values=[.0001,.001,.01,.1,1], grid=False)),
        size=alt.Size("n:Q", legend=None, scale=alt.Scale(range=[40, 400])),
        tooltip=[alt.Tooltip("predicted:Q", format=".2%"), alt.Tooltip("observed:Q", format=".2%"), alt.Tooltip("n:Q", format=",")])
    d.altair_chart(style((diag + pts).properties(title="Predicted vs observed fraud rate"), 260), width="stretch")

    e, f = st.columns(2)
    hm = sc.groupby(["category", "payment_method"]).agg(n=("is_fraud", "size"), rate=("is_fraud", "mean")).reset_index()
    hm = hm[hm.n >= 300]
    heat = alt.Chart(hm).mark_rect().encode(
        x=alt.X("payment_method:N", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=False, labelFontSize=9)), y=alt.Y("category:N", title=None, axis=alt.Axis(labelOverlap=False)),
        color=alt.Color("rate:Q", title=None, scale=alt.Scale(scheme="oranges"), legend=alt.Legend(format=".1%", orient="right")),
        tooltip=["category", "payment_method", alt.Tooltip("rate:Q", format=".2%"), alt.Tooltip("n:Q", format=",")])
    e.altair_chart(style(heat.properties(title="Fraud rate by category and payment method"), 360), width="stretch")

    hr = sc.assign(hour=sc.txn_ts.dt.hour).groupby("hour").agg(n=("is_fraud", "size"), rate=("is_fraud", "mean")).reset_index()
    hch = alt.Chart(hr).mark_bar(color="#c0504d", opacity=.85).encode(
        x=alt.X("hour:O", title="Hour of day", axis=alt.Axis(labelAngle=0)), y=alt.Y("rate:Q", title=None, axis=alt.Axis(format=".1%")),
        tooltip=["hour", alt.Tooltip("rate:Q", format=".2%"), alt.Tooltip("n:Q", format=",")])
    f.altair_chart(style(hch.properties(title="Fraud rate by hour"), 360), width="stretch")

    mon = ROOT / "reports" / "monitoring_by_month.csv"
    if mon.exists():
        m = pd.read_csv(mon)
        m["month"] = m["month"].astype(str)
        m = m[m.month >= str(sc.txn_ts.min())[:7]]
        g, h_ = st.columns(2)
        pr = alt.Chart(m).mark_line(color="#1f4e79", strokeWidth=2.5, point=alt.OverlayMarkDef(filled=True, size=60)).encode(
            x=alt.X("month:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("PR-AUC:Q", scale=alt.Scale(domain=[0.6, 1]), title=None),
            tooltip=["month", alt.Tooltip("PR-AUC:Q", format=".3f")])
        g.altair_chart(style(pr.properties(title="PR-AUC by month"), 220), width="stretch")
        rc = alt.Chart(m).mark_line(color="#c0504d", strokeWidth=2.5, point=alt.OverlayMarkDef(filled=True, size=60)).encode(
            x=alt.X("month:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("recall of band≥step-up %:Q", scale=alt.Scale(domain=[60, 100]), title=None),
            tooltip=["month", alt.Tooltip("recall of band≥step-up %:Q", format=".1f")])
        h_.altair_chart(style(rc.properties(title="Recall of flagged bands, % (by month)"), 220), width="stretch")

with alerts:
    f = st.columns([2, 2, 2, 1])
    bands = f[0].multiselect("Decision", BANDS[1:], default=BANDS[1:], placeholder="Decision")
    cats = f[1].multiselect("Category", sorted(sc.category.unique()), placeholder="Category")
    min_amt = f[2].number_input("Minimum amount (₹)", 0, 500000, 0, 500)
    top = f[3].selectbox("Rows shown", [100, 250, 500])

    q = sc[sc.band.isin(bands) & (sc.amount_inr >= min_amt)]
    if cats:
        q = q[q.category.isin(cats)]
    q = q.sort_values("p", ascending=False).head(top).reset_index(drop=True)

    left, right = st.columns([3, 2])
    view = q[["txn_ts", "amount_inr", "category", "payment_method", "p", "band"]].rename(
        columns={"txn_ts": "Time", "amount_inr": "Amount", "category": "Category", "payment_method": "Method", "p": "Fraud probability", "band": "Decision"})
    with left:
        ev = st.dataframe(
            view, hide_index=True, height=520, on_select="rerun", selection_mode="single-row", width="stretch",
            column_config={
                "Time": st.column_config.DatetimeColumn(format="DD MMM, HH:mm"),
                "Amount": st.column_config.NumberColumn(format="₹%d"),
                "Fraud probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
            })
    sel = ev.selection.rows[0] if ev.selection.rows else 0
    with right:
        if len(q) == 0:
            st.write("No alerts match these filters.")
        else:
            r = q.iloc[sel]
            top_l, top_r = st.columns(2)
            top_l.metric("Fraud probability", f"{r.p:.1%}")
            top_r.metric("Amount", f"₹{r.amount_inr:,.0f}")
            st.markdown(f"**{r.band}** · {r.payment_method.replace('_', ' ').title()} · {r.channel.replace('_', ' ').title()} · {r.category.replace('_', ' ')}")
            reasons = [x for x in str(r.reasons).split(" · ") if x and x != "None"]
            st.markdown("\n".join(f"- {x}" for x in reasons) if reasons else "- Several mild signals, none dominant")
            h = history()
            h = h[(h.customer_id == r.customer_id) & (h.txn_ts <= r.txn_ts)].tail(40)
            h = h.assign(current=h.txn_id == r.txn_id)
            sc_h = alt.Chart(h).mark_circle(opacity=.85).encode(
                x=alt.X("txn_ts:T", title=None, axis=alt.Axis(format="%d %b")),
                y=alt.Y("amount_inr:Q", scale=alt.Scale(type="symlog"), title=None, axis=alt.Axis(format=",.0f")),
                color=alt.condition("datum.current", alt.value("#c0504d"), alt.value("#9aa7b4")),
                size=alt.condition("datum.current", alt.value(220), alt.value(60)),
                tooltip=[alt.Tooltip("txn_ts:T"), alt.Tooltip("amount_inr:Q", format=",.0f"), "category", "channel", "status"])
            st.altair_chart(style(sc_h.properties(title="Customer's recent amounts"), 200), width="stretch")
