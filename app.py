"""Dashboard: วิวัฒนาการ CPU Process Node (Streamlit).  Run: streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analysis as A

st.set_page_config(page_title="CPU Process Node Dashboard", page_icon="🔬", layout="wide")
COLORS = {"Intel": "#0071c5", "TSMC": "#d62728", "Samsung": "#2ca02c"}


@st.cache_data
def load():
    nodes = A.load_clean("data/cpu_process_nodes.csv")
    tx = pd.read_csv("data/cpu_transistor_counts.csv")
    return nodes, tx


nodes, tx = load()
rec = A.record_series(nodes)
a, b = A.fit_loglinear(rec.year, rec.nm)

# ---------------- Sidebar filters ----------------
st.sidebar.header("ตัวกรอง")
foundries = st.sidebar.multiselect("ผู้ผลิต", sorted(nodes.foundry.unique()), default=sorted(nodes.foundry.unique()))
y0, y1 = int(nodes.first_volume_year.min()), int(nodes.first_volume_year.max())
years = st.sidebar.slider("ช่วงปี", y0, y1, (y0, y1))
show_planned = st.sidebar.checkbox("แสดง Roadmap (planned)", value=True)
horizon = st.sidebar.slider("พยากรณ์ถึงปี", 2026, 2040, 2035)
st.sidebar.caption("ข้อมูลรวบรวมจากแหล่งสาธารณะ (WikiChip, Wikipedia, ข่าวอุตสาหกรรม) — ค่าที่ว่างคือยังตรวจสอบไม่ได้")

view = nodes[nodes.foundry.isin(foundries) & nodes.first_volume_year.between(*years)]
if not show_planned:
    view = view[view.status == "actual"]

# ---------------- Header + KPI ----------------
st.title("🔬 วิวัฒนาการ CPU Process Node")
st.caption("ชื่อ node (nm) ลดเร็วแค่ไหน — และความหนาแน่นทรานซิสเตอร์ตามทันหรือไม่")

tsmc = nodes[(nodes.foundry == "TSMC") & nodes.density_mtr_mm2.notna()].set_index("first_volume_year").density_mtr_mm2
cagr = lambda p, q: (tsmc[q] / tsmc[p]) ** (1 / (q - p)) - 1
k1, k2, k3, k4 = st.columns(4)
k1.metric("node เล็กสุดที่ผลิตจริง", f"{rec.nm.iloc[-1]:g} nm", f"{rec.node_label.iloc[-1]} ({rec.foundry.iloc[-1]}, {rec.year.iloc[-1]})")
k2.metric("ชื่อ nm ลดครึ่งหนึ่งทุก", f"{np.log(.5) / b:.1f} ปี")
k3.metric("ความหนาแน่น TSMC 2020→2025", f"+{cagr(2020, 2025) * 100:.0f}%/ปี", f"ช้ากว่า 2015→2020 ({cagr(2015, 2020) * 100:.0f}%/ปี)", delta_color="inverse")
k4.metric("ถึง 1.0 nm ตามแนวโน้ม", f"~{A.year_reaching(a, b, 1.0):.0f}")

tab1, tab2, tab3, tab4 = st.tabs(["แนวโน้ม nm + พยากรณ์", "ความหนาแน่น", "จำนวนทรานซิสเตอร์", "ข้อมูล"])

# ---------------- Tab 1 ----------------
with tab1:
    fig = px.scatter(view, x="first_volume_year", y="nm", color="foundry", color_discrete_map=COLORS,
                     symbol="status", symbol_map={"actual": "circle", "planned": "diamond"},
                     hover_data=["node_label", "density_mtr_mm2"], log_y=True,
                     labels={"first_volume_year": "ปี", "nm": "nm (log)", "foundry": "ผู้ผลิต", "status": "สถานะ"})
    xs = np.arange(y0, horizon + 1)
    fig.add_trace(go.Scatter(x=xs, y=A.predict(a, b, xs), mode="lines", name="แนวโน้ม log-linear",
                             line=dict(dash="dash", color="#888")))
    fig.add_hline(y=1.0, line_width=1, annotation_text="1.0 nm (10 Å)")
    fig.update_layout(height=520, legend_title_text="")
    st.plotly_chart(fig, width="stretch")
    st.info(f"โมเดล: log(nm) = {a:.1f} + {b:.3f}·ปี → ปี {horizon} ≈ **{float(A.predict(a, b, horizon)):.2f} nm** "
            "(เป็นเพียง 'ชื่อ node' ไม่ใช่ขนาดกายภาพ)")
    tr, te = rec[rec.year <= 2018], rec[rec.year > 2018]
    a0, b0 = A.fit_loglinear(tr.year, tr.nm)
    m = A.metrics(te.nm, A.predict(a0, b0, te.year))
    st.caption(f"ประเมินโมเดล (train ≤2018, test 2020–2025): MAE {m['MAE_nm']:.2f} nm · RMSE {m['RMSE_nm']:.2f} nm · MAPE {m['MAPE_%']:.0f}%")

# ---------------- Tab 2 ----------------
with tab2:
    d = view[view.density_mtr_mm2.notna()]
    fig2 = px.line(d.sort_values("first_volume_year"), x="first_volume_year", y="density_mtr_mm2", color="foundry",
                   color_discrete_map=COLORS, markers=True, log_y=True, hover_data=["node_label"],
                   labels={"first_volume_year": "ปี", "density_mtr_mm2": "MTr/mm² (log)", "foundry": "ผู้ผลิต"})
    fig2.update_layout(height=480)
    st.plotly_chart(fig2, width="stretch")
    st.warning("ตั้งแต่ยุค FinFET ตัวเลข nm เป็นชื่อทางการตลาด — ความหนาแน่นเป็นตัวเลขที่เทียบข้ามผู้ผลิตได้ใกล้เคียงกว่า")

# ---------------- Tab 3 ----------------
with tab3:
    txv = tx[tx.year.between(*years)]
    fig3 = px.scatter(txv, x="year", y="transistors", color="vendor", hover_name="cpu", log_y=True,
                      labels={"year": "ปี", "transistors": "ทรานซิสเตอร์ (log)", "vendor": "ผู้ผลิต"})
    fig3.update_layout(height=480)
    st.plotly_chart(fig3, width="stretch")
    ya = tx[tx.year <= 2011]
    bt = np.polyfit(ya.year - 1990, np.log(ya.transistors.astype(float)), 1)[0]
    st.caption(f"1971–2011: จำนวนทรานซิสเตอร์ต่อชิปเพิ่มเท่าตัวทุก ~{np.log(2) / bt:.1f} ปี (สอดคล้องกฎของมัวร์)")

# ---------------- Tab 4 ----------------
with tab4:
    st.dataframe(view[["foundry", "node_label", "nm", "first_volume_year", "status", "density_mtr_mm2", "note"]],
                 width="stretch", hide_index=True)
    st.download_button("ดาวน์โหลด CSV (ตามตัวกรอง)", view.to_csv(index=False).encode("utf-8-sig"), "cpu_nodes_filtered.csv", "text/csv")
