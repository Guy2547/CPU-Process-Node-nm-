"""Dashboard: CPU Process Node evolution (Streamlit) - warm data-magazine style.
Run: streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from plotly.subplots import make_subplots

import analysis as A

st.set_page_config(page_title="CPU Process Node", page_icon="🔬", layout="wide", initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ palette & style (light / dark aware)
try:
    THEME = st.context.theme.get("type") or "light"
except Exception:
    THEME = "light"
PALETTES = {
    "light": dict(INK="#2B2118", PAPER="#FAF5EC", CARD="#F1E8D8", MUTED="#7A6A58", RUST="#C2492F", MUSTARD="#D99A2B", BLUE="#2E5E8C", TEAL="#2F6F6B", BROWN="#6B5B4B"),
    "dark": dict(INK="#F3E9D8", PAPER="#1E1913", CARD="#2A2319", MUTED="#B3A28D", RUST="#E0674A", MUSTARD="#E8B04A", BLUE="#6FA0D0", TEAL="#5FB3AB", BROWN="#B7A48F"),
}
P = PALETTES.get(THEME, PALETTES["light"])
INK, PAPER, CARD, MUTED = P["INK"], P["PAPER"], P["CARD"], P["MUTED"]
RUST, MUSTARD, BLUE, TEAL, BROWN = P["RUST"], P["MUSTARD"], P["BLUE"], P["TEAL"], P["BROWN"]
FOUNDRY_COLOR = {"Intel": BLUE, "TSMC": RUST, "Samsung": MUSTARD, "Apple": BROWN}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;800&family=Noto+Serif+Thai:wght@600;800&family=Sarabun:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame {{ font-family: 'Sarabun', sans-serif; color: {INK}; }}
.stApp {{ background: {PAPER}; color: {INK}; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.kicker {{ letter-spacing: .22em; font-size: .78rem; font-weight: 700; color: {RUST}; text-transform: uppercase; }}
.headline {{ font-family: 'Playfair Display','Noto Serif Thai',serif; font-weight: 800; font-size: 2.9rem; line-height: 1.15; margin: .3rem 0 .4rem; }}
.dek {{ font-size: 1.15rem; color: {MUTED}; max-width: 46rem; margin-bottom: 1.2rem; }}
.rule {{ border: 0; border-top: 3px double {INK}; margin: .6rem 0 1rem; }}
.kpi {{ border-top: 3px solid {INK}; padding-top: .45rem; }}
.kpi .num {{ font-family: 'Playfair Display','Noto Serif Thai',serif; font-weight: 800; font-size: 2.4rem; line-height: 1.1; }}
.kpi .lbl {{ font-size: .9rem; color: {MUTED}; }}
.kpi .sub {{ font-size: .8rem; color: {RUST}; font-weight: 700; }}
h2, h3 {{ font-family: 'Playfair Display','Noto Serif Thai',serif !important; font-weight: 800 !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {INK}33; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 700; font-size: 1rem; padding: .4rem 0; }}
.stTabs [aria-selected="true"] {{ color: {RUST}; }}
.note {{ font-size: .82rem; color: {MUTED}; border-left: 3px solid {MUSTARD}; padding-left: .7rem; margin: .6rem 0; }}
.pred {{ background: {CARD}; border-radius: 6px; padding: 1rem 1.2rem; }}
.pred .big {{ font-family: 'Playfair Display','Noto Serif Thai',serif; font-weight: 800; font-size: 2.2rem; color: {RUST}; }}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ i18n
TX = {
 "th": {
  "kicker": "CPU PROCESS NODE · 1989–2025",
  "headline": "ตัวเลข nm ลดต่อเนื่อง แต่ความหนาแน่นจริงโตช้าลง",
  "dek": "ชื่อ node ของ CPU ลดลงสม่ำเสมอมา 3 ทศวรรษ ส่วนความหนาแน่นทรานซิสเตอร์ที่เป็นของจริงกลับเร่งไม่ทันเหมือนเดิม",
  "lang": "ภาษา / Language", "foundry": "ผู้ผลิต", "years": "ช่วงปี", "planned": "แสดง Roadmap",
  "k1": "node เล็กสุดที่ผลิตจริง", "k2": "ชื่อ nm ลดครึ่งหนึ่งทุก", "k3": "ความหนาแน่น TSMC 2020→2025", "k4": "ถึง 1.0 nm ตามแนวโน้ม",
  "yr": "ปี", "per_yr": "/ปี", "slower": "ช้ากว่า 2015→2020", "kpi_note": "ความหนาแน่น 2020→2025 ใช้ค่าประมาณของ TechInsights สำหรับ N2 (313 MTr/mm²) — ถ้าใช้ ~255 จะเหลือราว +8%/ปี การชะลอตัวยังชัดเจนทั้งสองกรณี",
  "story": "สรุปเรื่องเล่าใน 1 ภาพ",
  "t1": "แนวโน้ม + พยากรณ์", "t2": "ความหนาแน่น + เทียบผู้ผลิต", "t3": "ทรานซิสเตอร์ต่อชิป", "t4": "ข้อมูล",
  "horizon": "พยากรณ์ถึงปี", "trend": "แนวโน้ม log-linear", "status": "สถานะ", "actual": "ผลิตจริง", "planned_s": "Roadmap",
  "model_eq": "โมเดล", "eval": "ประเมินโมเดล (train ≤2018, test 2020–2025)",
  "try": "ลองพยากรณ์เอง", "try_in": "กรอกปีที่ต้องการ", "try_out": "ชื่อ node ที่คาด", "try_rng": "ช่วงที่เป็นไปได้ (ข้อมูลทั้งหมด ↔ 10 จุดล่าสุด)",
  "try_warn": "เป็นเพียง 'ชื่อ node' ตามแนวโน้ม ไม่ใช่ขนาดกายภาพ และ roadmap ของผู้ผลิตช้ากว่าเส้นแนวโน้มหลังปี 2028",
  "dens_warn": "ตั้งแต่ยุค FinFET ตัวเลข nm เป็นชื่อการตลาด ความหนาแน่นเทียบข้ามผู้ผลิตได้ใกล้เคียงกว่า แต่แต่ละแหล่งใช้นิยามต่างกัน (ดูหมายเหตุท้ายหน้า)",
  "cmp": "เปรียบเทียบผู้ผลิต", "c_nodes": "จำนวน node", "c_first": "node แรกในชุดข้อมูล", "c_latest": "node ล่าสุดที่ผลิตจริง", "c_min": "nm ต่ำสุด",
  "c_dens": "ความหนาแน่นสูงสุด (MTr/mm²)", "c_next": "node ถัดไป (roadmap)",
  "tx_cap": "1971–2011: จำนวนทรานซิสเตอร์ต่อชิปเพิ่มเท่าตัวทุก", "tx_cap2": "ปี (สอดคล้องกฎของมัวร์)",
  "dl": "ดาวน์โหลด CSV (ตามตัวกรอง)", "none": "—",
  "foot_year": "ปี = ปีที่เริ่มผลิตปริมาณมากตามที่ผู้ผลิตระบุ (ไม่ใช่ปีวางขายชิปตัวแรก)",
  "foot_intel": "Intel 7 / 4 / 3 เป็นชื่อทางการตลาด; ชุดข้อมูลจับคู่เป็น 10 / 7 / 3 nm ตามชื่อเดิม (Intel 3 = 3 เป็นข้อสมมติ)",
  "foot_dens": "ความหนาแน่นมีหลายนิยาม (สูตรถ่วงน้ำหนักของ Intel, 'chip density' ของ TSMC, ค่า HD cell) ค่า 18A / N2 / SF2 เป็นค่าประมาณของ TechInsights ไม่ใช่ตัวเลขที่ผู้ผลิตประกาศ",
  "foot_src": "แหล่งข้อมูล: WikiChip · Wikipedia · TechInsights · Tom's Hardware — รายละเอียดใน SOURCES.md",
  "ins_title": "ข้อสรุป", "ins1": "ชื่อ nm ลดครึ่งหนึ่งทุก", "ins2": "ความหนาแน่นโตช้าลง", "ins3": "เปรียบเทียบด้วยความหนาแน่น ไม่ใช่ nm",
  "g1": "1. node เล็กสุดแต่ละปี (log)", "g2": "2. ปีระหว่างสถิติใหม่", "g3": "3. ความหนาแน่น TSMC", "g4": "4. โตต่อปี (%)", "g5": "5. ทรานซิสเตอร์ต่อชิป (log)", "g6": "6. ข้อสรุป",
  "dens_axis": "MTr/mm² (log)", "tx_axis": "ทรานซิสเตอร์ (log)", "nm_axis": "nm (log)", "vendor": "ผู้ผลิต",
 },
 "en": {
  "kicker": "CPU PROCESS NODE · 1989–2025",
  "headline": "The nm label keeps shrinking, but real density is slowing",
  "dek": "CPU node names have fallen steadily for three decades, while true transistor density no longer keeps the same pace.",
  "lang": "ภาษา / Language", "foundry": "Foundry", "years": "Years", "planned": "Show roadmap",
  "k1": "Smallest node in volume", "k2": "nm label halves every", "k3": "TSMC density 2020→2025", "k4": "Reaches 1.0 nm (trend)",
  "yr": "yrs", "per_yr": "/yr", "slower": "slower than 2015→2020", "kpi_note": "2020→2025 density uses TechInsights' estimate for N2 (313 MTr/mm²). With ~255 it drops to about +8%/yr — the slowdown is clear either way.",
  "story": "The story in one picture",
  "t1": "Trend + forecast", "t2": "Density + foundries", "t3": "Transistors per chip", "t4": "Data",
  "horizon": "Forecast to year", "trend": "Log-linear trend", "status": "Status", "actual": "In production", "planned_s": "Roadmap",
  "model_eq": "Model", "eval": "Model evaluation (train ≤2018, test 2020–2025)",
  "try": "Try your own forecast", "try_in": "Enter a year", "try_out": "Expected node name", "try_rng": "Plausible range (full history ↔ last 10 points)",
  "try_warn": "This is a node *name* on trend, not a physical size; foundry roadmaps run slower than the trend line after 2028.",
  "dens_warn": "Since FinFET, the nm figure is a marketing name. Density compares better across foundries, but each source defines it differently (see notes below).",
  "cmp": "Foundry comparison", "c_nodes": "Nodes", "c_first": "First node in data", "c_latest": "Latest node in production", "c_min": "Smallest nm",
  "c_dens": "Peak density (MTr/mm²)", "c_next": "Next node (roadmap)",
  "tx_cap": "1971–2011: transistors per chip doubled every", "tx_cap2": "years (consistent with Moore's law)",
  "dl": "Download CSV (filtered)", "none": "—",
  "foot_year": "Year = start of volume production as stated by the foundry (not the first retail chip).",
  "foot_intel": "Intel 7 / 4 / 3 are marketing names; the dataset maps them to 10 / 7 / 3 nm by their former names (Intel 3 = 3 is an assumption).",
  "foot_dens": "Density has several definitions (Intel's weighted formula, TSMC 'chip density', HD-cell). The 18A / N2 / SF2 values are TechInsights estimates, not foundry-announced figures.",
  "foot_src": "Sources: WikiChip · Wikipedia · TechInsights · Tom's Hardware — details in SOURCES.md",
  "ins_title": "Takeaways", "ins1": "nm label halves every", "ins2": "Density growth slowed", "ins3": "Compare chips by density, not nm",
  "g1": "1. Smallest node by year (log)", "g2": "2. Years between records", "g3": "3. TSMC density", "g4": "4. Growth per year (%)", "g5": "5. Transistors per chip (log)", "g6": "6. Takeaways",
  "dens_axis": "MTr/mm² (log)", "tx_axis": "Transistors (log)", "nm_axis": "nm (log)", "vendor": "Vendor",
 },
}

TX["th"].update({
  "k3": "ความหนาแน่นสูงสุดที่เลือก", "k3_none": "ไม่มีค่าความหนาแน่นในชุดที่เลือก",
  "sum": "แสดง {n} node · ผู้ผลิต: {f} · ปี {a}–{b}", "nodata": "ไม่มีข้อมูลตามตัวกรองนี้ — ลองเลือกผู้ผลิตหรือช่วงปีเพิ่ม",
  "few": "ข้อมูลไม่พอสำหรับโมเดล (ต้องมีสถิติใหม่อย่างน้อย 4 จุด) จึงแสดง \"—\"", "need": "เลือก TSMC และช่วงปีที่ครอบคลุม 2015–2025 เพื่อดูอัตราโตของความหนาแน่น",
  "dl_top": "ดาวน์โหลด CSV", "grow_cap": "ความหนาแน่น TSMC: อัตราโตต่อปี", "fit_note": "(ตามตัวกรอง)", "fit_all": "(ทุกผู้ผลิต — ข้อมูลตัวกรองไม่พอ)",
})
TX["en"].update({
  "k3": "Peak density in selection", "k3_none": "No density values in the selection",
  "sum": "Showing {n} nodes · foundries: {f} · years {a}–{b}", "nodata": "No data for these filters — add a foundry or widen the years",
  "few": "Not enough data for the model (needs at least 4 new records), so it shows \"—\"", "need": "Select TSMC with a year range covering 2015–2025 to see density growth",
  "dl_top": "Download CSV", "grow_cap": "TSMC density: growth per year", "fit_note": "(filtered)", "fit_all": "(all foundries — filtered data too small)",
})

# ------------------------------------------------------------------ data
@st.cache_data
def load():
    return A.load_clean("data/cpu_process_nodes.csv"), pd.read_csv("data/cpu_transistor_counts.csv")

nodes, tx = load()
rec_all = A.record_series(nodes)
fit_all = A.fit_loglinear(rec_all.year, rec_all.nm)

def fit_of(rec_df):
    """(a, b) of log(nm) on year, or None if fewer than 4 records or no downward trend."""
    if rec_df is None or len(rec_df) < 4:
        return None
    a_, b_ = A.fit_loglinear(rec_df.year, rec_df.nm)
    return (a_, b_) if b_ < 0 else None

# ------------------------------------------------------------------ header + filters (top, no sidebar)
lang_choice = st.radio("lang", ["ไทย", "English"], horizontal=True, label_visibility="collapsed")
L = "th" if lang_choice == "ไทย" else "en"
T = lambda k: TX[L][k]

st.markdown(f"<div class='kicker'>{T('kicker')}</div><div class='headline'>{T('headline')}</div><div class='dek'>{T('dek')}</div><hr class='rule'>", unsafe_allow_html=True)

y0, y1 = int(nodes.first_volume_year.min()), int(nodes.first_volume_year.max())
f1, f2, f3, f4 = st.columns([1.4, 1.6, 0.9, 1])
foundries = f1.multiselect(T("foundry"), sorted(nodes.foundry.unique()), default=sorted(nodes.foundry.unique()))
years = f2.slider(T("years"), y0, y1, (y0, y1))
show_planned = f3.toggle(T("planned"), value=True)

view = nodes[nodes.foundry.isin(foundries) & nodes.first_volume_year.between(*years)]
if not show_planned:
    view = view[view.status == "actual"]
fv = view[view.status == "actual"]                       # actual nodes in the selection
rec_f = A.record_series(fv) if len(fv) else pd.DataFrame(columns=["year", "nm", "foundry", "node_label"])
fit_f = fit_of(rec_f)
fit_used, fit_label = (fit_f, T("fit_note")) if fit_f else (fit_all, T("fit_all"))

f4.download_button(T("dl_top"), view.to_csv(index=False).encode("utf-8-sig"), "cpu_nodes_filtered.csv", "text/csv", key="dl_top")
st.caption(T("sum").format(n=len(view), f=", ".join(foundries) if foundries else T("none"), a=years[0], b=years[1]))

# ------------------------------------------------------------------ helpers
def kpi(col, num, lbl, sub=""):
    col.markdown(f"<div class='kpi'><div class='num'>{num}</div><div class='lbl'>{lbl}</div><div class='sub'>{sub}</div></div>", unsafe_allow_html=True)

def style(fig, h=480):
    fig.update_layout(height=h, paper_bgcolor=PAPER, plot_bgcolor=PAPER, font=dict(family="Sarabun, sans-serif", color=INK, size=13),
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15, title_text="", font=dict(color=INK)),
                      colorway=[BLUE, RUST, MUSTARD, TEAL, BROWN])
    fig.update_xaxes(gridcolor=INK + "22", zeroline=False, linecolor=INK + "66", tickfont=dict(color=INK), title_font=dict(color=INK))
    fig.update_yaxes(gridcolor=INK + "22", zeroline=False, linecolor=INK + "66", tickfont=dict(color=INK), title_font=dict(color=INK))
    return fig

def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None)          # theme=None keeps our palette in light AND dark mode

# ------------------------------------------------------------------ KPIs (all respond to filters)
empty = fv.empty or rec_f.empty
halving = (np.log(0.5) / fit_f[1]) if fit_f else None
peak = fv.dropna(subset=["density_mtr_mm2"]).sort_values("density_mtr_mm2").tail(1)
dens = fv[fv.foundry == "TSMC"].dropna(subset=["density_mtr_mm2"]).set_index("first_volume_year").density_mtr_mm2
have_g = all(y in dens.index for y in (2015, 2020, 2025))
cg = lambda p, q: (dens[q] / dens[p]) ** (1 / (q - p)) - 1
g1, g2 = (cg(2015, 2020) * 100, cg(2020, 2025) * 100) if have_g else (None, None)

if empty:
    st.warning(T("nodata"))
k = st.columns(4)
if not empty:
    r = rec_f.iloc[-1]
    kpi(k[0], f"{r.nm:g} nm", T("k1"), f"{r.node_label} · {r.foundry} · {int(r.year)}")
else:
    kpi(k[0], "—", T("k1"))
kpi(k[1], f"{halving:.1f} {T('yr')}" if halving else "—", T("k2"), "" if halving or empty else T("few"))
if len(peak):
    p_ = peak.iloc[0]
    kpi(k[2], f"{p_.density_mtr_mm2:g}", f"{T('k3')} (MTr/mm²)", f"{p_.node_label} · {p_.foundry} · {int(p_.first_volume_year)}")
else:
    kpi(k[2], "—", T("k3"), T("k3_none"))
kpi(k[3], f"~{A.year_reaching(*fit_f, 1.0):.0f}" if fit_f else "—", T("k4"))
if have_g:
    st.markdown(f"<div class='note'><b>{T('grow_cap')}: +{g1:.0f}% → +{g2:.0f}%</b> (2015→2020 → 2020→2025) · {T('kpi_note')}</div>", unsafe_allow_html=True)
elif "TSMC" not in foundries or years[0] > 2015 or years[1] < 2025:
    st.markdown(f"<div class='note'>{T('need')}</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ story figure 2x3 (responds to filters)
st.markdown(f"### {T('story')}")
fs = make_subplots(rows=2, cols=3, vertical_spacing=0.2, horizontal_spacing=0.07,
                   subplot_titles=[T(x) for x in ["g1", "g2", "g3", "g4", "g5", "g6"]],
                   specs=[[{}, {}, {}], [{}, {}, {"type": "domain"}]])
if not rec_f.empty:
    fs.add_trace(go.Scatter(x=rec_f.year, y=rec_f.nm, mode="lines+markers", line=dict(color=TEAL), marker=dict(color=TEAL), showlegend=False,
                            hovertemplate="%{x}: %{y} nm<extra></extra>"), 1, 1)
    if len(rec_f) > 1:
        fs.add_trace(go.Bar(x=rec_f.year.iloc[1:].astype(str), y=rec_f.year.diff().dropna(), marker_color=BLUE, showlegend=False), 1, 2)
fs.update_yaxes(type="log", row=1, col=1)
dd = fv.dropna(subset=["density_mtr_mm2"]).sort_values("first_volume_year")
for f in sorted(dd.foundry.unique()):
    s_ = dd[dd.foundry == f]
    fs.add_trace(go.Bar(x=s_.node_label, y=s_.density_mtr_mm2, marker_color=FOUNDRY_COLOR.get(f, BROWN), name=f, showlegend=False,
                        hovertemplate=f + " %{x}: %{y} MTr/mm²<extra></extra>"), 1, 3)
if have_g:
    fs.add_trace(go.Bar(x=["2015→2020", "2020→2025"], y=[g1, g2], marker_color=[TEAL, RUST], text=[f"{g1:.0f}%", f"{g2:.0f}%"],
                        textposition="outside", textfont=dict(color=INK), showlegend=False), 2, 1)
else:
    fs.add_annotation(xref="x4 domain", yref="y4 domain", x=0.5, y=0.5, showarrow=False, text=T("need"), font=dict(size=12, color=MUTED))
txv = tx[tx.year.between(*years)]
if len(txv):
    fs.add_trace(go.Scatter(x=txv.year, y=txv.transistors, mode="markers", marker=dict(color=BLUE), showlegend=False, hovertext=txv.cpu), 2, 2)
fs.update_yaxes(type="log", row=2, col=2)
lines = [f"<b>{T('ins_title')}</b>"]
if halving:
    lines.append(f"• {T('ins1')} {halving:.1f} {T('yr')}")
if have_g:
    lines.append(f"• {T('ins2')}: +{g1:.0f}% → +{g2:.0f}%{T('per_yr')}")
lines.append(f"• {T('ins3')}")
fs.add_annotation(xref="paper", yref="paper", x=0.71, y=0.40, xanchor="left", yanchor="top", showarrow=False, align="left",
                  text="<br><br>".join(lines), font=dict(size=14, color=INK))
style(fs, 620)
fs.update_layout(barmode="group")
for ann in fs.layout.annotations[:6]:
    ann.font = dict(size=13, color=INK, family="Playfair Display, Noto Serif Thai, serif")
show(fs)

# ------------------------------------------------------------------ tabs
tab1, tab2, tab3, tab4 = st.tabs([T("t1"), T("t2"), T("t3"), T("t4")])

with tab1:
    horizon = st.slider(T("horizon"), 2026, 2040, 2035)
    v = view.assign(**{T("status"): view.status.map({"actual": T("actual"), "planned": T("planned_s")})})
    if len(v):
        fig = px.scatter(v, x="first_volume_year", y="nm", color="foundry", color_discrete_map=FOUNDRY_COLOR, symbol=T("status"),
                         symbol_map={T("actual"): "circle", T("planned_s"): "diamond"}, hover_data=["node_label", "density_mtr_mm2"],
                         log_y=True, labels={"first_volume_year": T("yr"), "nm": T("nm_axis"), "foundry": T("foundry")})
        fig.update_traces(marker=dict(size=10), selector=dict(mode="markers"))
    else:
        fig = go.Figure()
    xs = np.arange(min(years[0], 2026), horizon + 1)
    fig.add_trace(go.Scatter(x=xs, y=A.predict(*fit_used, xs), mode="lines", name=f"{T('trend')} {fit_label}", line=dict(dash="dash", color=MUTED)))
    fig.add_hline(y=1.0, line_width=1, line_color=INK + "88", annotation_text="1.0 nm (10 Å)", annotation_font_color=INK)
    fig.update_yaxes(type="log")
    show(style(fig, 520))
    tr_, te_ = rec_f[rec_f.year <= 2018], rec_f[rec_f.year > 2018]
    if len(tr_) >= 3 and len(te_) >= 1:
        a0, b0 = A.fit_loglinear(tr_.year, tr_.nm)
        m = A.metrics(te_.nm, A.predict(a0, b0, te_.year))
        st.markdown(f"<div class='note'>{T('model_eq')}: log(nm) = {fit_used[0]:.1f} {fit_used[1]:+.3f}·{T('yr')} {fit_label} · {T('eval')}: MAE {m['MAE_nm']:.2f} nm · RMSE {m['RMSE_nm']:.2f} nm · MAPE {m['MAPE_%']:.0f}%</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='note'>{T('model_eq')}: log(nm) = {fit_used[0]:.1f} {fit_used[1]:+.3f}·{T('yr')} {fit_label}</div>", unsafe_allow_html=True)

    st.markdown(f"### {T('try')}")
    p1, p2 = st.columns([1, 2])
    yr_in = p1.number_input(T("try_in"), min_value=2026, max_value=2060, value=2030, step=1)
    a10, b10 = A.fit_loglinear(rec_all.year.tail(10), rec_all.nm.tail(10))
    full, recent = float(A.predict(*fit_used, yr_in)), float(A.predict(a10, b10, yr_in))
    lo, hi = sorted([full, recent])
    p2.markdown(f"<div class='pred'>{T('try_out')} ({int(yr_in)})<div class='big'>{full:.2f} nm <span style='font-size:1rem;color:{MUTED}'>({full * 10:.1f} Å)</span></div>"
                f"<div style='color:{MUTED}'>{T('try_rng')}: {lo:.2f} – {hi:.2f} nm</div></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='note'>{T('try_warn')}</div>", unsafe_allow_html=True)

with tab2:
    d = view[view.density_mtr_mm2.notna()].sort_values("first_volume_year")
    if len(d):
        fig2 = px.line(d, x="first_volume_year", y="density_mtr_mm2", color="foundry", color_discrete_map=FOUNDRY_COLOR, markers=True,
                       log_y=True, hover_data=["node_label"], labels={"first_volume_year": T("yr"), "density_mtr_mm2": T("dens_axis"), "foundry": T("foundry")})
        fig2.update_traces(marker=dict(size=9))
        show(style(fig2, 460))
    else:
        st.info(T("k3_none"))
    st.markdown(f"<div class='note'>{T('dens_warn')}</div>", unsafe_allow_html=True)

    st.markdown(f"### {T('cmp')}")
    rows = []
    for f in sorted(view.foundry.unique()):
        fa = view[(view.foundry == f) & (view.status == "actual")].sort_values("first_volume_year")
        fp = view[(view.foundry == f) & (view.status == "planned")].sort_values("first_volume_year")
        if fa.empty:
            continue
        dmax = fa.dropna(subset=["density_mtr_mm2"]).sort_values("density_mtr_mm2").tail(1)
        rows.append({
            T("foundry"): f, T("c_nodes"): len(fa),
            T("c_first"): f"{fa.iloc[0].node_label} ({fa.iloc[0].first_volume_year})",
            T("c_latest"): f"{fa.iloc[-1].node_label} ({fa.iloc[-1].first_volume_year})",
            T("c_min"): float(fa.nm.min()),
            T("c_dens"): (f"{dmax.iloc[0].density_mtr_mm2:g} ({dmax.iloc[0].node_label})" if len(dmax) else T("none")),
            T("c_next"): (f"{fp.iloc[0].node_label} ({fp.iloc[0].first_volume_year})" if len(fp) else T("none")),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

with tab3:
    if len(txv):
        fig3 = px.scatter(txv, x="year", y="transistors", color="vendor", color_discrete_map=FOUNDRY_COLOR, hover_name="cpu", log_y=True,
                          labels={"year": T("yr"), "transistors": T("tx_axis"), "vendor": T("vendor")})
        fig3.update_traces(marker=dict(size=11))
        show(style(fig3, 460))
    else:
        st.info(T("nodata"))
    ya = tx[tx.year <= 2011]
    bt = np.polyfit(ya.year - 1990, np.log(ya.transistors.astype(float)), 1)[0]
    st.markdown(f"<div class='note'>{T('tx_cap')} ~{np.log(2) / bt:.1f} {T('tx_cap2')}</div>", unsafe_allow_html=True)

with tab4:
    cols = ["foundry", "node_label", "nm", "first_volume_year", "status", "density_mtr_mm2", "note"]
    st.dataframe(view[cols], width="stretch", hide_index=True)
    st.download_button(T("dl"), view.to_csv(index=False).encode("utf-8-sig"), "cpu_nodes_filtered.csv", "text/csv", key="dl_tab")

# ------------------------------------------------------------------ footnotes
st.markdown("<hr class='rule'>", unsafe_allow_html=True)
st.markdown(f"<div class='note'>{T('foot_year')}<br>{T('foot_intel')}<br>{T('foot_dens')}</div><div class='note'>{T('foot_src')}</div>", unsafe_allow_html=True)
