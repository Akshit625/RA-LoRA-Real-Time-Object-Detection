import plotly.express as px
import streamlit as st

COLORS = {"Full Fine-Tuning": "#4c9aff", "LoRA": "#a66cff", "QLoRA": "#f2bc55", "AdaLoRA": "#39d1c5", "RA-LoRA": "#2f8cff"}

def inject_css():
    st.markdown("""<style>
    :root{color-scheme:dark} .stApp{background:linear-gradient(135deg,#071021,#0d162b 55%,#081222);color:#eef4ff}.block-container{max-width:1600px;padding:1.5rem 2rem 3rem}.topline{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #263454;padding-bottom:1rem;margin-bottom:1rem}h1{font-size:1.6rem!important;margin:0!important}.topline h1 span,.section-heading span{color:#a5b2ca;font-weight:400}.topline p{color:#7f8ba7;margin:.35rem 0 0}.live-pill{background:#0a4438;border:1px solid #116f55;border-radius:22px;padding:.55rem 1rem;color:#c8fff1}.live-pill:first-letter{color:#31e07e}.brand{font-size:1.7rem;color:#5da2ff;display:flex;gap:.5rem;align-items:center}.brand-mark{color:#edf4ff}.panel-title,.section-heading{font-size:1.15rem;font-weight:700;margin:.3rem 0 .75rem}.section-heading{margin-top:1.4rem;border-top:1px solid #21304a;padding-top:1.1rem}.stRadio>div{gap:.25rem}.stRadio label{background:#121d33;border:1px solid #233657;padding:.7rem;border-radius:10px}.empty-video{height:375px;border:1px dashed #3b4e6e;border-radius:15px;background:#0b1424;display:flex;flex-direction:column;justify-content:center;align-items:center;color:#93a2bd;gap:.55rem}.empty-video b{color:#e8effb;font-size:1.1rem}.empty-icon{font-size:3rem;color:#438eff}.control-box{background:#111c30;border:1px solid #2a3b5a;border-radius:13px;padding:.3rem .9rem}.control-box div{display:flex;justify-content:space-between;padding:.75rem 0;border-bottom:1px solid #25334d}.control-box div:last-child{border:0}.control-box span{color:#9ba9c2}.tag,.rank,.status{padding:.25rem .7rem;border-radius:1rem;background:#126e75;color:#d9ffff}.rank{background:#315e9d}.status{background:#12683f}.metric-card,.method-card{background:linear-gradient(145deg,#121e33,#0e182a);border:1px solid #2b3c5d;border-radius:13px;padding:1rem}.metric-label{color:#9aa9c3;font-size:.8rem}.metric-value{font-size:1.5rem;font-weight:700;margin-top:.45rem}.metric-note{color:#72819b;font-size:.7rem;margin-top:.4rem}.method-card{height:100%;border-top:3px solid var(--accent)}.method-card h3{font-size:1rem;margin:.1rem 0 .8rem}.method-card p{display:flex;justify-content:space-between;margin:.45rem 0;color:#aab7cd;font-size:.82rem}.method-card strong{color:#f2f6ff}.stMetric{background:#111c30;border:1px solid #293b5a;border-radius:10px;padding:.4rem}.stDataFrame{border:1px solid #273957;border-radius:12px;overflow:hidden}
    .selected-method-banner{display:flex;justify-content:space-between;align-items:center;background:#112642;border:1px solid #3477c8;border-radius:10px;padding:.65rem 1rem;margin:-.25rem 0 .8rem;color:#b8c8e2}.selected-method-banner b{color:#ffffff;font-size:1.05rem}.metric-card{min-height:105px;box-sizing:border-box}.metric-label{line-height:1.2}.metric-value{white-space:nowrap}.metric-note{line-height:1.25}
    </style>""", unsafe_allow_html=True)

def metric_card(name, value, color, note=""):
    display = "N/A" if value is None else f"{value:.0f}%"
    return f"<div class='metric-card' style='border-top:3px solid {color}'><div class='metric-label'>{name}</div><div class='metric-value'>{display}</div><div class='metric-note'>{note}</div></div>"

def value_card(name, value, color, note=""):
    display = "N/A" if value is None else str(value)
    return f"<div class='metric-card' style='border-top:3px solid {color}'><div class='metric-label'>{name}</div><div class='metric-value'>{display}</div><div class='metric-note'>{note}</div></div>"

def render_method_card(row):
    name = row['Method']
    st.markdown(f"<div class='method-card' style='--accent:{COLORS[name]}'><h3>{name}</h3><p>FPS <strong>{row['FPS']:.1f}</strong></p><p>Latency <strong>{row['Latency (ms)']:.1f} ms</strong></p><p>Memory <strong>{row['Memory (GB)']:.1f} GB</strong></p></div>", unsafe_allow_html=True)

def plot_comparison(data):
    long = data.melt(id_vars='Method', var_name='Metric', value_name='Value')
    fig = px.bar(long, x='Method', y='Value', facet_col='Metric', color='Method', color_discrete_map=COLORS, height=330)
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(10,20,37,.6)', showlegend=False, margin=dict(l=20,r=20,t=35,b=70), font=dict(color='#d8e2f5', size=11))
    fig.update_xaxes(tickangle=-25, showgrid=False)
    fig.update_yaxes(gridcolor='#263653')
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
