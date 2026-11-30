# -*- coding: utf-8 -*-
"""
SIMULASI KAPASITANSI SALURAN TRANSMISI
Analisis Kapasitansi dan Charging Current pada Kawat Sejajar dan Kabel Koaksial

Proyek Akhir Medan Elektromagnetik (Hayt & Buck, Bab 6)
Pendidikan Teknik Elektro - Fakultas Teknik - Universitas Negeri Jakarta - Kelompok 4

Jalankan dengan:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# 1. KONSTANTA & KONFIGURASI
# =============================================================================
EPS0 = 8.854e-12  # permitivitas ruang hampa (F/m)

NAVY = "#0B1F3A"
ELECTRIC = "#1E6BFF"
ORANGE = "#F5A524"
GRAY = "#6B7685"
LIGHT = "#F3F5F8"

st.set_page_config(
    page_title="Simulasi Kapasitansi Saluran Transmisi",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# 2. GAYA (CSS)
# =============================================================================
st.markdown(
    f"""
<style>
.block-container {{ padding-top: 1.6rem; max-width: 1250px; }}
[data-testid="stSidebar"] {{ background: {NAVY}; }}
[data-testid="stSidebar"] * {{ color: #E8EEF9 !important; }}
.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #123a78 60%, {ELECTRIC} 100%);
         padding: 1.6rem 1.8rem; border-radius: 14px; color: white; margin-bottom: 1.2rem; }}
.hero h1 {{ color: white; font-size: 1.9rem; margin: 0 0 .3rem 0; letter-spacing: .5px; }}
.hero p {{ color: #CFE0FF; margin: 0; font-size: 1.02rem; }}
.hero .id {{ margin-top: .8rem; font-size: .85rem; color: #A9C4F5; }}
.card {{ background: white; border: 1px solid #E1E6EE; border-left: 5px solid {ELECTRIC};
         border-radius: 10px; padding: .9rem 1.1rem; box-shadow: 0 1px 4px rgba(11,31,58,.06); }}
.card .lbl {{ color: {GRAY}; font-size: .8rem; text-transform: uppercase; letter-spacing: .6px; }}
.card .val {{ color: {NAVY}; font-size: 1.45rem; font-weight: 700; margin-top: .15rem; }}
.card .sub {{ color: {GRAY}; font-size: .8rem; margin-top: .1rem; }}
.note {{ background: {LIGHT}; border-radius: 10px; padding: .8rem 1rem; color: #26364d; font-size: .92rem; }}
.svgbox {{ background: white; border: 1px solid #E1E6EE; border-radius: 12px; padding: .5rem; }}
.svgbox svg {{ width: 100%; height: auto; }}
h2, h3 {{ color: {NAVY}; }}
</style>
""",
    unsafe_allow_html=True,
)

# =============================================================================
# 3. FUNGSI FISIKA (semua dalam satuan SI)
# =============================================================================
def cap_per_length(model, p):
    """Kapasitansi per satuan panjang C' (F/m).
    parallel : C' = pi*eps / arccosh(D / 2r)
    coaxial  : C' = 2*pi*eps / ln(b / a)
    Mendukung nilai skalar maupun array NumPy.
    """
    eps = EPS0 * p["er"]
    if model == "parallel":
        return np.pi * eps / np.arccosh(p["D"] / (2.0 * p["r"]))
    return 2.0 * np.pi * eps / np.log(p["b"] / p["a"])


def total_cap(model, p):
    """Kapasitansi total C = C' x L (F)."""
    return cap_per_length(model, p) * p["L"]


def charging_current(model, p):
    """Arus pengisian Ic = 2*pi*f*C*V (A, nilai rms jika V rms)."""
    return 2.0 * np.pi * p["f"] * total_cap(model, p) * p["V"]


def sci(x, unit="", digits=4):
    """Notasi ilmiah, mis. 6.0123e-12 F/m."""
    return f"{x:.{digits}e} {unit}".strip()


def eng(x, unit):
    """Format dengan awalan SI (pF, nF, uF, mA, A, kA ...)."""
    if x == 0 or not np.isfinite(x):
        return f"{x} {unit}"
    prefixes = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"),
                (1e-6, "µ"), (1e-9, "n"), (1e-12, "p"), (1e-15, "f")]
    for f, s in prefixes:
        if abs(x) >= f:
            return f"{x / f:.4g} {s}{unit}"
    return sci(x, unit)


def card(label, value, sub=""):
    return (f'<div class="card"><div class="lbl">{label}</div>'
            f'<div class="val">{value}</div><div class="sub">{sub}</div></div>')


# =============================================================================
# 4. VISUALISASI SVG
# =============================================================================
def svg_parallel(r_m, D_m):
    """SVG dua kawat sejajar (penampang). Skala mengikuti r dan D."""
    W, H, cy = 760, 320, 165
    s = 480.0 / (D_m + 2 * r_m)          # piksel per meter
    rp = max(r_m * s, 7.0)                # jari-jari piksel (minimal agar terlihat)
    dp = D_m * s
    x1, x2 = 380 - dp / 2, 380 + dp / 2
    tiny = r_m * s < 7.0
    el = []
    el.append(f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="Arial, sans-serif">')
    el.append('<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">'
              f'<path d="M0,0 L6,3 L0,6 z" fill="{ORANGE}"/></marker></defs>')
    el.append(f'<rect width="{W}" height="{H}" fill="#F7F9FC" rx="10"/>')
    # garis medan listrik (kurva sederhana dari konduktor + ke konduktor -)
    for phi in (-62, -42, -22, 0, 22, 42, 62):
        a = np.radians(phi)
        sx, sy = x1 + rp * np.cos(a), cy + rp * np.sin(a)
        ex, ey = x2 - rp * np.cos(a), cy + rp * np.sin(a)
        bulge = np.sin(a) * dp * 0.55
        el.append(f'<path d="M{sx:.1f},{sy:.1f} Q{(x1+x2)/2:.1f},{cy+bulge*1.0:.1f} {ex:.1f},{ey:.1f}" '
                  f'fill="none" stroke="{ORANGE}" stroke-width="1.6" stroke-dasharray="5 3" marker-end="url(#ar)"/>')
    # konduktor
    el.append(f'<circle cx="{x1:.1f}" cy="{cy}" r="{rp:.1f}" fill="{ELECTRIC}" stroke="{NAVY}" stroke-width="2"/>')
    el.append(f'<circle cx="{x2:.1f}" cy="{cy}" r="{rp:.1f}" fill="#7A8699" stroke="{NAVY}" stroke-width="2"/>')
    el.append(f'<text x="{x1:.1f}" y="{cy+4}" text-anchor="middle" font-size="13" fill="white" font-weight="bold">+</text>')
    el.append(f'<text x="{x2:.1f}" y="{cy+4}" text-anchor="middle" font-size="13" fill="white" font-weight="bold">−</text>')
    # jari-jari r
    el.append(f'<line x1="{x1:.1f}" y1="{cy}" x2="{x1 - rp*0.7071:.1f}" y2="{cy - rp*0.7071:.1f}" stroke="{NAVY}" stroke-width="1.5"/>')
    el.append(f'<text x="{x1 - rp - 6:.1f}" y="{cy - rp - 8:.1f}" text-anchor="end" font-size="13" fill="{NAVY}">r = {r_m*1000:.4g} mm</text>')
    # jarak D
    yd = cy + max(rp, 60) + 40
    yd = min(yd, H - 55)
    el.append(f'<line x1="{x1:.1f}" y1="{yd}" x2="{x2:.1f}" y2="{yd}" stroke="{NAVY}" stroke-width="1.5"/>')
    for x in (x1, x2):
        el.append(f'<line x1="{x:.1f}" y1="{cy + rp:.1f}" x2="{x:.1f}" y2="{yd + 6}" stroke="{GRAY}" stroke-width="1" stroke-dasharray="3 3"/>')
    el.append(f'<text x="380" y="{yd + 20}" text-anchor="middle" font-size="14" fill="{NAVY}" font-weight="bold">D = {D_m*1000:.4g} mm (jarak antar pusat)</text>')
    # label
    el.append(f'<text x="{x1:.1f}" y="30" text-anchor="middle" font-size="13" fill="{ELECTRIC}" font-weight="bold">Konduktor 1 (+V/2)</text>')
    el.append(f'<text x="{x2:.1f}" y="30" text-anchor="middle" font-size="13" fill="#4D586B" font-weight="bold">Konduktor 2 (−V/2)</text>')
    el.append(f'<text x="380" y="{H-8}" text-anchor="middle" font-size="11" fill="{GRAY}">Garis oranye = ilustrasi garis medan listrik (E) dari + ke −'
              f'{" | jari-jari digambar dengan ukuran minimum agar terlihat" if tiny else ""}</text>')
    el.append('</svg>')
    return "".join(el)


def svg_coax(a_m, b_m):
    """SVG penampang kabel koaksial. Skala mengikuti perbandingan a : b."""
    W, H, cx, cy = 760, 320, 380, 150
    R = 118.0                              # piksel untuk jari-jari b
    ap = max(a_m / b_m * R, 6.0)
    tiny = a_m / b_m * R < 6.0
    shell = 16.0                           # tebal selubung (ilustrasi)
    el = []
    el.append(f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="Arial, sans-serif">')
    el.append(f'<rect width="{W}" height="{H}" fill="#F7F9FC" rx="10"/>')
    el.append(f'<circle cx="{cx}" cy="{cy}" r="{R + shell}" fill="#7A8699" stroke="{NAVY}" stroke-width="2"/>')
    el.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="#CFE0FF" stroke="{NAVY}" stroke-width="2"/>')
    # garis medan radial
    for k in range(16):
        t = 2 * np.pi * k / 16
        el.append(f'<line x1="{cx + ap*np.cos(t):.1f}" y1="{cy + ap*np.sin(t):.1f}" '
                  f'x2="{cx + R*np.cos(t):.1f}" y2="{cy + R*np.sin(t):.1f}" stroke="{ORANGE}" stroke-width="1.3" stroke-dasharray="4 3"/>')
    el.append(f'<circle cx="{cx}" cy="{cy}" r="{ap:.1f}" fill="{ELECTRIC}" stroke="{NAVY}" stroke-width="2"/>')
    # ukuran a dan b
    el.append(f'<line x1="{cx}" y1="{cy}" x2="{cx + ap:.1f}" y2="{cy}" stroke="white" stroke-width="2"/>')
    el.append(f'<text x="{cx + ap/2:.1f}" y="{cy - 5}" text-anchor="middle" font-size="12" fill="white" font-weight="bold">a</text>')
    el.append(f'<line x1="{cx}" y1="{cy}" x2="{cx + R*np.cos(-0.9):.1f}" y2="{cy + R*np.sin(-0.9):.1f}" stroke="{NAVY}" stroke-width="1.5"/>')
    el.append(f'<text x="{cx + R*np.cos(-0.9)*0.6 + 8:.1f}" y="{cy + R*np.sin(-0.9)*0.6 - 4:.1f}" font-size="13" fill="{NAVY}" font-weight="bold">b</text>')
    # label bagian
    lx = cx + R + shell + 30
    el.append(f'<line x1="{cx + R + shell*0.5:.1f}" y1="{cy - 70}" x2="{lx - 5}" y2="{cy - 70}" stroke="{GRAY}"/>')
    el.append(f'<text x="{lx}" y="{cy - 66}" font-size="13" fill="{NAVY}">Selubung konduktor luar</text>')
    el.append(f'<line x1="{cx + R*0.8:.1f}" y1="{cy + 10}" x2="{lx - 5}" y2="{cy + 10}" stroke="{GRAY}"/>')
    el.append(f'<text x="{lx}" y="{cy + 14}" font-size="13" fill="{NAVY}">Dielektrik (isolasi)</text>')
    el.append(f'<line x1="{cx + ap*0.7:.1f}" y1="{cy + ap*0.7:.1f}" x2="{lx - 5}" y2="{cy + 80}" stroke="{GRAY}"/>')
    el.append(f'<text x="{lx}" y="{cy + 84}" font-size="13" fill="{NAVY}">Konduktor inti</text>')
    el.append(f'<text x="30" y="40" font-size="14" fill="{NAVY}" font-weight="bold">a = {a_m*1000:.4g} mm</text>')
    el.append(f'<text x="30" y="62" font-size="14" fill="{NAVY}" font-weight="bold">b = {b_m*1000:.4g} mm</text>')
    el.append(f'<text x="30" y="84" font-size="12" fill="{GRAY}">b/a = {b_m/a_m:.4g}</text>')
    el.append(f'<text x="380" y="{H-8}" text-anchor="middle" font-size="11" fill="{GRAY}">Garis oranye = ilustrasi garis medan listrik radial; tebal selubung hanya ilustrasi'
              f'{" | a digambar minimum agar terlihat" if tiny else ""}</text>')
    el.append('</svg>')
    return "".join(el)


def show_svg(svg):
    st.markdown(f'<div class="svgbox">{svg}</div>', unsafe_allow_html=True)


# =============================================================================
# 5. GRAFIK PLOTLY
# =============================================================================
def make_fig(x, y, xt, yt, title, x0, y0):
    """Grafik garis + penanda titik operasi (parameter saat ini)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Hasil perhitungan",
                             line=dict(color=ELECTRIC, width=3)))
    fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers", name="Parameter saat ini",
                             marker=dict(color=ORANGE, size=12, line=dict(color=NAVY, width=2))))
    fig.update_layout(title=title, xaxis_title=xt, yaxis_title=yt, template="plotly_white",
                      height=380, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.22), hovermode="x unified")
    return fig


def graphs(model, p):
    """Lima grafik analisis untuk model terpilih (semua dihitung dari persamaan)."""
    par = model == "parallel"
    k_far = "D" if par else "b"       # parameter jarak / jari-jari luar
    k_rad = "r" if par else "a"       # parameter jari-jari konduktor (dalam)
    n = 200

    def vary(key, arr):
        q = dict(p)
        q[key] = arr
        return q

    tabs = st.tabs(["Jarak/Jari-jari luar → C", "Jari-jari konduktor → C",
                    "Panjang → C total", "Frekuensi → Ic", "Tegangan → Ic"])

    # --- 1. jarak D (atau b) terhadap kapasitansi ---
    with tabs[0]:
        if par:
            x = np.linspace(2.02 * p["r"], max(6 * p["D"], 4 * p["r"]), n)
            name, xt = "Jarak antar pusat D (mm)", "D (mm)"
        else:
            x = np.linspace(1.02 * p["a"], max(5 * p["b"], 2 * p["a"]), n)
            name, xt = "Jari-jari dalam selubung b (mm)", "b (mm)"
        y = total_cap(model, vary(k_far, x)) * 1e9
        st.plotly_chart(make_fig(x * 1e3, y, xt, "C total (nF)", f"{name} terhadap kapasitansi total",
                                 p[k_far] * 1e3, total_cap(model, p) * 1e9))
        st.caption("Semakin besar " + ("D" if par else "b") + ", argumen " +
                   ("arccosh(D/2r)" if par else "ln(b/a)") +
                   " bertambah sehingga penyebut membesar dan C menurun (hubungan tidak linear). "
                   "Medan listrik harus 'menjangkau' jarak yang lebih jauh sehingga kemampuan menyimpan muatan per volt berkurang.")

    # --- 2. jari-jari konduktor ---
    with tabs[1]:
        if par:
            hi = min(0.98 * p["D"] / 2, 6 * p["r"])
            lo = max(0.05 * p["r"], 1e-5)
            xt, name = "r (mm)", "Jari-jari konduktor r"
        else:
            hi = min(0.98 * p["b"], 6 * p["a"])
            lo = max(0.05 * p["a"], 1e-5)
            xt, name = "a (mm)", "Jari-jari konduktor inti a"
        if hi <= lo:
            hi = lo * 1.5
        x = np.linspace(lo, hi, n)
        y = total_cap(model, vary(k_rad, x)) * 1e9
        st.plotly_chart(make_fig(x * 1e3, y, xt, "C total (nF)", f"{name} terhadap kapasitansi total",
                                 p[k_rad] * 1e3, total_cap(model, p) * 1e9))
        st.caption("Konduktor yang lebih besar mengecilkan " + ("arccosh(D/2r)" if par else "ln(b/a)") +
                   ", sehingga C naik. Konduktor lebih tebal berarti permukaan lebih luas dan celah dielektrik efektif lebih sempit.")

    # --- 3. panjang saluran ---
    with tabs[2]:
        x = np.linspace(0.05 * p["L"], 2.0 * p["L"], n)
        y = total_cap(model, vary("L", x)) * 1e9
        st.plotly_chart(make_fig(x / 1e3, y, "L (km)", "C total (nF)", "Panjang saluran terhadap kapasitansi total",
                                 p["L"] / 1e3, total_cap(model, p) * 1e9))
        st.caption("Karena C = C′ × L dan C′ konstan untuk geometri tetap, hubungannya linear: panjang dua kali lipat → kapasitansi total dua kali lipat.")

    # --- 4. frekuensi vs Ic ---
    with tabs[3]:
        x = np.linspace(1.0, max(2 * p["f"], 100.0), n)
        y = charging_current(model, vary("f", x))
        st.plotly_chart(make_fig(x, y, "f (Hz)", "Ic (A)", "Frekuensi terhadap arus pengisian",
                                 p["f"], charging_current(model, p)))
        st.caption("Ic = 2πfCV sehingga arus pengisian sebanding dengan frekuensi (reaktansi kapasitif Xc = 1/2πfC mengecil saat f naik).")

    # --- 5. tegangan vs Ic ---
    with tabs[4]:
        x = np.linspace(0.0, 2 * p["V"], n)
        y = charging_current(model, vary("V", x))
        st.plotly_chart(make_fig(x / 1e3, y, "V (kV)", "Ic (A)", "Tegangan terhadap arus pengisian",
                                 p["V"] / 1e3, charging_current(model, p)))
        st.caption("Ic = 2πfCV sehingga arus pengisian sebanding dengan tegangan untuk C dan f tetap (model linear, tanpa efek korona/rugi dielektrik).")


# =============================================================================
# 6. KOMPONEN INPUT + VALIDASI
# =============================================================================
def inputs_parallel(prefix="par", show_common=True, defaults=None):
    """Input kawat sejajar (dikonversi ke SI). Mengembalikan (dict, daftar_error)."""
    d = dict(r=10.0, D=1000.0, L=10.0, er=1.0006, V=110000.0, f=50.0)
    if defaults:
        d.update(defaults)
    c = st.columns(3)
    r = c[0].number_input("Jari-jari konduktor r (mm)", 0.01, 1000.0, d["r"], 0.5, key=f"{prefix}_r", format="%.3f")
    D = c[1].number_input("Jarak antar pusat D (mm)", 0.1, 100000.0, d["D"], 10.0, key=f"{prefix}_D", format="%.3f")
    er = c[2].number_input("Permitivitas relatif εr", 1.0, 100.0, d["er"], 0.1, key=f"{prefix}_er", format="%.4f")
    L = V = f = None
    if show_common:
        c2 = st.columns(3)
        L = c2[0].number_input("Panjang saluran L (km)", 0.001, 10000.0, d["L"], 1.0, key=f"{prefix}_L", format="%.3f")
        V = c2[1].number_input("Tegangan AC V (V)", 0.0, 2e6, d["V"], 1000.0, key=f"{prefix}_V", format="%.1f")
        f = c2[2].number_input("Frekuensi f (Hz)", 0.1, 100000.0, d["f"], 10.0, key=f"{prefix}_f", format="%.2f")
    err = []
    if D <= 2 * r:
        err.append(f"Syarat geometri tidak terpenuhi: D harus lebih besar dari 2r (D = {D:g} mm, 2r = {2*r:g} mm). "
                   "Jika tidak, konduktor saling bersentuhan/tumpang tindih dan arccosh(D/2r) tidak terdefinisi.")
    p = dict(r=r / 1e3, D=D / 1e3, er=er)
    if show_common:
        p.update(L=L * 1e3, V=V, f=f)
    return p, err


def inputs_coax(prefix="cox", show_common=True, defaults=None):
    d = dict(a=5.0, b=15.0, L=5.0, er=2.3, V=20000.0, f=50.0)
    if defaults:
        d.update(defaults)
    c = st.columns(3)
    a = c[0].number_input("Jari-jari konduktor dalam a (mm)", 0.01, 1000.0, d["a"], 0.5, key=f"{prefix}_a", format="%.3f")
    b = c[1].number_input("Jari-jari dalam konduktor luar b (mm)", 0.02, 2000.0, d["b"], 0.5, key=f"{prefix}_b", format="%.3f")
    er = c[2].number_input("Permitivitas relatif isolasi εr", 1.0, 100.0, d["er"], 0.1, key=f"{prefix}_er", format="%.4f")
    L = V = f = None
    if show_common:
        c2 = st.columns(3)
        L = c2[0].number_input("Panjang kabel L (km)", 0.001, 10000.0, d["L"], 1.0, key=f"{prefix}_L", format="%.3f")
        V = c2[1].number_input("Tegangan AC V (V)", 0.0, 2e6, d["V"], 1000.0, key=f"{prefix}_V", format="%.1f")
        f = c2[2].number_input("Frekuensi f (Hz)", 0.1, 100000.0, d["f"], 10.0, key=f"{prefix}_f", format="%.2f")
    err = []
    if b <= a:
        err.append(f"Syarat geometri tidak terpenuhi: b harus lebih besar dari a (a = {a:g} mm, b = {b:g} mm). "
                   "Jika b ≤ a, ln(b/a) ≤ 0 sehingga kapasitansi tidak bermakna fisik.")
    p = dict(a=a / 1e3, b=b / 1e3, er=er)
    if show_common:
        p.update(L=L * 1e3, V=V, f=f)
    return p, err


def show_errors(err):
    for e in err:
        st.error(e)
    if err:
        st.stop()


def result_cards(model, p):
    cpl = cap_per_length(model, p)
    ct = total_cap(model, p)
    ic = charging_current(model, p)
    xc = 1.0 / (2 * np.pi * p["f"] * ct) if ct > 0 else float("inf")
    c = st.columns(4)
    c[0].markdown(card("C′ (per satuan panjang)", eng(cpl, "F/m"), sci(cpl, "F/m")), unsafe_allow_html=True)
    c[1].markdown(card("C total", eng(ct, "F"), sci(ct, "F")), unsafe_allow_html=True)
    c[2].markdown(card("Arus pengisian Ic", eng(ic, "A"), sci(ic, "A")), unsafe_allow_html=True)
    c[3].markdown(card("Reaktansi kapasitif Xc", eng(xc, "Ω"), "Xc = 1 / (2πfC)"), unsafe_allow_html=True)
    return cpl, ct, ic


def result_table(model, p, cpl, ct, ic):
    if model == "parallel":
        rows = [("Jari-jari konduktor r", f"{p['r']*1e3:g} mm"), ("Jarak antar pusat D", f"{p['D']*1e3:g} mm"),
                ("D / 2r", f"{p['D']/(2*p['r']):.5g}"), ("arccosh(D/2r)", f"{np.arccosh(p['D']/(2*p['r'])):.6g}")]
    else:
        rows = [("Jari-jari konduktor dalam a", f"{p['a']*1e3:g} mm"), ("Jari-jari dalam konduktor luar b", f"{p['b']*1e3:g} mm"),
                ("b / a", f"{p['b']/p['a']:.5g}"), ("ln(b/a)", f"{np.log(p['b']/p['a']):.6g}")]
    rows += [("Permitivitas relatif εr", f"{p['er']:g}"), ("ε = ε0·εr", sci(EPS0 * p["er"], "F/m")),
             ("Panjang L", f"{p['L']/1e3:g} km"), ("Tegangan V", f"{p['V']:g} V"), ("Frekuensi f", f"{p['f']:g} Hz"),
             ("C′", sci(cpl, "F/m")), ("C total", sci(ct, "F")), ("Ic = 2πfCV", sci(ic, "A"))]
    st.dataframe(pd.DataFrame(rows, columns=["Besaran", "Nilai"]), hide_index=True)


# =============================================================================
# 7. HALAMAN-HALAMAN
# =============================================================================
def page_home():
    c = st.columns(3)
    c[0].markdown(card("Model 1", "Kawat Sejajar", "Saluran udara dua konduktor"), unsafe_allow_html=True)
    c[1].markdown(card("Model 2", "Kabel Koaksial", "Kabel bawah tanah"), unsafe_allow_html=True)
    c[2].markdown(card("Keluaran", "C, C′, Ic", "Angka, tabel, grafik Plotly"), unsafe_allow_html=True)
    st.markdown("### Tujuan Aplikasi")
    st.markdown(
        "- Menghitung kapasitansi pada saluran **kawat sejajar** dan **kabel koaksial**.\n"
        "- Menghitung **arus pengisian (charging current)** akibat tegangan AC.\n"
        "- Memperlihatkan pengaruh perubahan parameter terhadap kapasitansi dan arus pengisian.\n"
        "- Menampilkan visualisasi penampang konduktor (SVG), tabel, dan grafik interaktif.\n"
        "- Membantu memahami penerapan konsep kapasitansi pada sistem transmisi tenaga listrik."
    )
    st.markdown("### Rumus Utama")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Kawat sejajar")
        st.latex(r"C' = \frac{\pi \varepsilon}{\cosh^{-1}\!\left(\dfrac{D}{2r}\right)}")
    with c2:
        st.caption("Kabel koaksial")
        st.latex(r"C' = \frac{2\pi \varepsilon}{\ln(b/a)}")
    st.latex(r"C = C'\,L \qquad I_c = 2\pi f\, C\, V")
    st.markdown(
        '<div class="note"><b>Catatan penting:</b> aplikasi ini adalah <b>simulasi analitik</b> berdasarkan model ideal '
        '(lihat asumsi di halaman <i>Teori dan Persamaan</i>). Hasilnya bukan hasil pengukuran eksperimen langsung '
        'dan tidak menggantikan perhitungan/standar untuk perancangan saluran sesungguhnya.</div>',
        unsafe_allow_html=True,
    )


def page_parallel():
    st.header("⚡ Simulasi Saluran Kawat Sejajar")
    st.markdown(
        '<div class="note">Model: dua konduktor silinder sejajar, identik, berjari-jari <i>r</i>, dengan jarak antar pusat <i>D</i> '
        'dalam dielektrik homogen. Kapasitansi yang dihitung adalah kapasitansi <b>antarkonduktor</b> '
        '(konduktor 1 terhadap konduktor 2), dan V adalah tegangan antara kedua konduktor.</div>', unsafe_allow_html=True)
    st.write("")
    p, err = inputs_parallel("par")
    show_errors(err)
    if p["D"] < 3 * p["r"]:
        st.warning("D hanya sedikit lebih besar dari 2r (konduktor sangat berdekatan); model tetap valid secara matematis, "
                   "tetapi nilai kapasitansi sangat sensitif terhadap D.")
    if p["D"] < 10 * p["r"]:
        st.info("Pada D/r < 10 distribusi muatan tidak merata (efek kedekatan); persamaan yang dipakai di sini bersifat eksak untuk "
                "dua silinder sejajar, namun pendekatan ln(D/r) tidak dipakai agar hasil tetap akurat.")
    st.markdown("#### Hasil Perhitungan")
    cpl, ct, ic = result_cards("parallel", p)
    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Visualisasi Penampang")
        show_svg(svg_parallel(p["r"], p["D"]))
    with right:
        st.markdown("#### Rincian Perhitungan")
        result_table("parallel", p, cpl, ct, ic)
    st.markdown("#### Grafik Analisis")
    graphs("parallel", p)


def page_coax():
    st.header("🔌 Simulasi Kabel Koaksial Bawah Tanah")
    st.markdown(
        '<div class="note">Model: konduktor inti berjari-jari <i>a</i> dikelilingi konduktor luar (selubung) berjari-jari dalam <i>b</i>, '
        'dengan dielektrik homogen di antaranya. Panjang kabel jauh lebih besar dari b sehingga efek ujung diabaikan.</div>',
        unsafe_allow_html=True)
    st.write("")
    p, err = inputs_coax("cox")
    show_errors(err)
    st.markdown("#### Hasil Perhitungan")
    cpl, ct, ic = result_cards("coaxial", p)
    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Visualisasi Penampang")
        show_svg(svg_coax(p["a"], p["b"]))
    with right:
        st.markdown("#### Rincian Perhitungan")
        result_table("coaxial", p, cpl, ct, ic)
    st.markdown("#### Grafik Analisis")
    graphs("coaxial", p)


def page_compare():
    st.header("📊 Perbandingan Hasil Simulasi")
    st.markdown('<div class="note">Atur parameter masing-masing konfigurasi. Panjang, tegangan, dan frekuensi dibuat sama '
                'agar perbandingan adil. Kesimpulan dibuat otomatis dari nilai yang dimasukkan.</div>', unsafe_allow_html=True)
    st.write("")
    c0 = st.columns(3)
    L = c0[0].number_input("Panjang L (km) — sama untuk keduanya", 0.001, 10000.0, 5.0, 1.0, key="cmp_L", format="%.3f")
    V = c0[1].number_input("Tegangan AC V (V)", 0.0, 2e6, 20000.0, 1000.0, key="cmp_V", format="%.1f")
    f = c0[2].number_input("Frekuensi f (Hz)", 0.1, 100000.0, 50.0, 10.0, key="cmp_f", format="%.2f")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Kawat Sejajar")
        pp, e1 = inputs_parallel("cmpp", show_common=False, defaults=dict(r=10.0, D=500.0, er=1.0006))
    with col2:
        st.subheader("Kabel Koaksial")
        pc, e2 = inputs_coax("cmpc", show_common=False, defaults=dict(a=5.0, b=15.0, er=2.3))
    show_errors(e1 + e2)
    for p in (pp, pc):
        p.update(L=L * 1e3, V=V, f=f)

    cp, cc = cap_per_length("parallel", pp), cap_per_length("coaxial", pc)
    tp, tc = total_cap("parallel", pp), total_cap("coaxial", pc)
    ip, ic = charging_current("parallel", pp), charging_current("coaxial", pc)

    df = pd.DataFrame({
        "Jenis penghantar": ["Kawat sejajar", "Kabel koaksial"],
        "C′ (F/m)": [sci(cp), sci(cc)],
        "C total (F)": [sci(tp), sci(tc)],
        "Arus pengisian Ic (A)": [sci(ip), sci(ic)],
        "Parameter geometris": [
            f"r = {pp['r']*1e3:g} mm, D = {pp['D']*1e3:g} mm, εr = {pp['er']:g}",
            f"a = {pc['a']*1e3:g} mm, b = {pc['b']*1e3:g} mm, εr = {pc['er']:g}"],
    })
    st.markdown("#### Tabel Perbandingan")
    st.dataframe(df, hide_index=True)

    # grafik batang
    fig = go.Figure()
    fig.add_bar(x=["Kawat sejajar", "Kabel koaksial"], y=[tp * 1e9, tc * 1e9], marker_color=[ELECTRIC, NAVY],
                text=[eng(tp, "F"), eng(tc, "F")], textposition="outside")
    fig.update_layout(title="Kapasitansi total", yaxis_title="C total (nF)", template="plotly_white", height=340,
                      margin=dict(l=10, r=10, t=50, b=10))
    fig2 = go.Figure()
    fig2.add_bar(x=["Kawat sejajar", "Kabel koaksial"], y=[ip, ic], marker_color=[ELECTRIC, NAVY],
                 text=[eng(ip, "A"), eng(ic, "A")], textposition="outside")
    fig2.update_layout(title="Arus pengisian", yaxis_title="Ic (A)", template="plotly_white", height=340,
                       margin=dict(l=10, r=10, t=50, b=10))
    g1, g2 = st.columns(2)
    g1.plotly_chart(fig)
    g2.plotly_chart(fig2)

    # kesimpulan otomatis (mengikuti nilai, tanpa klaim umum)
    st.markdown("#### Kesimpulan Otomatis")
    if np.isclose(tp, tc, rtol=1e-3):
        txt = (f"Dengan parameter yang dimasukkan, kedua konfigurasi memiliki kapasitansi total yang hampir sama "
               f"(≈ {eng(tp, 'F')}).")
    else:
        big, small = ("kawat sejajar", "kabel koaksial") if tp > tc else ("kabel koaksial", "kawat sejajar")
        ratio = max(tp, tc) / min(tp, tc)
        txt = (f"Dengan parameter yang dimasukkan, **{big}** menghasilkan kapasitansi total lebih besar daripada **{small}** "
               f"(rasio ≈ {ratio:.3g}×; {eng(max(tp, tc), 'F')} berbanding {eng(min(tp, tc), 'F')}). "
               f"Arus pengisian mengikuti: {eng(ip, 'A')} (kawat sejajar) dan {eng(ic, 'A')} (koaksial) pada V = {V:g} V dan f = {f:g} Hz.")
    st.success(txt)
    st.caption("Kesimpulan ini hanya berlaku untuk nilai parameter di atas. Mengubah r, D, a, b, atau εr dapat membalik urutannya; "
               "tidak ada konfigurasi yang selalu lebih besar. Perhatikan pula bahwa V pada kawat sejajar adalah tegangan antarkonduktor, "
               "sedangkan pada koaksial adalah tegangan inti terhadap selubung.")


def page_theory():
    st.header("📚 Teori dan Persamaan")
    st.subheader("1. Pengertian Kapasitansi")
    st.markdown("Kapasitansi adalah kemampuan susunan dua konduktor menyimpan muatan listrik per satuan beda potensial:")
    st.latex(r"C = \frac{Q}{V}")
    st.markdown("**Q** = muatan (coulomb, C); **V** = beda potensial antarkonduktor (volt, V); **C** = kapasitansi (farad, F).")

    st.subheader("2. Hubungan Medan Listrik dengan Kapasitansi")
    st.markdown("Muatan diperoleh dari hukum Gauss, beda potensial dari integral garis medan listrik:")
    st.latex(r"Q = \oint_S \varepsilon\,\mathbf{E}\cdot d\mathbf{S}, \qquad V = -\int_{-}^{+}\mathbf{E}\cdot d\mathbf{L}, \qquad C=\frac{\oint_S \varepsilon\,\mathbf{E}\cdot d\mathbf{S}}{-\int \mathbf{E}\cdot d\mathbf{L}}")
    st.markdown("Karena E sebanding dengan muatan, C hanya bergantung pada **geometri** dan **permitivitas**, bukan pada Q atau V.")

    st.subheader("3. Kabel Koaksial")
    st.markdown("Dari hukum Gauss, medan radial antara a < ρ < b adalah:")
    st.latex(r"E_\rho=\frac{\rho_L}{2\pi\varepsilon\rho}\;\Rightarrow\; V_{ab}=\frac{\rho_L}{2\pi\varepsilon}\ln\frac{b}{a}")
    st.latex(r"C' = \frac{\rho_L}{V_{ab}} = \frac{2\pi\varepsilon}{\ln(b/a)}\ \ \text{(F/m)}")

    st.subheader("4. Dua Kawat Sejajar")
    st.latex(r"C' = \frac{\pi\varepsilon}{\cosh^{-1}\!\left(\dfrac{D}{2r}\right)}\ \ \text{(F/m)}, \qquad \cosh^{-1}(x)=\ln\!\left(x+\sqrt{x^2-1}\right)")
    st.markdown("Untuk D ≫ r, persamaan mendekati C′ ≈ πε / ln(D/r). Syarat: **D > 2r**.")

    st.subheader("5. Kapasitansi Total dan Arus Pengisian")
    st.latex(r"C = C'\,L \ \text{(F)}, \qquad X_C=\frac{1}{2\pi f C}\ (\Omega), \qquad I_c = \frac{V}{X_C}=2\pi f\,C\,V\ \text{(A)}")
    st.markdown(
        "Arus pengisian adalah arus kapasitif yang mengalir pada saluran yang tidak berbeban karena tegangan AC terus mengisi dan "
        "mengosongkan kapasitansi saluran. Pada saluran panjang atau kabel bawah tanah, arus ini dapat besar dan membebani saluran.")

    st.subheader("6. Pengaruh Parameter")
    st.markdown(
        "- **Ukuran konduktor (r atau a):** makin besar → C makin besar.\n"
        "- **Jarak (D) atau jari-jari luar (b):** makin besar → C makin kecil.\n"
        "- **Permitivitas ε = ε0·εr:** C sebanding dengan εr. Isolasi kabel (mis. XLPE, εr ≈ 2–3) menghasilkan C lebih besar daripada udara (εr ≈ 1).\n"
        "- **Panjang L:** C total sebanding dengan L.\n"
        "- **f dan V:** Ic sebanding dengan f dan V.")

    st.subheader("7. Penerapan pada Saluran Transmisi")
    st.markdown(
        "- **Saluran udara:** jarak antar konduktor besar dan dielektrik udara (εr ≈ 1) → kapasitansi per km relatif kecil.\n"
        "- **Kabel bawah tanah:** konduktor dipisahkan isolasi tipis berpermitivitas lebih tinggi → kapasitansi per km umumnya jauh lebih besar, "
        "sehingga arus pengisian menjadi pertimbangan penting pada kabel panjang.\n"
        "(Pernyataan ini bersifat umum untuk praktik transmisi; pada aplikasi ini hasil selalu mengikuti parameter yang Anda masukkan.)")

    st.subheader("8. Tabel Simbol dan Satuan SI")
    st.dataframe(pd.DataFrame([
        ("C", "Kapasitansi total", "F (farad)"), ("C′", "Kapasitansi per satuan panjang", "F/m"),
        ("ε0", "Permitivitas ruang hampa = 8,854 × 10⁻¹²", "F/m"), ("εr", "Permitivitas relatif dielektrik", "tanpa satuan"),
        ("ε", "Permitivitas dielektrik = ε0·εr", "F/m"), ("r", "Jari-jari konduktor (kawat sejajar)", "m"),
        ("D", "Jarak antar pusat dua konduktor", "m"), ("a", "Jari-jari konduktor inti (koaksial)", "m"),
        ("b", "Jari-jari dalam konduktor luar (koaksial)", "m"), ("L", "Panjang saluran/kabel", "m"),
        ("V", "Tegangan AC (rms) antarkonduktor", "V"), ("f", "Frekuensi", "Hz"),
        ("Ic", "Arus pengisian (rms)", "A"), ("Xc", "Reaktansi kapasitif", "Ω")],
        columns=["Simbol", "Keterangan", "Satuan SI"]), hide_index=True)

    st.subheader("9. Asumsi dan Batasan Model")
    st.warning(
        "- Hasil adalah **simulasi analitik**, bukan pengukuran eksperimen.\n"
        "- Konduktor silindris panjang tak hingga, lurus, sejajar, dan identik; efek ujung diabaikan.\n"
        "- Dielektrik homogen, isotropik, linear, tanpa rugi (tidak ada konduktansi/rugi dielektrik, tanpa korona).\n"
        "- Kawat sejajar: kapasitansi **antar kedua konduktor**; pengaruh tanah, kawat tanah, dan konduktor fasa lain **tidak** dimodelkan. "
        "Pada saluran tiga fasa nyata, kapasitansi ke netral dan arus pengisian per fasa dihitung dengan model berbeda.\n"
        "- Konduktor dianggap konduktor sempurna; permukaan licin; tidak ada bundel konduktor.\n"
        "- Koaksial: selubung luar berbentuk silinder konsentris; tebal selubung pada gambar hanya ilustrasi.\n"
        "- Ic = 2πfCV mengasumsikan tegangan sinusoidal rms dan C konstan terhadap frekuensi dan tegangan.")


def page_guide():
    st.header("🧭 Panduan Penggunaan")
    st.markdown(
        "1. Pilih menu di sidebar kiri.\n"
        "2. Pada **Simulasi Kawat Sejajar**, isi r, D, εr, L, V, dan f. Syarat: **D > 2r**.\n"
        "3. Pada **Simulasi Kabel Koaksial**, isi a, b, εr, L, V, dan f. Syarat: **b > a**.\n"
        "4. Hasil, gambar SVG, tabel, dan grafik langsung diperbarui saat nilai berubah.\n"
        "5. Titik oranye pada grafik menunjukkan nilai parameter Anda saat ini.\n"
        "6. Buka **Perbandingan Hasil Simulasi** untuk membandingkan kedua konfigurasi dengan L, V, f yang sama.\n"
        "7. Baca **Teori dan Persamaan** untuk rumus, simbol, satuan, dan asumsi model.")
    st.subheader("Satuan Input")
    st.dataframe(pd.DataFrame([
        ("r, a, b, D", "mm", "dikonversi ke m (÷ 1000)"), ("L", "km", "dikonversi ke m (× 1000)"),
        ("V", "V", "tidak dikonversi"), ("f", "Hz", "tidak dikonversi"), ("εr", "—", "tanpa satuan")],
        columns=["Besaran", "Satuan input", "Konversi internal ke SI"]), hide_index=True)
    st.subheader("Contoh Nilai Awal")
    st.markdown("- Kawat sejajar: r = 10 mm, D = 1000 mm, L = 10 km, εr = 1,0006 (udara), V = 110 kV, f = 50 Hz.\n"
                "- Koaksial: a = 5 mm, b = 15 mm, L = 5 km, εr = 2,3 (isolasi polietilena), V = 20 kV, f = 50 Hz.\n"
                "Nilai ini hanya contoh awal dan dapat diubah.")


# =============================================================================
# 8. MAIN: HEADER, SIDEBAR, ROUTER
# =============================================================================
PAGES = {
    "🏠 Beranda": page_home,
    "⚡ Simulasi Kawat Sejajar": page_parallel,
    "🔌 Simulasi Kabel Koaksial": page_coax,
    "📊 Perbandingan Hasil Simulasi": page_compare,
    "📚 Teori dan Persamaan": page_theory,
    "🧭 Panduan Penggunaan": page_guide,
}

with st.sidebar:
    st.markdown("## ⚡ Kapasitansi Saluran")
    choice = st.radio("Navigasi", list(PAGES.keys()), label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**Medan Elektromagnetik**  \nPendidikan Teknik Elektro  \nFakultas Teknik  \nUniversitas Negeri Jakarta  \n**Kelompok 4**")

st.markdown(
    """
<div class="hero">
<h1>⚡ SIMULASI KAPASITANSI SALURAN TRANSMISI</h1>
<p>Analisis Kapasitansi dan Charging Current pada Kawat Sejajar dan Kabel Koaksial</p>
<div class="id">Mata Kuliah: Medan Elektromagnetik &nbsp;|&nbsp; Program Studi: Pendidikan Teknik Elektro &nbsp;|&nbsp;
Fakultas Teknik &nbsp;|&nbsp; Universitas Negeri Jakarta &nbsp;|&nbsp; Kelompok 4</div>
</div>
""",
    unsafe_allow_html=True,
)

PAGES[choice]()
st.markdown("---")
st.caption("Simulasi berbasis model analitik ideal (Hayt & Buck, Bab 6) — bukan hasil pengukuran eksperimen langsung.")
