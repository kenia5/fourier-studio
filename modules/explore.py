import streamlit as st
import numpy as np
import math
import sympy as sp
import plotly.graph_objects as go
from scipy.integrate import quad

def fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}"
    else:
        return f"{val:.4f}".rstrip('0').rstrip('.')

@st.cache_data
def fast_explore_fourier(sig_type: str, amplitude: float, T0: float, duty_cycle: float, dc_offset: float, t_shift: float, N_harmonics: int = 15):
    """
    Cálculo numérico rápido ultra-optimizado con cache para señales de exploración.
    """
    w0 = 2.0 * np.pi / T0
    
    # Define base signal intervals over [-T0/2, T0/2]
    if sig_type == "Pulso Rectangular":
        width = duty_cycle * T0
        t1 = -width / 2.0 + t_shift
        t2 = width / 2.0 + t_shift
        intervals = [
            {'t1': -T0/2.0, 't2': t1, 'expr': f"{dc_offset}"},
            {'t1': t1, 't2': t2, 'expr': f"{amplitude} + {dc_offset}"},
            {'t1': t2, 't2': T0/2.0, 'expr': f"{dc_offset}"}
        ]
    elif sig_type == "Onda Cuadrada":
        width = duty_cycle * T0
        t1 = -T0/2.0 + t_shift
        t2 = -T0/2.0 + width + t_shift
        intervals = [
            {'t1': -T0/2.0, 't2': t2, 'expr': f"{amplitude} + {dc_offset}"},
            {'t1': t2, 't2': T0/2.0, 'expr': f"-{amplitude} + {dc_offset}"}
        ]
    elif sig_type == "Onda Triangular":
        intervals = [
            {'t1': -T0/2.0 + t_shift, 't2': t_shift, 'expr': f"{amplitude}*(1 + 2*(t - {t_shift})/{T0}) + {dc_offset}"},
            {'t1': t_shift, 't2': T0/2.0 + t_shift, 'expr': f"{amplitude}*(1 - 2*(t - {t_shift})/{T0}) + {dc_offset}"}
        ]
    elif sig_type == "Onda Diente de Sierra":
        intervals = [
            {'t1': -T0/2.0 + t_shift, 't2': T0/2.0 + t_shift, 'expr': f"{amplitude}*(t - {t_shift})/({T0}/2) + {dc_offset}"}
        ]
    else: # Suma de Senoides
        intervals = [
            {'t1': -T0/2.0, 't2': T0/2.0, 'expr': f"{amplitude}*cos(2*pi*(t - {t_shift})/{T0}) + 0.5*{amplitude}*sin(4*pi*(t - {t_shift})/{T0}) + {dc_offset}"}
        ]

    from modules.classification import normalize_intervals_to_symmetric
    sym_intervals = normalize_intervals_to_symmetric(intervals, T0)
    
    from modules.parser import parse_expression
    from sympy import lambdify, Symbol
    t_sym = Symbol('t', real=True)
    
    a0_num = 0.0
    for item in sym_intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        expr = parse_expression(item['expr'])
        f_num = lambdify(t_sym, expr, 'numpy')
        val, _ = quad(lambda tv: float(f_num(tv)), t1, t2)
        a0_num += val
        
    a0_half = (1.0 / T0) * a0_num
    
    an_list, bn_list, cn_mags, cn_phases = [], [], [], []
    for k in range(1, N_harmonics + 1):
        an_k, bn_k = 0.0, 0.0
        for item in sym_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = parse_expression(item['expr'])
            f_cos = lambdify(t_sym, expr * sp.cos(k * w0 * t_sym), 'numpy')
            f_sin = lambdify(t_sym, expr * sp.sin(k * w0 * t_sym), 'numpy')
            val_c, _ = quad(lambda tv: float(f_cos(tv)), t1, t2)
            val_s, _ = quad(lambda tv: float(f_sin(tv)), t1, t2)
            an_k += val_c
            bn_k += val_s
            
        an_val = (2.0 / T0) * an_k
        bn_val = (2.0 / T0) * bn_k
        if abs(an_val) < 1e-6: an_val = 0.0
        if abs(bn_val) < 1e-6: bn_val = 0.0
        
        an_list.append(an_val)
        bn_list.append(bn_val)
        
        cn = complex(an_val / 2.0, -bn_val / 2.0)
        cn_mags.append(abs(cn))
        cn_phases.append(np.degrees(np.angle(cn)))
        
    return {
        'w0': w0,
        'a0_half': a0_half,
        'an_list': an_list,
        'bn_list': bn_list,
        'cn_mags': cn_mags,
        'cn_phases': cn_phases,
        'sym_intervals': sym_intervals
    }

def render_explore_tab():
    st.header("🧪 Exploración de Paridad, Desplazamiento y Señales Base")
    st.caption("Ajusta parámetros interactivos en tiempo real sin latencia (cálculo optimizado @st.cache_data).")
    
    col_s1, col_s2 = st.columns([2, 3])
    with col_s1:
        sig_type = st.selectbox(
            "Seleccione Tipo de Señal Base:",
            ["Pulso Rectangular", "Onda Cuadrada", "Onda Triangular", "Onda Diente de Sierra", "Suma de Senoides"]
        )
    with col_s2:
        st.markdown(f"**Modo activo:** `{sig_type}` — explora el efecto del nivel DC y desplazamiento de tiempo en la paridad.")

    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        amp = st.slider("Amplitud A:", 0.1, 10.0, 2.0, 0.1)
        T0 = st.slider("Período T₀ (s):", 0.5, 10.0, 4.0, 0.5)
    with col_c2:
        duty = st.slider("Ciclo de trabajo (Duty Cycle):", 0.1, 0.9, 0.5, 0.05) if sig_type in ["Pulso Rectangular", "Onda Cuadrada"] else 0.5
        dc = st.slider("Nivel DC (Offset en todo el período):", -5.0, 5.0, 0.0, 0.5)
    with col_c3:
        t_shift = st.slider("Desplazamiento de tiempo t_d (s):", -T0/2.0, T0/2.0, 0.0, 0.1)
        
    res = fast_explore_fourier(sig_type, amp, T0, duty, dc, t_shift, N_harmonics=15)
    
    with st.container(border=True):
        st.markdown("### 💡 Propiedades Invariantes vs Variables")
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.info("🔒 **Invariante de Magnitud:** El espectro de magnitud $|c_n|$ **NO cambia** con el desplazamiento de tiempo $t_d$. La energía contenida en cada armónico se preserva.")
        with col_p2:
            st.warning("🔄 **Desplazamiento de Fase y Paridad:** El desplazamiento $t_d$ modifica la paridad de la señal y desplaza linealmente la fase: $\\phi_n \\to \\phi_n - n \\omega_0 t_d$.")

    t_vals = np.linspace(-1.5 * T0, 1.5 * T0, 800)
    w0 = res['w0']
    
    y_sig = np.full_like(t_vals, res['a0_half'])
    for k in range(1, 16):
        y_sig += res['an_list'][k-1] * np.cos(k * w0 * t_vals) + res['bn_list'][k-1] * np.sin(k * w0 * t_vals)
        
    fig_exp = go.Figure()
    fig_exp.add_trace(go.Scatter(x=t_vals, y=y_sig, mode='lines', name=f'{sig_type}', line=dict(color='#2563eb', width=2.5)))
    fig_exp.update_layout(
        title=f"{sig_type} con t_d = {t_shift:.2f} s, V_dc = {dc:.2f}",
        xaxis_title="Tiempo t [s]", yaxis_title="Amplitud",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#0f172a")
    )
    st.plotly_chart(fig_exp, width="stretch")
    
    if st.button("📝 Resolver paso a paso simbólico (SymPy)"):
        from modules.exercises import mostrar_detalle
        mostrar_detalle(res['sym_intervals'], T0, title=f"Desarrollo Simbólico: {sig_type} (t_d = {t_shift:.2f}s)")
