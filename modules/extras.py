import streamlit as st
import numpy as np
import math
import sympy as sp
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.integrate import quad

t = sp.Symbol('t', real=True)
w = sp.Symbol('w', real=True)

def render_parseval_thd(a0_half: float, an_vals: list, bn_vals: list, intervals: list, period: float):
    st.subheader("⚡ Análisis de Potencia (Parseval) y THD")
    
    # Total power P_total = 1/T integral x^2(t) dt
    from modules.parser import parse_expression
    total_power_num = 0.0
    for item in intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        expr = parse_expression(item['expr'])
        f_sq = sp.lambdify(t, expr**2, 'numpy')
        val, _ = quad(lambda tv: float(f_sq(tv)), t1, t2)
        total_power_num += val
        
    P_total = (1.0 / period) * total_power_num
    
    # Harmonic power P_N = (a0/2)^2 + 0.5 * sum(an^2 + bn^2)
    N = len(an_vals)
    P_N = (a0_half ** 2) + 0.5 * sum((an**2 + bn**2) for an, bn in zip(an_vals, bn_vals))
    
    # THD calculation
    fund_power = an_vals[0]**2 + bn_vals[0]**2 if len(an_vals) > 0 else 0.0
    if fund_power > 1e-6:
        harm_power_sum = sum((an_vals[k]**2 + bn_vals[k]**2) for k in range(1, N))
        thd_percent = (math.sqrt(harm_power_sum) / math.sqrt(fund_power)) * 100.0
    else:
        thd_percent = 0.0
        
    st.latex(r"P_{\text{total}} = \frac{1}{T_0} \int_{T_0} x^2(t) \, dt = " + f"{P_total:.4f}" + r" \text{ W}")
    st.latex(r"P_N = \left(\frac{a_0}{2}\right)^2 + \frac{1}{2} \sum_{n=1}^N (a_n^2 + b_n^2) = " + f"{P_N:.4f}" + r" \text{ W}")
    st.latex(r"\text{THD} = \frac{\sqrt{\sum_{n=2}^N (a_n^2 + b_n^2)}}{\sqrt{a_1^2 + b_1^2}} \times 100\% = " + f"{thd_percent:.2f}\%")
    
    ratio = (P_N / P_total * 100.0) if P_total > 1e-6 else 100.0
    st.success(f"✔ Teorema de Parseval cumplido: El conjunto de N={N} armónicos retiene el {ratio:.2f}% de la potencia total de la señal.")

def render_verify_user_answer(exact_a0: float, exact_an: list, exact_bn: list):
    st.subheader("🎯 Modo: Verifica mi respuesta")
    st.caption("Ingresa tus coeficientes calculados a mano y el sistema los comparará con la solución matemática exactas.")
    
    col_u1, col_u2, col_u3 = st.columns(3)
    with col_u1:
        user_a0_half = st.number_input("Tu término constante a₀/2:", value=0.0, step=0.1)
    with col_u2:
        user_a1 = st.number_input("Tu coeficiente a₁:", value=0.0, step=0.1)
    with col_u3:
        user_b1 = st.number_input("Tu coeficiente b₁:", value=0.0, step=0.1)
        
    if st.button("🔍 Verificar mi solución"):
        err_a0 = abs(user_a0_half - exact_a0)
        err_a1 = abs(user_a1 - (exact_an[0] if exact_an else 0.0))
        err_b1 = abs(user_b1 - (exact_bn[0] if exact_bn else 0.0))
        
        if err_a0 < 1e-3 and err_a1 < 1e-3 and err_b1 < 1e-3:
            st.success("🎉 ¡Excelente! Tu respuesta coincide perfectamente con los coeficientes de Fourier exactos.")
        else:
            st.error(f"❌ Existen discrepancias: Error a₀/2: {err_a0:.3f}, Error a₁: {err_a1:.3f}, Error b₁: {err_b1:.3f}. Revisa tus primitivas de integración.")

def render_fourier_transform_tab(intervals: list):
    st.header("⚡ Transformada de Fourier Continuos X(ω)")
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        t_d = st.slider("Desplazamiento temporal t_d (s):", -5.0, 5.0, 0.0, 0.5)
    with col_s2:
        scale_a = st.slider("Escalamiento temporal a (x(a·t)):", 0.2, 5.0, 1.0, 0.2)
        
    st.latex(r"x(t - t_d) \stackrel{\mathcal{F}}{\longleftrightarrow} X(\omega) e^{-j \omega t_d}")
    st.latex(r"x(a t) \stackrel{\mathcal{F}}{\longleftrightarrow} \frac{1}{|a|} X\left(\frac{\omega}{a}\right)")
    
    from modules.parser import parse_expression
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    
    w_vals = np.linspace(-30.0, 30.0, 1000)
    F_vals = []
    
    for wv in w_vals:
        tot_r, tot_i = 0.0, 0.0
        for item in sorted_intervals:
            t1 = float(item['t1']) / scale_a + t_d
            t2 = float(item['t2']) / scale_a + t_d
            expr = parse_expression(item['expr'])
            
            f_r = sp.lambdify(t, expr * sp.cos(wv * t), 'numpy')
            f_i = sp.lambdify(t, -expr * sp.sin(wv * t), 'numpy')
            
            vr, _ = quad(lambda tv: float(f_r(tv)), t1, t2)
            vi, _ = quad(lambda tv: float(f_i(tv)), t1, t2)
            tot_r += vr / scale_a
            tot_i += vi / scale_a
        F_vals.append(complex(tot_r, tot_i))
        
    F_arr = np.array(F_vals)
    mag = np.abs(F_arr)
    phase = np.degrees(np.angle(F_arr))
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, subplot_titles=("Espectro Continuo de Magnitud |X(ω)|", "Espectro Continuo de Fase ∠X(ω) [°]"))
    fig.add_trace(go.Scatter(x=w_vals, y=mag, mode='lines', name='|X(ω)|', line=dict(color='#2563eb', width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=w_vals, y=phase, mode='lines', name='∠X(ω)', line=dict(color='#dc2626', width=2)), row=2, col=1)
    
    fig.update_layout(
        height=550, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#0f172a"),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    st.plotly_chart(fig, use_container_width=True)
