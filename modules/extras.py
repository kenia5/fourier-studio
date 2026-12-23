import streamlit as st
import numpy as np
import sympy as sp
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.integrate import quad

t = sp.Symbol('t', real=True)
w = sp.Symbol('w', real=True)

def to_sym(val):
    if isinstance(val, (sp.Expr, sp.Symbol, sp.Integer, sp.Rational)):
        return val
    try:
        num = float(val)
        return sp.nsimplify(num, rational=True)
    except Exception:
        return sp.sympify(val)

def render_verify_user_answer(exact_a0: float, exact_an: list, exact_bn: list):
    with st.container(border=True):
        st.subheader("🎯 Modo: Verifica mi respuesta")
        st.caption("Ingresa tus coeficientes calculados a mano y los compararemos con la solución exacta.")
        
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
                st.success("🎉 ¡Excelente! Tu respuesta coincide perfectamente con los coeficientes exactos.")
            else:
                st.error(f"❌ Discrepancias: Error a₀/2: {err_a0:.3f}, Error a₁: {err_a1:.3f}, Error b₁: {err_b1:.3f}.")

def render_fourier_transform_tab(intervals: list):
    st.header("⚡ Transformada de Fourier Continuos X(ω)")
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        t_d = st.slider("Desplazamiento temporal t_d (s):", -5.0, 5.0, 0.0, 0.5)
    with col_s2:
        scale_a = st.slider("Escalamiento temporal a (x(a·t)):", 0.2, 5.0, 1.0, 0.2)
        
    a_sym = to_sym(scale_a)
    td_sym = to_sym(t_d)
    
    # -------------------------------------------------------------
    # PASO A PASO ANALÍTICO DE LA TRANSFORMADA DE FOURIER
    # -------------------------------------------------------------
    with st.container(border=True):
        st.markdown("### 1️⃣ Propiedades y Planteamiento General")
        st.latex(r"X(\omega) = \int_{-\infty}^{\infty} x(t) e^{-j \omega t} \, dt")
        st.markdown("Propiedades de escalamiento y desplazamiento temporal aplicadas:")
        st.latex(rf"x(a(t - t_d)) \stackrel{{\mathcal{{F}}}}{{\longleftrightarrow}} \frac{{1}}{{|a|}} X\left(\frac{{\omega}}{{a}}\right) e^{{-j \omega t_d}} = \frac{{1}}{{|{sp.latex(a_sym)}|}} X\left(\frac{{\omega}}{{{sp.latex(a_sym)}}}\right) e^{{-j \omega ({sp.latex(td_sym)})}}")

    from modules.parser import parse_expression
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    
    with st.container(border=True):
        st.markdown("### 2️⃣ Integración Simbólica por Tramos con Límites Escalados/Desplazados")
        pieces_latex, primitives_latex = [], []
        
        tot_X_w = sp.sympify(0)
        
        for item in sorted_intervals:
            t1_orig, t2_orig = to_sym(item['t1']), to_sym(item['t2'])
            t1_trans = t1_orig / a_sym + td_sym
            t2_trans = t2_orig / a_sym + td_sym
            
            expr = parse_expression(item['expr'])
            # Substitute x(a(t - t_d))
            expr_trans = expr.subs(t, a_sym * (t - td_sym))
            
            pieces_latex.append(rf"\int_{{{sp.latex(t1_trans)}}}^{{{sp.latex(t2_trans)}}} \left({sp.latex(expr_trans)}\right) e^{{-j \omega t}} dt")
            
            try:
                part_int = sp.integrate(expr_trans * sp.exp(-sp.I * w * t), (t, t1_trans, t2_trans))
                tot_X_w += part_int
            except Exception:
                pass
                
        st.latex(r"X(\omega) = " + " + ".join(pieces_latex))
        
        try:
            tot_X_w = sp.simplify(tot_X_w)
        except Exception:
            pass
            
        st.markdown("### 3️⃣ Expresión Analítica Resultante X(ω):")
        st.latex(rf"X(\omega) = {sp.latex(tot_X_w)}")

    st.divider()

    # -------------------------------------------------------------
    # ESPECTRO CONTINUO EN NUMÉRICO (LAMBDIFY FUERA DEL BUCLE)
    # -------------------------------------------------------------
    with st.container(border=True):
        st.markdown("### 📊 Espectros Continuos de Magnitud |X(ω)| y Fase ∠X(ω)")
        
        w_vals = np.linspace(-30.0, 30.0, 1000)
        
        # Build numpy lambdify functions OUTSIDE the frequency loop
        lambdified_tramos = []
        for item in sorted_intervals:
            t1 = float(item['t1']) / scale_a + t_d
            t2 = float(item['t2']) / scale_a + t_d
            expr = parse_expression(item['expr'])
            expr_trans = expr.subs(t, a_sym * (t - td_sym))
            
            f_r = sp.lambdify((t, w), expr_trans * sp.cos(w * t), 'numpy')
            f_i = sp.lambdify((t, w), -expr_trans * sp.sin(w * t), 'numpy')
            lambdified_tramos.append({'t1': t1, 't2': t2, 'f_r': f_r, 'f_i': f_i})
            
        F_vals = []
        for wv in w_vals:
            tot_r, tot_i = 0.0, 0.0
            for tr in lambdified_tramos:
                vr, _ = quad(lambda tv: float(tr['f_r'](tv, wv)), tr['t1'], tr['t2'])
                vi, _ = quad(lambda tv: float(tr['f_i'](tv, wv)), tr['t1'], tr['t2'])
                tot_r += vr
                tot_i += vi
            F_vals.append(complex(tot_r, tot_i))
            
        F_arr = np.array(F_vals)
        mag = np.abs(F_arr)
        phase = np.degrees(np.angle(F_arr))
        
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
            subplot_titles=("Espectro Continuo de Magnitud |X(ω)|", "Espectro Continuo de Fase ∠X(ω) [°]")
        )
        fig.add_trace(go.Scatter(x=w_vals, y=mag, mode='lines', name='|X(ω)|', line=dict(color='#2563eb', width=2.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=w_vals, y=phase, mode='lines', name='∠X(ω)', line=dict(color='#dc2626', width=2)), row=2, col=1)
        
        fig.update_layout(
            height=550, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#0f172a"), margin=dict(l=40, r=40, t=60, b=40),
            xaxis2_title="Frecuencia angular ω [rad/s]"
        )
        st.plotly_chart(fig, width="stretch")
