import streamlit as st
import numpy as np
import sympy as sp
import pandas as pd

from modules.classification import build_piecewise_sympy, evaluate_periodic_signal, normalize_intervals_to_symmetric
from modules.symmetry import analyze_method1_direct, analyze_method2_components, verify_both_methods
from modules.step_by_step import generate_step_by_step_fourier
from modules.conversions import convert_fourier_forms
from modules.visualization import plot_signal_multi_period, plot_reconstruction_and_gibbs
from modules.fourier_series import reconstruct_fourier_series

def get_solved_exercises():
    return [
        {
            'id': 'ex_sawtooth',
            'title': '1. Onda Diente de Sierra (Impar)',
            'icon': '📐',
            'description': 'x(t) = t en [-1, 1], T = 2. a₀ = 0, a➮ = 0, b➮ = 2(-1)ⁿ⁺¹ / (nπ).',
            'period': 2.0,
            'intervals': [{'t1': -1.0, 't2': 1.0, 'expr': 't'}]
        },
        {
            'id': 'ex_square',
            'title': '2. Onda Cuadrada Simétrica (Par)',
            'icon': '🔲',
            'description': 'x(t) = 1 en [-1, 1], 0 en [-2, -1] U [1, 2], T = 4.',
            'period': 4.0,
            'intervals': [
                {'t1': -2.0, 't2': -1.0, 'expr': '0'},
                {'t1': -1.0, 't2': 1.0, 'expr': '1'},
                {'t1': 1.0, 't2': 2.0, 'expr': '0'}
            ]
        },
        {
            'id': 'ex_triangular',
            'title': '3. Onda Triangular Simétrica (Par)',
            'icon': '🔺',
            'description': 'x(t) = 1 - |t| en [-1, 1], T = 2. a₀/2 = 0.5.',
            'period': 2.0,
            'intervals': [{'t1': -1.0, 't2': 1.0, 'expr': '1 - abs(t)'}]
        },
        {
            'id': 'ex_half_rect',
            'title': '4. Rectificada de Media Onda (Sinusoidal)',
            'icon': '📻',
            'description': 'x(t) = sin(π t) en [0, 1], 0 en [-1, 0], T = 2.',
            'period': 2.0,
            'intervals': [
                {'t1': -1.0, 't2': 0.0, 'expr': '0'},
                {'t1': 0.0, 't2': 1.0, 'expr': 'sin(pi*t)'}
            ]
        },
        {
            'id': 'ex_pulse_train',
            'title': '5. Pulso Rectangular Aperiódico / Tren de Pulsos',
            'icon': '📊',
            'description': 'Ancho t = 1, Amplitud = 2, en T = 4.',
            'period': 4.0,
            'intervals': [
                {'t1': -2.0, 't2': -0.5, 'expr': '0'},
                {'t1': -0.5, 't2': 0.5, 'expr': '2'},
                {'t1': 0.5, 't2': 2.0, 'expr': '0'}
            ]
        },
        {
            'id': 'ex_full_rect',
            'title': '6. Rectificada de Onda Completa |sin(π t)|',
            'icon': '⚡',
            'description': 'x(t) = |sin(π t)| en [-0.5, 0.5], T = 1.',
            'period': 1.0,
            'intervals': [{'t1': -0.5, 't2': 0.5, 'expr': 'abs(sin(pi*t))'}]
        }
    ]

def mostrar_detalle(intervals: list, period: float, title: str = "Detalle Analítico de la Señal"):
    st.subheader(f"🔍 {title}")
    
    sym_intervals = normalize_intervals_to_symmetric(intervals, period)
    piecewise_expr = build_piecewise_sympy(sym_intervals, period=period)
    
    # Always visible summary
    s_step = generate_step_by_step_fourier(sym_intervals, period, num_table_harmonics=5)
    
    st.info(f"📌 **Resumen General**: Período $T_0 = {period}$, Frecuencia $\omega_0 = \frac{{2\pi}}{{T_0}} = {2.0*np.pi/period:.4f}$ rad/s | {s_step['verification_msg']}")
    
    st.markdown("### 📋 Resumen de Coeficientes de Fourier")
    col_a0, col_an, col_bn = st.columns(3)
    with col_a0: st.latex(s_step['a0_exact_latex'])
    with col_an: st.latex(s_step['an_exact_latex'])
    with col_bn: st.latex(s_step['bn_exact_latex'])
    
    st.dataframe(pd.DataFrame(s_step['table_rows']), use_container_width=True)
    
    # Toggle "Expandir todos"
    expand_all = st.toggle("📂 Expandir todos los pasos analíticos", value=False)
    
    with st.expander("1️⃣ Paso 0: Clasificación y Análisis de Paridad (Métodos 1 y 2)", expanded=expand_all):
        m1 = analyze_method1_direct(sym_intervals, period)
        m2 = analyze_method2_components(sym_intervals, period)
        coinciden, msg = verify_both_methods(m1, m2)
        
        st.markdown("#### Método 1: Directo")
        st.latex(m1['latex_summary'])
        st.markdown("#### Método 2: Componentes")
        st.latex(m2['latex_summary'])
        st.latex(msg)

    with st.expander("2️⃣ Paso 1: Desarrollo Simbólico Paso a Paso sin Saltos (a₀)", expanded=expand_all):
        for line in s_step['steps_a0']:
            if line.startswith(r"\textbf"):
                st.markdown(line)
            else:
                st.latex(line)

    with st.expander("3️⃣ Paso 2: Desarrollo Simbólico Paso a Paso (aₙ)", expanded=expand_all):
        for line in s_step['steps_an']:
            if line.startswith(r"\textbf"):
                st.markdown(line)
            else:
                st.latex(line)

    with st.expander("4️⃣ Paso 3: Desarrollo Simbólico Paso a Paso (bₙ)", expanded=expand_all):
        for line in s_step['steps_bn']:
            if line.startswith(r"\textbf"):
                st.markdown(line)
            else:
                st.latex(line)

    with st.expander("5️⃣ Paso 4: Conversión de Formas (Trigonométrica ⇄ Exponencial ⇄ Amplitud-Fase)", expanded=expand_all):
        conv = convert_fourier_forms(s_step['a0_half'], s_step['an_list_num'], s_step['bn_list_num'], period)
        for f in conv['latex_formulas']:
            st.latex(f)
        st.dataframe(conv['df_comparison'], use_container_width=True)
        st.success(conv['verification'])

    st.markdown("---")
    st.subheader("📊 Visualización Gráfica Interactiva")
    
    t_plot = np.linspace(-1.5 * period, 1.5 * period, 1000)
    y_plot = evaluate_periodic_signal(piecewise_expr, t_plot, t_start=-period/2.0, period=period)
    
    t_slider = st.slider("Punto animado t [s]:", float(t_plot[0]), float(t_plot[-1]), 0.0, step=0.05)
    fig_sig = plot_signal_multi_period(sym_intervals, period, num_periods=3, animated_t=t_slider)
    st.plotly_chart(fig_sig, use_container_width=True)
    
    n_harm = st.slider("Armónicos N para la Serie x_N(t):", min_value=1, max_value=30, value=10)
    y_rec = reconstruct_fourier_series(s_step['a0_half'], s_step['an_list_num'], s_step['bn_list_num'], period, t_plot, n_harm)
    fig_rec = plot_reconstruction_and_gibbs(t_plot, y_plot, y_rec, n_harm)
    st.plotly_chart(fig_rec, use_container_width=True)
