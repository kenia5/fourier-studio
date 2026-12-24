import streamlit as st
import numpy as np
import sympy as sp
import pandas as pd

from modules.classification import build_piecewise_sympy, evaluate_periodic_signal, normalize_intervals_to_symmetric
from modules.symmetry import analyze_method1_direct, analyze_method2_components, verify_both_methods
from modules.step_by_step import generate_step_by_step_fourier, build_piecewise_latex, get_exact_w0_str, fmt_num
from modules.conversions import convert_fourier_forms
from modules.visualization import (
    plot_signal_multi_period, plot_reconstruction_and_gibbs,
    plot_periodicity_check_v2, plot_parity_direct_v2, plot_parity_components_v2
)
from modules.fourier_series import reconstruct_fourier_series

def get_solved_exercises():
    return [
        {
            'id': 'ex_sawtooth',
            'title': '1. Onda Diente de Sierra (Impar)',
            'icon': '📐',
            'description': 'x(t) = t en [-1, 1], T = 2. a₀ = 0, aₙ = 0, bₙ = 2(-1)ⁿ⁺¹ / (nπ).',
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
            'title': '5. Tren de Pulsos Rectangulares',
            'icon': '📊',
            'description': 'Onda periódica de pulsos rectangulares de amplitud 2 y ancho 1 en T₀ = 4.',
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

def mostrar_detalle(intervals: list, period: float, title: str = "Detalle Analítico de la Señal", sinusoid_info: dict = None):
    st.subheader(f"🔍 {title}")
    
    sym_intervals = normalize_intervals_to_symmetric(intervals, period)
    piecewise_expr = build_piecewise_sympy(sym_intervals, period=period)
    
    m1 = analyze_method1_direct(sym_intervals, period)
    m2 = analyze_method2_components(sym_intervals, period)
    coinciden, msg_coincide = verify_both_methods(m1, m2)
    parity = m1['parity']
    
    # Navigation jump links
    st.markdown("[📋 Datos](#datos-del-ejercicio) | [🎯 Resultado](#resultado) | [0️⃣ Paso 0](#paso-0-clasificacion-y-paridad) | [1️⃣ Paso 1](#paso-1-coeficiente-a0) | [2️⃣ Paso 2](#paso-2-coeficiente-an) | [3️⃣ Paso 3](#paso-3-coeficiente-bn) | [4️⃣ Paso 4](#paso-4-conversion-y-serie-final) | [📊 Gráficas](#visualizacion-grafica)")
    
    # -------------------------------------------------------------
    # CARD 1: DATOS DEL EJERCICIO
    # -------------------------------------------------------------
    with st.container(border=True):
        st.markdown("<a name='datos-del-ejercicio'></a>", unsafe_allow_html=True)
        st.markdown("### 📋 Datos del Ejercicio")
        
        pw_latex = build_piecewise_latex(sym_intervals)
        st.latex(pw_latex)
        
        col_meta1, col_meta2 = st.columns(2)
        w0_exact = get_exact_w0_str(period)
        
        with col_meta1:
            st.markdown(f"**Período $T_0$:** `{fmt_num(period)} s`")
            st.markdown(r"**Frecuencia fundamental $\omega_0$:** `" + w0_exact + r"` rad/s")
            st.markdown(f"**Intervalo de integración:** `[{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}]`")
            
        with col_meta2:
            st.markdown("**Periodicidad:** `Periódica x(t + T₀) = x(t)`")
            st.markdown(f"**Clasificación de paridad:** `{parity}`")
            st.markdown(f"**Intervalo simétrico fundamental:** `[-T₀/2, T₀/2] = [{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}]`")
            
        st.markdown("---")
        calc_options = ["Original x(t)"]
        if parity != 'IMPAR':
            calc_options.append("Componente par x_p(t)")
        if parity != 'PAR':
            calc_options.append("Componente impar x_i(t)")
            
        mode_sel = st.radio("Modo de cálculo:", options=calc_options, horizontal=True, key=f"mode_sel_{title}_{period}")
        
        if "Original" in mode_sel:
            calc_mode = "original"
            use_shortcut = False
        elif "par" in mode_sel:
            calc_mode = "even"
            use_shortcut = st.toggle(
                "⚡ Usar atajo por simetría (integrar solo en [0, T₀/2] con factor 4/T₀)",
                value=False,
                key=f"shortcut_{title}_{period}"
            )
        else:
            calc_mode = "odd"
            use_shortcut = st.toggle(
                "⚡ Usar atajo por simetría (integrar solo en [0, T₀/2] con factor 4/T₀)",
                value=False,
                key=f"shortcut_{title}_{period}"
            )
            
        s_step = generate_step_by_step_fourier(sym_intervals, period, num_table_harmonics=5, calc_mode=calc_mode, use_shortcut=use_shortcut, _sinusoid_info=sinusoid_info)
        
        with st.container(border=True):
            st.markdown("#### 🛣️ Ruta de Cálculo Activa")
            col_p1, col_p2, col_p3 = st.columns(3)
            with col_p1:
                st.markdown(f"**Función:** `${s_step['func_used_str']}$`")
            with col_p2:
                st.markdown(f"**Intervalo de integración:** `{s_step['interval_used_str']}`")
            with col_p3:
                st.markdown(f"**Factor multiplicativo:** `${s_step['factor_used_str']}$`")

        st.markdown("#### Tabla: Se integrará:")
        st.dataframe(pd.DataFrame(s_step['table_se_integrara']), width="stretch")

    # -------------------------------------------------------------
    # CARD 2: RESULTADO (SIEMPRE VISIBLE)
    # -------------------------------------------------------------
    with st.container(border=True):
        st.markdown("<a name='resultado'></a>", unsafe_allow_html=True)
        st.markdown("### 🎯 Resultado Coeficientes y Serie Final")
        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1: st.latex(s_step['a0_exact_latex'])
        with col_r2: st.latex(s_step['an_exact_latex'])
        with col_r3: st.latex(s_step['bn_exact_latex'])
        
        st.markdown("**Serie de Fourier final:**")
        st.latex(s_step['series_final_latex'])
        st.success(f"{s_step['verification_msg']}")

    st.divider()

    # -------------------------------------------------------------
    # CARD 3: PASO 0: CLASIFICACIÓN Y PARIDAD + VISUALIZACIONES (D1..D5)
    # -------------------------------------------------------------
    with st.container(border=True):
        st.markdown("<a name='paso-0-clasificacion-y-paridad'></a>", unsafe_allow_html=True)
        st.markdown("### 0️⃣ Paso 0: Clasificación, Periodicidad y Análisis de Paridad")
        
        st.markdown("#### 1. Verificación de Periodicidad $x(t + \\tau) = x(t)$")
        tau_val = st.slider("Desplazamiento $\\tau$ [s]:", min_value=-float(period), max_value=float(period), value=float(period), step=0.1, key=f"tau_slide_{title}_{period}")
        fig_per, per_msg = plot_periodicity_check_v2(sym_intervals, period, tau_val)
        st.plotly_chart(fig_per, width="stretch")
        if "✔" in per_msg:
            st.success(per_msg)
        else:
            st.warning(per_msg)

        st.markdown("---")
        st.markdown("#### 2. Método 1: Directo (Comparación $x(-t)$ vs $\\pm x(t)$)")
        st.table(pd.DataFrame(m1['rows']).rename(columns={'tramo_orig': 'Tramo (t1, t2)', 'x_t': 'x(t)', 'tramo_ref': 'Tramo reflejado (-t2, -t1)', 'x_minus_t': 'x(-t)', 'is_even': '¿x(-t) = x(t)?', 'is_odd': '¿x(-t) = -x(t)?'}))
        st.latex(m1['latex_summary'])
        
        test_t0 = st.slider("Punto de prueba $t_0$ [s]:", min_value=0.0, max_value=float(period/2.0), value=float(period/4.0), step=0.05, key=f"t0_slide_{title}_{period}")
        fig_m1, v_pos, v_neg = plot_parity_direct_v2(sym_intervals, period, test_t0)
        st.plotly_chart(fig_m1, width="stretch")
        st.info(f"📍 Punto de prueba: $x({test_t0:.2f}) = {v_pos:.4f}$, $x({-test_t0:.2f}) = {v_neg:.4f}$. Conclusión: **{parity}**.")

        st.markdown("---")
        st.markdown("#### 3. Método 2: Componentes ($x_p(t)$ e $x_i(t)$)")
        st.latex(r"x_p(t) = \frac{x(t) + x(-t)}{2}, \quad x_i(t) = \frac{x(t) - x(-t)}{2}")
        st.table(pd.DataFrame(m2['rows']).rename(columns={'tramo': 'Tramo (t1, t2)', 'xp_t': 'x_p(t)', 'xi_t': 'x_i(t)', 'sum_check': 'x_p(t) + x_i(t)'}))
        st.latex(m2['latex_summary'])
        
        fig_m2 = plot_parity_components_v2(sym_intervals, period)
        st.plotly_chart(fig_m2, width="stretch")
        
        if coinciden:
            st.success(msg_coincide)
        else:
            st.error(msg_coincide)

    st.divider()

    # -------------------------------------------------------------
    # CARD 4: PASO 1: COEFICIENTE a0
    # -------------------------------------------------------------
    with st.container(border=True):
        st.markdown("<a name='paso-1-coeficiente-a0'></a>", unsafe_allow_html=True)
        col_h1, col_h2 = st.columns([2, 1])
        with col_h1: st.markdown("### 1️⃣ Paso 1: Coeficiente a₀")
        with col_h2: st.caption(f"📌 **Intervalo:** `{s_step['interval_used_str']}` | **Factor:** `${s_step['factor_used_str']}$` | **Función:** `${s_step['func_used_str']}$` ")
        
        for kind, content in s_step['steps_a0']:
            if kind == "md":
                st.markdown(content)
            else:
                st.latex(content)

    st.divider()

    # -------------------------------------------------------------
    # CARD 5: PASO 2: COEFICIENTE an
    # -------------------------------------------------------------
    with st.container(border=True):
        st.markdown("<a name='paso-2-coeficiente-an'></a>", unsafe_allow_html=True)
        col_h1, col_h2 = st.columns([2, 1])
        with col_h1: st.markdown("### 2️⃣ Paso 2: Coeficiente aₙ")
        with col_h2: st.caption(f"📌 **Intervalo:** `{s_step['interval_used_str']}` | **Factor:** `${s_step['factor_used_str']}$` | **Función:** `${s_step['func_used_str']}$` ")
        
        for kind, content in s_step['steps_an']:
            if kind == "md":
                st.markdown(content)
            else:
                st.latex(content)

    st.divider()

    # -------------------------------------------------------------
    # CARD 6: PASO 3: COEFICIENTE bn
    # -------------------------------------------------------------
    with st.container(border=True):
        st.markdown("<a name='paso-3-coeficiente-bn'></a>", unsafe_allow_html=True)
        col_h1, col_h2 = st.columns([2, 1])
        with col_h1: st.markdown("### 3️⃣ Paso 3: Coeficiente bₙ")
        with col_h2: st.caption(f"📌 **Intervalo:** `{s_step['interval_used_str']}` | **Factor:** `${s_step['factor_used_str']}$` | **Función:** `${s_step['func_used_str']}$` ")
        
        for kind, content in s_step['steps_bn']:
            if kind == "md":
                st.markdown(content)
            else:
                st.latex(content)

    st.divider()

    # -------------------------------------------------------------
    # CARD 7: PASO 4: CONVERSIÓN DE FORMAS Y SERIE EXPONENCIAL
    # -------------------------------------------------------------
    with st.container(border=True):
        st.markdown("<a name='paso-4-conversion-y-serie-final'></a>", unsafe_allow_html=True)
        st.markdown("### 4️⃣ Paso 4: Conversión de Formas y Serie Exponencial (cₙ)")
        
        for kind, content in s_step['steps_cn']:
            if kind == "md":
                st.markdown(content)
            else:
                st.latex(content)
                
        conv = convert_fourier_forms(s_step['a0_half'], s_step['an_list_num'], s_step['bn_list_num'], period)
        for kind, content in conv['conversion_steps']:
            if kind == "md":
                st.markdown(content)
            else:
                st.latex(content)
                
        st.dataframe(conv['df_comparison'], width="stretch")
        st.success(conv['verification'])

    st.divider()

    # -------------------------------------------------------------
    # CARD 8: VISUALIZACIÓN GRÁFICA (DOS GRÁFICAS PRINCIPALES)
    # -------------------------------------------------------------
    with st.container(border=True):
        st.markdown("<a name='visualizacion-grafica'></a>", unsafe_allow_html=True)
        st.markdown("### 📊 Visualización Gráfica y Reconstrucción")
        
        t_plot = np.linspace(-1.5 * period, 1.5 * period, 1000)
        y_plot = evaluate_periodic_signal(piecewise_expr, t_plot, t_start=-period/2.0, period=period)
        
        col_g1, col_g2 = st.columns(2)
        
        with col_g1:
            st.markdown("#### (a) Señal original en varios períodos")
            t_slider = st.slider("Punto animado t [s]:", float(t_plot[0]), float(t_plot[-1]), 0.0, step=0.05, key=f"t_slide_{title}_{period}")
            fig_sig = plot_signal_multi_period(sym_intervals, period, num_periods=3, animated_t=t_slider)
            st.plotly_chart(fig_sig, width="stretch")
            
        with col_g2:
            st.markdown("#### (b) Reconstrucción x(t) vs x_N(t)")
            col_ctrl1, col_ctrl2 = st.columns([2, 1])
            with col_ctrl1:
                n_harm = st.slider("Armónicos N:", min_value=1, max_value=30, value=10, key=f"nharm_slide_{title}_{period}")
            with col_ctrl2:
                anim_click = st.button("▶ Animar", key=f"anim_btn_{title}_{period}")
                
            reconstruct_area = st.empty()
            
            if anim_click:
                import time
                for k_anim in range(1, 31):
                    with reconstruct_area.container():
                        st.latex(rf"x_{{{k_anim}}}(t) = \frac{{a_0}}{{2}} + \sum_{{n=1}}^{{{k_anim}}} \left[ a_n \cos(n\omega_0 t) + b_n \sin(n\omega_0 t) \right]")
                        y_rec_k = reconstruct_fourier_series(s_step['a0_half'], s_step['an_list_num'], s_step['bn_list_num'], period, t_plot, k_anim)
                        fig_rec_k, ecm_k = plot_reconstruction_and_gibbs(t_plot, y_plot, y_rec_k, k_anim)
                        st.plotly_chart(fig_rec_k, width="stretch")
                        time.sleep(0.08)
            else:
                with reconstruct_area.container():
                    y_rec = reconstruct_fourier_series(s_step['a0_half'], s_step['an_list_num'], s_step['bn_list_num'], period, t_plot, n_harm)
                    st.latex(rf"x_{{{n_harm}}}(t) = \frac{{a_0}}{{2}} + \sum_{{n=1}}^{{{n_harm}}} \left[ a_n \cos(n\omega_0 t) + b_n \sin(n\omega_0 t) \right]")
                    fig_rec, ecm = plot_reconstruction_and_gibbs(t_plot, y_plot, y_rec, n_harm)
                    st.plotly_chart(fig_rec, width="stretch")
