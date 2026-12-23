import streamlit as st
import numpy as np
import sympy as sp
import pandas as pd

st.set_page_config(
    page_title="Series y Transformada de Fourier",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

from modules.parser import parse_expression, validate_piecewise_intervals, parse_sinusoid_sum
from modules.classification import build_piecewise_sympy, evaluate_periodic_signal, shift_interval_to_symmetric, normalize_intervals_to_symmetric
from modules.symmetry import analyze_method1_direct, analyze_method2_components, verify_both_methods
from modules.step_by_step import generate_step_by_step_fourier
from modules.conversions import convert_fourier_forms
from modules.visualization import plot_signal_multi_period, plot_reconstruction_and_gibbs
from modules.exercises import get_solved_exercises, mostrar_detalle
from modules.explore import render_explore_tab
from modules.extras import render_parseval_thd, render_verify_user_answer, render_fourier_transform_tab
from modules.fourier_series import reconstruct_fourier_series

st.title("📈 Series y Transformada de Fourier")
st.caption("Herramienta interactiva de cátedra (notación oficial y convención $a_0/2$).")

st.sidebar.header("🧭 Navegación")
section = st.sidebar.radio(
    "Seleccione Sección:",
    [
        "1. Serie Trigonométrica",
        "2. Serie Exponencial",
        "3. Ejercicios Resueltos",
        "4. Transformada de Fourier",
        "5. Explorar"
    ]
)

st.sidebar.markdown("---")
st.sidebar.header("⚙️ Entrada de la Señal x(t)")

input_mode = st.sidebar.selectbox("Selector de Modo:", ["Por tramos (Definición por intervalos)", "Suma de senoides"])

if 'intervals' not in st.session_state:
    st.session_state.intervals = [
        {'t1': -1.0, 't2': 1.0, 'expr': '1'},
        {'t1': 1.0, 't2': 3.0, 'expr': '0'}
    ]

intervals_to_use = []
is_periodic = True
period_T0 = 4.0
sinusoid_info = None

if input_mode == "Por tramos (Definición por intervalos)":
    st.sidebar.subheader("Tramos definidos:")
    if st.sidebar.button("➕ Agregar tramo"):
        last_t2 = st.session_state.intervals[-1]['t2'] if st.session_state.intervals else 0.0
        st.session_state.intervals.append({'t1': last_t2, 't2': last_t2 + 2.0, 'expr': '0'})
        
    df_intervals = pd.DataFrame(st.session_state.intervals)
    edited_df = st.sidebar.data_editor(
        df_intervals,
        column_config={
            "t1": st.column_config.NumberColumn("t inicial", format="%.2f"),
            "t2": st.column_config.NumberColumn("t final", format="%.2f"),
            "expr": st.column_config.TextColumn("x(t)", help="Acepta sin, cos, exp, abs, pi, u(t), r(t), delta(t)")
        },
        num_rows="dynamic",
        key="data_editor_tramos"
    )
    intervals_to_use = edited_df.to_dict('records')
    st.session_state.intervals = intervals_to_use
    
    errors = validate_piecewise_intervals(intervals_to_use)
    if errors:
        for err in errors: st.sidebar.error(err)
        st.stop()
        
    min_t = min(float(item['t1']) for item in intervals_to_use)
    max_t = max(float(item['t2']) for item in intervals_to_use)
    period_T0 = max_t - min_t

else:
    expr_senoide = st.sidebar.text_input("Expresión suma de senoides:", value="3 + 2*cos(2*t + 30) + sin(4*t - 45)")
    unit_angle = st.sidebar.radio("Unidad del ángulo:", ["Grados (°)", "Radianes (rad)"])
    
    try:
        sinusoid_info = parse_sinusoid_sum(expr_senoide, angle_unit="deg" if "Grados" in unit_angle else "rad")
        if sinusoid_info['is_periodic']:
            is_periodic = True
            period_T0 = sinusoid_info['T0']
            st.sidebar.success(f"✔ Periódica: T₀ = {period_T0:.4f} s | ω₀ = {sinusoid_info['w0']:.4f} rad/s")
            intervals_to_use = [{'t1': -period_T0/2.0, 't2': period_T0/2.0, 'expr': str(sinusoid_info['sympy_expr'])}]
        else:
            is_periodic = False
            st.sidebar.warning(f"⚠️ Señal Aperiódica: {sinusoid_info.get('reason', '')}")
            st.sidebar.info("💡 Se sugiere analizar mediante la Transformada de Fourier (Sección 4).")
            period_T0 = 4.0
            intervals_to_use = [{'t1': -2.0, 't2': 2.0, 'expr': expr_senoide}]
    except Exception as e:
        st.sidebar.error(f"Error al analizar la suma de senoides: {str(e)}")
        st.stop()

min_t_raw = min(float(item['t1']) for item in intervals_to_use)
max_t_raw = max(float(item['t2']) for item in intervals_to_use)
is_sym, t_sym_min, t_sym_max, shift_msg = shift_interval_to_symmetric(min_t_raw, max_t_raw, period_T0)

if not is_sym and shift_msg:
    st.info(shift_msg)

sym_intervals = normalize_intervals_to_symmetric(intervals_to_use, period_T0)

# SECTION ROUTING
if section == "1. Serie Trigonométrica":
    st.header("1️⃣ Serie Trigonométrica de Fourier")
    mostrar_detalle(sym_intervals, period_T0, title="Análisis de la Señal Personalizada")
    
    st.markdown("---")
    s_step = generate_step_by_step_fourier(sym_intervals, period_T0, num_table_harmonics=10)
    render_parseval_thd(s_step['a0_half'], s_step['an_list_num'], s_step['bn_list_num'], sym_intervals, period_T0)
    
    st.markdown("---")
    render_verify_user_answer(s_step['a0_half'], s_step['an_list_num'], s_step['bn_list_num'])

elif section == "2. Serie Exponencial":
    st.header("2️⃣ Serie Exponencial Compleja y Conversión")
    s_step = generate_step_by_step_fourier(sym_intervals, period_T0, num_table_harmonics=10)
    
    if st.button("🔄 Convertir Representaciones (Trigonométrica ⇄ Exponencial ⇄ Amplitud-Fase)"):
        conv = convert_fourier_forms(s_step['a0_half'], s_step['an_list_num'], s_step['bn_list_num'], period_T0)
        for f in conv['latex_formulas']:
            st.latex(f)
        st.dataframe(conv['df_comparison'], use_container_width=True)
        st.success(conv['verification'])
    else:
        conv = convert_fourier_forms(s_step['a0_half'], s_step['an_list_num'], s_step['bn_list_num'], period_T0)
        st.dataframe(conv['df_comparison'], use_container_width=True)

elif section == "3. Ejercicios Resueltos":
    st.header("📚 Banco de Ejercicios Resueltos")
    exercises = get_solved_exercises()
    
    cols = st.columns(3)
    selected_ex = None
    
    for idx, ex in enumerate(exercises):
        with cols[idx % 3]:
            st.markdown(f"#### {ex['icon']} {ex['title']}")
            st.caption(ex['description'])
            if st.button(f"Ver Solución Completa", key=f"btn_ex_{ex['id']}"):
                selected_ex = ex
                
    st.markdown("---")
    if selected_ex:
        mostrar_detalle(selected_ex['intervals'], selected_ex['period'], title=selected_ex['title'])
    else:
        # Default show exercise 1
        mostrar_detalle(exercises[0]['intervals'], exercises[0]['period'], title=exercises[0]['title'])

elif section == "4. Transformada de Fourier":
    render_fourier_transform_tab(sym_intervals)

elif section == "5. Explorar":
    render_explore_tab()

st.markdown("---")
st.caption("Desarrollado en Python & Streamlit segun formulario de catedra.")
