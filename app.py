import streamlit as st
import numpy as np
import sympy as sp
import pandas as pd
import time

st.set_page_config(
    page_title="Calculadora de Señales de Fourier",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------------
# NAVIGATION PENDING QUEUE (APPLIED BEFORE INSTANTIATING WIDGETS)
# -------------------------------------------------------------
if '_pending_nav_view' in st.session_state:
    st.session_state['nav_view'] = st.session_state.pop('_pending_nav_view')
    st.session_state['sidebar_nav_view_radio'] = st.session_state['nav_view']

if '_pending_section' in st.session_state:
    st.session_state['section'] = st.session_state.pop('_pending_section')
    st.session_state['sidebar_section_radio'] = st.session_state['section']

# -------------------------------------------------------------
# SESSION STATE INITIALIZATION
# -------------------------------------------------------------
if 'theme' not in st.session_state:
    st.session_state.theme = 'dark'

if 'section' not in st.session_state:
    st.session_state.section = 'Trigonométrica'

if 'nav_view' not in st.session_state:
    st.session_state.nav_view = 'Datos de la señal'

if 'calc_mode' not in st.session_state:
    st.session_state.calc_mode = 'original'

if 'intervals' not in st.session_state:
    st.session_state.intervals = [
        {'t1': -1.0, 't2': 1.0, 'expr': '1'},
        {'t1': 1.0, 't2': 3.0, 'expr': '0'}
    ]

if 'input_mode' not in st.session_state:
    st.session_state.input_mode = 'Por tramos (Definición por intervalos)'

if 'expr_senoide' not in st.session_state:
    st.session_state.expr_senoide = '3 + 2*cos(2*t + 30) + sin(4*t - 45)'

if 'unit_angle' not in st.session_state:
    st.session_state.unit_angle = 'Grados (°)'

theme = st.session_state.theme

def goto_view(target_view, target_section=None):
    st.session_state['_pending_nav_view'] = target_view
    if target_section:
        st.session_state['_pending_section'] = target_section
    st.rerun()

# -------------------------------------------------------------
# DYNAMIC CSS STYLING (DARK / LIGHT MODE - EXACT COLORS)
# Dark Mode: background #161616, buttons #EFBF04 (text #161616)
# Light Mode: background #E4E4E5, buttons #EFBF04 (text #161616)
# -------------------------------------------------------------
if theme == 'dark':
    css = """
    <style>
    .stApp {
        background-color: #161616 !important;
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"] {
        background-color: #1c1c1e !important;
        border-right: 1px solid #2c2c2e !important;
    }
    .stMarkdown, .stText, p, span, label {
        color: #f8fafc !important;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        font-weight: 700;
    }
    div[data-testid="stHeader"] {
        background-color: rgba(22, 22, 22, 0.95) !important;
    }
    .stButton>button {
        background-color: #EFBF04 !important;
        color: #161616 !important;
        font-weight: bold !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.2rem !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        background-color: #f5d033 !important;
        color: #000000 !important;
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(239, 191, 4, 0.4);
    }
    .stButton>button p, .stButton>button span {
        color: #161616 !important;
        font-weight: bold !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #222226 !important;
        border: 1px solid #3a3a3c !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    }
    .stDataFrame {
        background-color: #222226 !important;
        border-radius: 8px;
    }
    .stTextInput>div>div>input, .stNumberInput>div>div>input, .stSelectbox>div>div {
        background-color: #1c1c1e !important;
        color: #f8fafc !important;
        border: 1px solid #3a3a3c !important;
        border-radius: 6px;
    }
    .badge-info {
        background: rgba(0, 212, 255, 0.15);
        color: #00d4ff;
        padding: 4px 12px;
        border-radius: 6px;
        border: 1px solid #00d4ff;
        font-weight: bold;
    }
    .badge-pink {
        background: rgba(255, 0, 127, 0.15);
        color: #ff007f;
        padding: 4px 12px;
        border-radius: 6px;
        border: 1px solid #ff007f;
        font-weight: bold;
    }
    </style>
    """
else:
    css = """
    <style>
    .stApp {
        background-color: #E4E4E5 !important;
        color: #161616 !important;
    }
    [data-testid="stSidebar"] {
        background-color: #f2f2f3 !important;
        border-right: 1px solid #d1d1d6 !important;
    }
    .stMarkdown, .stText, p, span, label {
        color: #161616 !important;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #161616 !important;
        font-weight: 700;
    }
    div[data-testid="stHeader"] {
        background-color: rgba(228, 228, 229, 0.95) !important;
        color: #161616 !important;
    }
    .stButton>button {
        background-color: #EFBF04 !important;
        color: #161616 !important;
        font-weight: bold !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.2rem !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        background-color: #f5d033 !important;
        color: #000000 !important;
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(239, 191, 4, 0.4);
    }
    .stButton>button p, .stButton>button span {
        color: #161616 !important;
        font-weight: bold !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff !important;
        border: 1px solid #c8c8cd !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
    }
    .stDataFrame {
        background-color: #ffffff !important;
        border-radius: 8px;
    }
    .stTextInput>div>div>input, .stNumberInput>div>div>input, .stSelectbox>div>div {
        background-color: #ffffff !important;
        color: #161616 !important;
        border: 1px solid #c8c8cd !important;
        border-radius: 6px;
    }
    .badge-info {
        background: rgba(37, 99, 235, 0.1);
        color: #2563eb;
        padding: 4px 12px;
        border-radius: 6px;
        border: 1px solid #2563eb;
        font-weight: bold;
    }
    .badge-pink {
        background: rgba(236, 72, 153, 0.1);
        color: #ec4899;
        padding: 4px 12px;
        border-radius: 6px;
        border: 1px solid #ec4899;
        font-weight: bold;
    }
    </style>
    """

st.markdown(css, unsafe_allow_html=True)

# -------------------------------------------------------------
# IMPORTS DE MÓDULOS DE MATEMÁTICA Y VISUALIZACIÓN
# -------------------------------------------------------------
from modules.parser import parse_expression, validate_piecewise_intervals, parse_sinusoid_sum
from modules.classification import build_piecewise_sympy, evaluate_periodic_signal, shift_interval_to_symmetric, normalize_intervals_to_symmetric
from modules.symmetry import analyze_method1_direct
from modules.step_by_step import generate_step_by_step_fourier, generate_step_by_step_exponential, build_piecewise_latex, get_exact_w0_str, fmt_num, componente
from modules.conversions import convert_fourier_forms
from modules.visualization import (
    plot_signal_multi_period, plot_reconstruction_and_gibbs,
    plot_reconstruction_animated, plot_magnitude_phase_spectrums
)
from modules.fourier_series import reconstruct_fourier_series
from modules.explore import render_explore_tab
from modules.extras import render_fourier_transform_tab

# -------------------------------------------------------------
# SIDEBAR (SOLO NAVEGACIÓN, SIN FORMULARIOS DE CÁLCULO)
# -------------------------------------------------------------
st.sidebar.title("Fourier Calc")

# Theme toggle button
if st.sidebar.button("Modo Claro" if theme == 'dark' else "Modo Oscuro", key="btn_toggle_theme"):
    st.session_state.theme = 'light' if theme == 'dark' else 'dark'
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("Sección")

section_options = ["Trigonométrica", "Exponencial", "Transformada de Fourier"]
curr_sec_idx = section_options.index(st.session_state.section) if st.session_state.section in section_options else 0

def on_section_change():
    st.session_state.section = st.session_state.sidebar_section_radio
    st.session_state.nav_view = "Datos de la señal"
    st.session_state.sidebar_nav_view_radio = "Datos de la señal"

st.sidebar.radio(
    "Seleccione Sección:",
    section_options,
    index=curr_sec_idx,
    key="sidebar_section_radio",
    on_change=on_section_change
)

if st.session_state.section in ["Trigonométrica", "Exponencial"]:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Vista")
    
    if st.session_state.section == "Trigonométrica":
        view_options = [
            "Datos de la señal",
            "Descomposición en Componentes",
            "Coeficiente a0",
            "Coeficiente an",
            "Coeficiente bn",
            "Espectros de Magnitud y Fase",
            "Gráficas"
        ]
    else:
        view_options = [
            "Datos de la señal",
            "Descomposición en Componentes",
            "Coeficiente c0",
            "Coeficientes cn",
            "Espectros de Magnitud y Fase",
            "Gráficas"
        ]
        
    curr_view_idx = view_options.index(st.session_state.nav_view) if st.session_state.nav_view in view_options else 0
    
    def on_sidebar_view_change():
        st.session_state.nav_view = st.session_state.sidebar_nav_view_radio

    st.session_state.sidebar_nav_view_radio = st.session_state.nav_view

    st.sidebar.radio(
        "Navegar a:",
        view_options,
        key="sidebar_nav_view_radio",
        on_change=on_sidebar_view_change
    )

# Bloque discreto de Ejemplos Rápidos en el panel lateral
st.sidebar.markdown("---")
st.sidebar.subheader("Ejemplos rápidos")

col_ex1, col_ex2 = st.columns(2)
with col_ex1:
    if st.sidebar.button("Cuadrada", key="btn_ex_sq"):
        st.session_state.intervals = [
            {'t1': -2.0, 't2': -1.0, 'expr': '0'},
            {'t1': -1.0, 't2': 1.0, 'expr': '1'},
            {'t1': 1.0, 't2': 2.0, 'expr': '0'}
        ]
        st.session_state.input_mode = "Por tramos (Definición por intervalos)"
        st.session_state.calc_mode = "original"
        goto_view("Datos de la señal")

    if st.sidebar.button("Triangular", key="btn_ex_tri"):
        st.session_state.intervals = [
            {'t1': -1.0, 't2': 1.0, 'expr': '1 - abs(t)'}
        ]
        st.session_state.input_mode = "Por tramos (Definición por intervalos)"
        st.session_state.calc_mode = "original"
        goto_view("Datos de la señal")

with col_ex2:
    if st.sidebar.button("Diente de sierra", key="btn_ex_saw"):
        st.session_state.intervals = [
            {'t1': -1.0, 't2': 1.0, 'expr': 't'}
        ]
        st.session_state.input_mode = "Por tramos (Definición por intervalos)"
        st.session_state.calc_mode = "original"
        goto_view("Datos de la señal")

    if st.sidebar.button("Rectificada", key="btn_ex_rect"):
        st.session_state.intervals = [
            {'t1': -1.0, 't2': 0.0, 'expr': '0'},
            {'t1': 0.0, 't2': 1.0, 'expr': 'sin(pi*t)'}
        ]
        st.session_state.input_mode = "Por tramos (Definición por intervalos)"
        st.session_state.calc_mode = "original"
        goto_view("Datos de la señal")

# -------------------------------------------------------------
# PARSING & PREPARACIÓN DE LA SEÑAL ACTIVA Y PERÍODO T0 BLOQUEADO
# -------------------------------------------------------------
intervals_to_use = []
is_periodic = True
period_T0 = 4.0
sinusoid_info = None

if st.session_state.input_mode == "Por tramos (Definición por intervalos)":
    intervals_to_use = st.session_state.intervals
    min_t = min(float(item['t1']) for item in intervals_to_use)
    max_t = max(float(item['t2']) for item in intervals_to_use)
    period_T0 = max_t - min_t
else:
    try:
        sinusoid_info = parse_sinusoid_sum(st.session_state.expr_senoide, angle_unit="deg" if "Grados" in st.session_state.unit_angle else "rad")
        if sinusoid_info['is_periodic']:
            is_periodic = True
            period_T0 = sinusoid_info['T0']
            intervals_to_use = [{'t1': -period_T0/2.0, 't2': period_T0/2.0, 'expr': str(sinusoid_info['sympy_expr'])}]
        else:
            is_periodic = False
            period_T0 = 4.0
            intervals_to_use = [{'t1': -2.0, 't2': 2.0, 'expr': st.session_state.expr_senoide}]
    except Exception:
        period_T0 = 4.0
        intervals_to_use = [{'t1': -2.0, 't2': 2.0, 'expr': '1'}]

sym_intervals = normalize_intervals_to_symmetric(intervals_to_use, period_T0)
m1_analysis = analyze_method1_direct(sym_intervals, period_T0)
parity_str = m1_analysis['parity']

# Determine target view for first non-zero calculation
if parity_str == "IMPAR":
    first_calc_view = "Coeficiente bn" if st.session_state.section == "Trigonométrica" else "Coeficientes cn"
else:
    first_calc_view = "Coeficiente a0" if st.session_state.section == "Trigonométrica" else "Coeficiente c0"

calc_mode = st.session_state.get('calc_mode', 'original')

# -------------------------------------------------------------
# HELPER: HEADER DISCRETO CON x(t) EN LATEX, T0 (BLOQUEADO), w0 Y PARIDAD
# -------------------------------------------------------------
def render_unified_header():
    with st.container(border=True):
        col_head1, col_head2 = st.columns([3, 2])
        with col_head1:
            st.markdown("#### Definición matemática x(t)")
            pw_latex = build_piecewise_latex(sym_intervals)
            st.latex(pw_latex)
        with col_head2:
            st.markdown("#### Parámetros de la señal")
            w0_exact = get_exact_w0_str(period_T0)
            st.markdown(f"• **Período $T_0$:** `{fmt_num(period_T0)} s` (Solo lectura)")
            st.markdown(rf"• **Frecuencia fundamental $\omega_0$:**")
            st.latex(rf"\omega_0 = \frac{{2\pi}}{{T_0}} = {w0_exact} \text{{ rad/s}} \approx {(2*np.pi/period_T0):.4f} \text{{ rad/s}}")
            
            parity_badge_class = "badge-info" if parity_str == "PAR" else ("badge-pink" if parity_str == "IMPAR" else "badge-info")
            st.markdown(rf"• **Paridad:** <span class='{parity_badge_class}'>{parity_str}</span>", unsafe_allow_html=True)
            
            if st.button("Componente Par/Impar", key="btn_single_comp_header"):
                goto_view("Descomposición en Componentes")
                        
            if calc_mode != "original":
                mode_name = "Componente Par x_p(t)" if calc_mode == "even" else "Componente Impar x_i(t)"
                st.info(f"Modo de cálculo activo: **{mode_name}**")
                if st.button("Restablecer a x(t) original", key="btn_reset_calc_mode"):
                    st.session_state.calc_mode = "original"
                    st.rerun()

# -------------------------------------------------------------
# HELPER: STYLED HTML TABLE FOR MATHEMATICAL EXPRESSIONS WITHOUT TABULATE OR RAW $
# -------------------------------------------------------------
def df_to_styled_html(df, theme="dark"):
    text_color = "#f8fafc" if theme == "dark" else "#161616"
    border_color = "rgba(255, 255, 255, 0.15)" if theme == "dark" else "rgba(0, 0, 0, 0.15)"
    header_bg = "rgba(255, 255, 255, 0.05)" if theme == "dark" else "rgba(0, 0, 0, 0.05)"
    
    headers = "".join(f"<th style='padding: 8px 14px; text-align: center; color: {text_color}; border-bottom: 2px solid {border_color}; font-weight: 600;'>{col}</th>" for col in df.columns)
    rows_html = []
    for _, row in df.iterrows():
        cells = "".join(f"<td style='padding: 6px 14px; text-align: center; color: {text_color};'>{val}</td>" for val in row.values)
        rows_html.append(f"<tr style='border-bottom: 1px solid {border_color};'>{cells}</tr>")
        
    return f"""
    <div style="overflow-x: auto; margin: 10px 0;">
    <table style="width:100%; border-collapse: collapse; font-size: 0.95rem; color: {text_color}; font-family: sans-serif;">
        <thead>
            <tr style="background-color: {header_bg};">
                {headers}
            </tr>
        </thead>
        <tbody>
            {" ".join(rows_html)}
        </tbody>
    </table>
    </div>
    """

def render_clean_harmonic_table(data, columns=None, key_suffix="", theme="dark"):
    if isinstance(data, list):
        df = pd.DataFrame(data)
    else:
        df = data.copy()
        
    col_t1, col_t2 = st.columns([3, 1])
    with col_t2:
        simplify = st.toggle("Valores numéricos", value=False, key=f"toggle_sim_{key_suffix}")
        
    num_cols_map = {
        'a_n': 'a_n_num',
        'b_n': 'b_n_num',
        'c_n': 'c_n_num',
        '|c_n|': '|c_n|_num',
        'A_n': 'A_n_num',
        'Fase ∠c_n (rad)': 'Fase_rad_num',
        'Fase ∠c_n (°)': 'φ_n_deg_num',
        'φ_n (rad)': 'Fase_rad_num',
        'φ_n (°)': 'φ_n_deg_num',
        'ω_n': 'w_n_num'
    }
    
    if simplify:
        df_disp = pd.DataFrame()
        df_disp['n'] = df['n']
        for col in df.columns:
            if columns is None or col in columns:
                if col == 'n': continue
                if col in num_cols_map and num_cols_map[col] in df.columns:
                    df_disp[col] = df[num_cols_map[col]]
                elif not col.endswith('_num'):
                    df_disp[col] = df[col]
        st.dataframe(df_disp, width="stretch")
    else:
        display_cols = [c for c in df.columns if not c.endswith('_num')]
        if columns:
            display_cols = [c for c in columns if c in display_cols]
        df_disp = df[display_cols]
        html_table = df_to_styled_html(df_disp, theme=theme)
        st.markdown(html_table, unsafe_allow_html=True)

# -------------------------------------------------------------
# SHARED VIEW: INPUT SIGNAL DATA
# -------------------------------------------------------------
def render_input_signal_view_shared():
    st.title("Calculadora de Señales de Fourier")
    st.caption("Ingrese la función por tramos o suma de senoides para iniciar el desarrollo analítico paso a paso.")
    
    with st.container(border=True):
        st.subheader("Entrada de datos de x(t)")
        
        input_mode_sel = st.radio(
            "Modo de entrada:",
            ["Por tramos (Definición por intervalos)", "Suma de senoides"],
            index=0 if st.session_state.input_mode == "Por tramos (Definición por intervalos)" else 1,
            horizontal=True
        )
        st.session_state.input_mode = input_mode_sel
        
        if input_mode_sel == "Por tramos (Definición por intervalos)":
            st.markdown("##### Tramos definidos:")
            
            col_btn_add, col_space = st.columns([1, 4])
            with col_btn_add:
                if st.button("Agregar tramo", key="btn_add_interval_main"):
                    last_t2 = st.session_state.intervals[-1]['t2'] if st.session_state.intervals else 0.0
                    st.session_state.intervals.append({'t1': float(last_t2), 't2': float(last_t2) + 2.0, 'expr': '0'})
                    st.rerun()
                    
            df_intervals = pd.DataFrame(st.session_state.intervals)
            edited_df = st.data_editor(
                df_intervals,
                column_config={
                    "t1": st.column_config.NumberColumn("t inicial", format="%.2f"),
                    "t2": st.column_config.NumberColumn("t final", format="%.2f"),
                    "expr": st.column_config.TextColumn("x(t)", help="Soporta sin, cos, exp, abs, pi, u(t), r(t), delta(t)")
                },
                num_rows="dynamic",
                width="stretch",
                key="data_editor_tramos_main"
            )
            
            # Sanitize and capture intervals on every update
            new_intervals = []
            for row in edited_df.to_dict('records'):
                try:
                    t1_v = float(row.get('t1', 0.0))
                    t2_v = float(row.get('t2', 0.0))
                    expr_v = str(row.get('expr', '0')).strip()
                    new_intervals.append({'t1': t1_v, 't2': t2_v, 'expr': expr_v})
                except Exception:
                    pass
            if new_intervals:
                st.session_state.intervals = new_intervals
            
            errors = validate_piecewise_intervals(st.session_state.intervals)
            if errors:
                for err in errors: st.error(err)
                
            # Read-only period T0 field
            st.text_input(
                "Período fundamental T0 [s] (calculado automáticamente):",
                value=f"{fmt_num(period_T0)} s",
                disabled=True,
                help="El período se calcula de forma exacta como (t_max - t_min)."
            )
            
        else:
            expr_sen = st.text_input("Expresión de suma de senoides:", value=st.session_state.expr_senoide, key="input_expr_senoide")
            st.session_state.expr_senoide = expr_sen
            
            unit_ang = st.radio("Unidad de los ángulos en funciones trigonométricas:", ["Grados (°)", "Radianes (rad)"], horizontal=True, key="radio_unit_angle")
            st.session_state.unit_angle = unit_ang
            
            st.text_input(
                "Período fundamental T0 [s] (calculado automáticamente):",
                value=f"{fmt_num(period_T0)} s",
                disabled=True,
                help="El período se calcula analíticamente a partir del MCD de las frecuencias presentes."
            )
            
        st.markdown("---")
        if st.button("Calcular y Ver Paso a Paso ➔", key="btn_start_calculation"):
            goto_view(first_calc_view)

# -------------------------------------------------------------
# SHARED VIEW: DEDICATED COMPONENTS DECOMPOSITION
# -------------------------------------------------------------
def render_components_decomposition_view_shared():
    st.title("Descomposición en Componentes Par e Impar")
    render_unified_header()
    
    with st.container(border=True):
        st.markdown("### Descomposición Teórica x(t) = x_p(t) + x_i(t)")
        st.markdown("Toda señal periódica $x(t)$ puede descomponerse de forma única en la suma de una componente par $x_p(t)$ y una componente impar $x_i(t)$:")
        st.latex(r"x_p(t) = \frac{x(t) + x(-t)}{2}, \quad x_i(t) = \frac{x(t) - x(-t)}{2}")
        
    comp_par_ivs = componente(sym_intervals, period_T0, 'par')
    comp_impar_ivs = componente(sym_intervals, period_T0, 'impar')
    
    with st.container(border=True):
        with st.expander("Componente par x_p(t) = (x(t) + x(-t)) / 2", expanded=True):
            st.markdown("**Definición por tramos de $x_p(t)$:**")
            st.latex(build_piecewise_latex(comp_par_ivs))
            if st.session_state.section == "Exponencial":
                st.markdown(r"• En la serie exponencial, $x_p(t)$ genera coeficientes $c_n$ puramente reales ($c_n \in \mathbb{R}$).")
                if st.button("Calcular c0 y cn con Componente Par x_p(t)", key="btn_calc_par_exp_view"):
                    st.session_state.calc_mode = "even"
                    goto_view("Coeficiente c0")
            else:
                st.markdown(r"• En la serie trigonométrica, $x_p(t)$ genera el término promedio $a_0$ y coeficientes en coseno $a_n$ ($b_n \equiv 0$).")
                if st.button("Calcular a0 y an con Componente Par x_p(t)", key="btn_calc_par_trig_view"):
                    st.session_state.calc_mode = "even"
                    goto_view("Coeficiente a0")

    with st.container(border=True):
        with st.expander("Componente impar x_i(t) = (x(t) - x(-t)) / 2", expanded=True):
            st.markdown("**Definición por tramos de $x_i(t)$:**")
            st.latex(build_piecewise_latex(comp_impar_ivs))
            if st.session_state.section == "Exponencial":
                st.markdown(r"• En la serie exponencial, $x_i(t)$ genera $c_0 = 0$ y coeficientes $c_n$ puramente imaginarios ($c_n \in j\mathbb{R}$).")
                if st.button("Calcular cn con Componente Impar x_i(t)", key="btn_calc_impar_exp_view"):
                    st.session_state.calc_mode = "odd"
                    goto_view("Coeficientes cn")
            else:
                st.markdown(r"• En la serie trigonométrica, $x_i(t)$ genera únicamente coeficientes en seno $b_n$ ($a_0 \equiv 0$ y $a_n \equiv 0$).")
                if st.button("Calcular bn con Componente Impar x_i(t)", key="btn_calc_impar_trig_view"):
                    st.session_state.calc_mode = "odd"
                    goto_view("Coeficiente bn")

# -------------------------------------------------------------
# SECCIÓN: TRIGONOMÉTRICA
# -------------------------------------------------------------
if st.session_state.section == "Trigonométrica":
    
    if st.session_state.nav_view == "Datos de la señal":
        render_input_signal_view_shared()
        
    elif st.session_state.nav_view == "Descomposición en Componentes":
        render_components_decomposition_view_shared()
        
    elif st.session_state.nav_view == "Coeficiente a0":
        st.title("1. Coeficiente a0 (Término Promedio / DC)")
        render_unified_header()
        
        s_step = generate_step_by_step_fourier(sym_intervals, period_T0, num_table_harmonics=5, calc_mode=calc_mode, _sinusoid_info=sinusoid_info)
        
        with st.container(border=True):
            st.markdown("### Desarrollo analítico paso a paso para a0")
            st.caption(rf"Fórmula aplicada: $a_0 = \frac{{1}}{{T_0}} \int_{{-T_0/2}}^{{T_0/2}} x(t) \, dt$")
            
            for kind, content in s_step['steps_a0']:
                if kind == "md":
                    st.markdown(content)
                else:
                    st.latex(content)
                    
            st.markdown("---")
            st.markdown("#### Resultado final de a0:")
            st.latex(s_step['a0_exact_latex'])
            st.success(f"{s_step['verification_msg']}")
            
        col_next, col_blank = st.columns([2, 3])
        with col_next:
            if calc_mode == "odd":
                target_next = "Coeficiente bn"
                label_next = "Siguiente: Coeficiente bₙ ➔"
            elif parity_str == "IMPAR" and calc_mode == "original":
                target_next = "Coeficiente bn"
                label_next = "Siguiente: Coeficiente bₙ ➔"
            else:
                target_next = "Coeficiente an"
                label_next = "Siguiente: Coeficiente aₙ ➔"
                
            if st.button(label_next, key="btn_next_from_a0"):
                goto_view(target_next)

    elif st.session_state.nav_view == "Coeficiente an":
        st.title("2. Coeficientes an (Componentes en Coseno)")
        render_unified_header()
        
        col_lbl, col_inp = st.columns([3, 2])
        with col_inp:
            num_h_an = st.number_input("Cantidad de armónicos N:", min_value=1, max_value=50, value=10, step=1, key="num_h_an_input")
        
        s_step = generate_step_by_step_fourier(sym_intervals, period_T0, num_table_harmonics=int(num_h_an), calc_mode=calc_mode, _sinusoid_info=sinusoid_info)
        
        with st.container(border=True):
            st.markdown("### Desarrollo analítico paso a paso para an")
            st.caption(rf"Fórmula aplicada: $a_n = \frac{{2}}{{T_0}} \int_{{-T_0/2}}^{{T_0/2}} x(t) \cos(n \omega_0 t) \, dt$")
            
            for kind, content in s_step['steps_an']:
                if kind == "md":
                    st.markdown(content)
                else:
                    st.latex(content)
                    
            st.markdown("---")
            st.markdown("#### Resultado final de an:")
            st.latex(s_step['an_exact_latex'])
            
            if s_step['table_rows'] and (calc_mode == "even" or parity_str != "IMPAR"):
                st.markdown("##### Tabla de primeros armónicos:")
                render_clean_harmonic_table(s_step['table_rows'], columns=['n', 'ω_n', 'a_n'], key_suffix="an_table", theme=theme)
                
        col_next, col_blank = st.columns([2, 3])
        with col_next:
            if calc_mode == "even" or (parity_str == "PAR" and calc_mode == "original"):
                target_next = "Espectros de Magnitud y Fase"
                label_next = "Siguiente: Espectros ➔"
            else:
                target_next = "Coeficiente bn"
                label_next = "Siguiente: Coeficiente bₙ ➔"
                
            if st.button(label_next, key="btn_next_from_an"):
                goto_view(target_next)

    elif st.session_state.nav_view == "Coeficiente bn":
        st.title("3. Coeficientes bn (Componentes en Seno)")
        render_unified_header()
        
        col_lbl, col_inp = st.columns([3, 2])
        with col_inp:
            num_h_bn = st.number_input("Cantidad de armónicos N:", min_value=1, max_value=50, value=10, step=1, key="num_h_bn_input")
        
        s_step = generate_step_by_step_fourier(sym_intervals, period_T0, num_table_harmonics=int(num_h_bn), calc_mode=calc_mode, _sinusoid_info=sinusoid_info)
        
        with st.container(border=True):
            st.markdown("### Desarrollo analítico paso a paso para bn")
            st.caption(rf"Fórmula aplicada: $b_n = \frac{{2}}{{T_0}} \int_{{-T_0/2}}^{{T_0/2}} x(t) \sin(n \omega_0 t) \, dt$")
            
            for kind, content in s_step['steps_bn']:
                if kind == "md":
                    st.markdown(content)
                else:
                    st.latex(content)
                    
            st.markdown("---")
            st.markdown("#### Resultado final de bn:")
            st.latex(s_step['bn_exact_latex'])
            
            if s_step['table_rows'] and (calc_mode == "odd" or parity_str != "PAR"):
                st.markdown("##### Tabla de primeros armónicos:")
                render_clean_harmonic_table(s_step['table_rows'], columns=['n', 'ω_n', 'b_n'], key_suffix="bn_table", theme=theme)
                
        col_next, col_blank = st.columns([2, 3])
        with col_next:
            if st.button("Siguiente: Espectros de Magnitud y Fase ➔", key="btn_next_from_bn"):
                goto_view("Espectros de Magnitud y Fase")

    elif st.session_state.nav_view == "Espectros de Magnitud y Fase":
        st.title("Espectros discretos de magnitud y fase")
        render_unified_header()
        
        col_lbl, col_inp = st.columns([3, 2])
        with col_lbl:
            st.markdown("### Tabla de coeficientes complejos y espectro")
        with col_inp:
            num_h_spec = st.number_input("Cantidad de armónicos N:", min_value=1, max_value=50, value=10, step=1, key="num_h_spec_trig_input")
        
        s_step_spec = generate_step_by_step_fourier(sym_intervals, period_T0, num_table_harmonics=int(num_h_spec), calc_mode=calc_mode, _sinusoid_info=sinusoid_info)
        conv = convert_fourier_forms(s_step_spec['a0_val'], s_step_spec['an_list_num'], s_step_spec['bn_list_num'], period_T0)
        
        with st.container(border=True):
            st.markdown("### Desarrollo teórico de la Serie Exponencial Compleja y espectros")
            st.latex(r"c_0 = a_0, \quad c_n = \frac{a_n - j b_n}{2} = |c_n| e^{j \phi_n}")
            st.latex(r"|c_n| = \frac{\sqrt{a_n^2 + b_n^2}}{2}, \quad \phi_n = -\text{atan2}(b_n, a_n)")
            
        with st.container(border=True):
            render_clean_harmonic_table(conv['df_comparison'], key_suffix="spectrums_table", theme=theme)
            
        with st.container(border=True):
            st.markdown("### Gráficas discretas de magnitud y fase")
            fig_spec = plot_magnitude_phase_spectrums(s_step_spec['an_list_num'][:int(num_h_spec)], s_step_spec['bn_list_num'][:int(num_h_spec)], s_step_spec['a0_val'], period_T0, theme=theme)
            st.plotly_chart(fig_spec, width="stretch")
            
        col_next, col_blank = st.columns([2, 3])
        with col_next:
            if st.button("Siguiente: Gráficas de la Señal ➔", key="btn_next_from_spectrums"):
                goto_view("Gráficas")

    elif st.session_state.nav_view == "Gráficas":
        st.title("Gráficas y reconstrucción armónica")
        render_unified_header()
        
        col_lbl, col_inp = st.columns([3, 2])
        with col_inp:
            n_harm_g = st.number_input("Cantidad de armónicos N (1 a 50):", min_value=1, max_value=50, value=10, step=1, key="nharm_input_main_trig")
            
        s_step_graf = generate_step_by_step_fourier(sym_intervals, period_T0, num_table_harmonics=int(n_harm_g), calc_mode=calc_mode, _sinusoid_info=sinusoid_info)
        
        with st.container(border=True):
            st.markdown("### Expresión completa de la Serie de Fourier")
            st.latex(s_step_graf['series_final_latex'])
            
        t_plot = np.linspace(-1.5 * period_T0, 1.5 * period_T0, 1000)
        piecewise_expr = build_piecewise_sympy(sym_intervals, period=period_T0)
        y_plot = evaluate_periodic_signal(piecewise_expr, t_plot, t_start=-period_T0/2.0, period=period_T0)
        
        # 1. Top plot: Señal Original x(t) en Varios Períodos (Clean single curve)
        with st.container(border=True):
            st.markdown("#### (a) Señal Original x(t) en varios períodos")
            t_slider = st.slider("Punto de prueba animado t [s]:", float(t_plot[0]), float(t_plot[-1]), 0.0, step=0.05, key="t_slider_plot_main")
            fig_sig = plot_signal_multi_period(sym_intervals, period_T0, num_periods=3, animated_t=t_slider, theme=theme)
            st.plotly_chart(fig_sig, width="stretch")
            
        # 2. Bottom plot: SINGLE Reconstruction Plot with Plotly JS animation
        with st.container(border=True):
            st.markdown("#### (b) Reconstrucción animada por armónicos (N = 1 a 30)")
            fig_anim = plot_reconstruction_animated(t_plot, y_plot, s_step_graf['a0_val'], s_step_graf['an_list_num'], s_step_graf['bn_list_num'], period_T0, max_N=int(n_harm_g), theme=theme)
            st.plotly_chart(fig_anim, width="stretch")

# -------------------------------------------------------------
# SECCIÓN: EXPONENCIAL
# -------------------------------------------------------------
elif st.session_state.section == "Exponencial":
    
    if st.session_state.nav_view == "Datos de la señal":
        render_input_signal_view_shared()
        
    elif st.session_state.nav_view == "Descomposición en Componentes":
        render_components_decomposition_view_shared()
        
    elif st.session_state.nav_view == "Coeficiente c0":
        st.title("1. Coeficiente c0 (Término Promedio / DC)")
        render_unified_header()
        
        s_step_exp = generate_step_by_step_exponential(sym_intervals, period_T0, num_table_harmonics=5, calc_mode=calc_mode, _sinusoid_info=sinusoid_info)
        
        with st.container(border=True):
            st.markdown("### Desarrollo analítico paso a paso para c0")
            st.caption(rf"Fórmula aplicada: $c_0 = \frac{{1}}{{T_0}} \int_{{-T_0/2}}^{{T_0/2}} x(t) \, dt$")
            
            for kind, content in s_step_exp['steps_c0']:
                if kind == "md":
                    st.markdown(content)
                else:
                    st.latex(content)
                    
            st.markdown("---")
            st.markdown("#### Resultado final de c0:")
            st.latex(s_step_exp['c0_exact_latex'])
            st.success(f"{s_step_exp['verification_msg']}")
            
        col_next, col_blank = st.columns([2, 3])
        with col_next:
            if st.button("Siguiente: Coeficientes cₙ ➔", key="btn_next_from_c0_exp"):
                goto_view("Coeficientes cn")

    elif st.session_state.nav_view == "Coeficientes cn":
        st.title("2. Coeficientes complejos cn")
        render_unified_header()
        
        col_lbl, col_inp = st.columns([3, 2])
        with col_inp:
            num_h_cn = st.number_input("Cantidad de armónicos N (n = -N ... N):", min_value=1, max_value=50, value=10, step=1, key="num_h_cn_input")
        
        s_step_exp = generate_step_by_step_exponential(sym_intervals, period_T0, num_table_harmonics=int(num_h_cn), calc_mode=calc_mode, _sinusoid_info=sinusoid_info)
        
        with st.container(border=True):
            st.markdown("### Desarrollo analítico paso a paso para cn")
            st.caption(rf"Fórmula aplicada: $c_n = \frac{{1}}{{T_0}} \int_{{-T_0/2}}^{{T_0/2}} x(t) e^{{-j n \omega_0 t}} \, dt$")
            
            for kind, content in s_step_exp['steps_cn']:
                if kind == "md":
                    st.markdown(content)
                else:
                    st.latex(content)
                    
            st.markdown("---")
            st.markdown("#### Resultado final de cn:")
            st.latex(s_step_exp['cn_exact_latex'])
            
            if s_step_exp['table_rows']:
                st.markdown("##### Tabla de coeficientes exponenciales (n = -N ... N):")
                render_clean_harmonic_table(s_step_exp['table_rows'], key_suffix="cn_table", theme=theme)
                
        col_next, col_blank = st.columns([2, 3])
        with col_next:
            if st.button("Siguiente: Espectros ➔", key="btn_next_from_cn_exp"):
                goto_view("Espectros de Magnitud y Fase")

    elif st.session_state.nav_view == "Espectros de Magnitud y Fase":
        st.title("3. Espectros discretos de magnitud y fase")
        render_unified_header()
        
        col_lbl, col_inp = st.columns([3, 2])
        with col_lbl:
            st.markdown("### Tabla de coeficientes exponenciales y espectro")
        with col_inp:
            num_h_exp_spec = st.number_input("Cantidad de armónicos N (n = -N ... N):", min_value=1, max_value=50, value=10, step=1, key="num_h_spec_exp_input")
        
        s_step_exp_spec = generate_step_by_step_exponential(sym_intervals, period_T0, num_table_harmonics=int(num_h_exp_spec), calc_mode=calc_mode, _sinusoid_info=sinusoid_info)
        
        with st.container(border=True):
            st.markdown("### Desarrollo teórico del espectro complejo")
            st.latex(r"c_n = |c_n| e^{j \phi_n} = \text{Re}(c_n) + j \text{Im}(c_n)")
            st.latex(r"|c_n| = \sqrt{\text{Re}(c_n)^2 + \text{Im}(c_n)^2}, \quad \phi_n = \text{atan2}(\text{Im}(c_n), \text{Re}(c_n))")
            
        with st.container(border=True):
            render_clean_harmonic_table(s_step_exp_spec['table_rows'], key_suffix="exp_spectrums_table", theme=theme)
            
        with st.container(border=True):
            st.markdown("### Gráficas discretas de magnitud y fase")
            fig_spec = plot_magnitude_phase_spectrums(s_step_exp_spec['an_list_num'][:int(num_h_exp_spec)], s_step_exp_spec['bn_list_num'][:int(num_h_exp_spec)], s_step_exp_spec['c0_val'], period_T0, theme=theme)
            st.plotly_chart(fig_spec, width="stretch")
            
        col_next, col_blank = st.columns([2, 3])
        with col_next:
            if st.button("Siguiente: Gráficas de la Señal ➔", key="btn_next_from_exp_spectrums"):
                goto_view("Gráficas")

    elif st.session_state.nav_view == "Gráficas":
        st.title("Gráficas y reconstrucción armónica")
        render_unified_header()
        
        col_lbl, col_inp = st.columns([3, 2])
        with col_inp:
            n_harm_exp_g = st.number_input("Cantidad de armónicos N (1 a 50):", min_value=1, max_value=50, value=10, step=1, key="nharm_input_main_exp")
            
        s_step_exp_g = generate_step_by_step_exponential(sym_intervals, period_T0, num_table_harmonics=int(n_harm_exp_g), calc_mode=calc_mode, _sinusoid_info=sinusoid_info)
        
        with st.container(border=True):
            st.markdown("### Expresión completa de la Serie Exponencial de Fourier")
            st.latex(s_step_exp_g['series_exp_latex'])
            
        t_plot = np.linspace(-1.5 * period_T0, 1.5 * period_T0, 1000)
        piecewise_expr = build_piecewise_sympy(sym_intervals, period=period_T0)
        y_plot = evaluate_periodic_signal(piecewise_expr, t_plot, t_start=-period_T0/2.0, period=period_T0)
        
        # 1. Top plot: Señal Original x(t) en Varios Períodos (Clean single curve)
        with st.container(border=True):
            st.markdown("#### (a) Señal Original x(t) en varios períodos")
            t_slider = st.slider("Punto de prueba animado t [s]:", float(t_plot[0]), float(t_plot[-1]), 0.0, step=0.05, key="t_slider_plot_main_exp")
            fig_sig = plot_signal_multi_period(sym_intervals, period_T0, num_periods=3, animated_t=t_slider, theme=theme)
            st.plotly_chart(fig_sig, width="stretch")
            
        # 2. Bottom plot: SINGLE Reconstruction Plot with Plotly JS animation
        with st.container(border=True):
            st.markdown("#### (b) Reconstrucción animada por armónicos (N = 1 a 30)")
            fig_anim = plot_reconstruction_animated(t_plot, y_plot, s_step_exp_g['c0_val'], s_step_exp_g['an_list_num'], s_step_exp_g['bn_list_num'], period_T0, max_N=int(n_harm_exp_g), theme=theme)
            st.plotly_chart(fig_anim, width="stretch")

# -------------------------------------------------------------
# SECCIÓN: TRANSFORMADA DE FOURIER
# -------------------------------------------------------------
elif st.session_state.section == "Transformada de Fourier":
    st.title("Transformada de Fourier Continuos X(ω)")
    render_fourier_transform_tab(sym_intervals)

st.markdown("---")
st.caption("Calculadora de Señales de Fourier • Desarrollado con Streamlit, SymPy & Plotly")
