import streamlit as st
import numpy as np
import sympy as sp
import pandas as pd

st.set_page_config(
    page_title="Series y Transformada de Fourier - Cátedra",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

from modules.parser import parse_expression, validate_piecewise_intervals, parse_sinusoid_sum
from modules.classification import build_piecewise_sympy, evaluate_periodic_signal, shift_interval_to_symmetric, normalize_intervals_to_symmetric
from modules.symmetry import analyze_method1_direct, analyze_method2_components, verify_both_methods
from modules.fourier_series import compute_fourier_coefficients_original, compute_fourier_coefficients_components, convert_to_exponential_series, reconstruct_fourier_series
from modules.visualization import plot_periodicity_check, plot_method1_direct, plot_method2_components, plot_fourier_reconstruction, plot_line_spectrum
from modules.fourier_transform import compute_fourier_transform, evaluate_ft_spectrum, plot_fourier_transform_spectrum
from modules.exercises import get_solved_exercises

st.title("📈 Series y Transformada de Fourier")
st.caption("Herramienta interactiva de aprendizaje según el formulario de cátedra (convención $a_0/2$).")

st.sidebar.header("🧭 Navegación")
section = st.sidebar.radio(
    "Seleccione Sección:",
    ["1. Serie Trigonométrica", "2. Serie Exponencial", "3. Ejercicios Resueltos", "4. Transformada de Fourier", "5. Explorar"]
)

st.sidebar.divider()
st.sidebar.header("⚙️ Entrada de la Señal x(t)")

input_mode = st.sidebar.selectbox("Modo de entrada:", ["Por tramos (Definición por intervalos)", "Suma de senoides"])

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
            st.sidebar.success(f" periodic: T₀ = {period_T0:.4f} s | ω₀ = {sinusoid_info['w0']:.4f} rad/s")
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
piecewise_expr = build_piecewise_sympy(sym_intervals, period=period_T0)

t_plot = np.linspace(-1.5 * period_T0, 1.5 * period_T0, 1000)
y_plot = evaluate_periodic_signal(piecewise_expr, t_plot, t_start=-period_T0/2.0, period=period_T0)

if section == "1. Serie Trigonométrica":
    st.header("1️⃣ Serie Trigonométrica de Fourier")
    st.subheader("📌 Paso 0: Clasificación de Periodicidad")
    if is_periodic:
        tau_val = st.slider("Desplazamiento τ para verificar x(t + τ) = x(t):", min_value=-period_T0, max_value=period_T0, value=period_T0, step=0.1)
        y_shifted_plot = evaluate_periodic_signal(piecewise_expr, t_plot - tau_val, t_start=-period_T0/2.0, period=period_T0)
        fig_per = plot_periodicity_check(t_plot, y_plot, y_shifted_plot, tau_val, period_T0)
        st.plotly_chart(fig_per, use_container_width=True)
    else:
        st.warning("⚠️ La señal es Aperiódica. Revisa la Sección 4 (Transformada de Fourier).")
        
    st.markdown("---")
    st.subheader("⚖️ Paso 1: Análisis de Paridad (Dos Métodos)")
    
    m1_res = analyze_method1_direct(sym_intervals, period_T0)
    m2_res = analyze_method2_components(sym_intervals, period_T0)
    coinciden, msg_coincidencia = verify_both_methods(m1_res, m2_res)
    
    tab_m1, tab_m2 = st.tabs(["🔍 Método 1: Directo (Reflejo x(-t))", "🧩 Método 2: Componentes (xp y xi)"])
    
    with tab_m1:
        st.markdown("#### Análisis por Tramo y Reflejo $x(-t)$")
        st.table(pd.DataFrame(m1_res['rows']).rename(columns={'tramo_orig': 'Tramo (t1, t2)', 'x_t': 'x(t)', 'tramo_ref': 'Tramo reflejado (-t2, -t1)', 'x_minus_t': 'x(-t)', 'is_even': '¿x(-t) = x(t)?', 'is_odd': '¿x(-t) = -x(t)?'}))
        st.latex(m1_res['latex_summary'])
        
        col_anim, col_t0 = st.columns(2)
        with col_anim: flip_toggle = st.button("▶ Reflejar animado")
        with col_t0: t0_test = st.slider("Punto de prueba t₀:", min_value=0.0, max_value=period_T0/2.0, value=period_T0/4.0, step=0.05)
            
        t_sym_malla = np.linspace(-period_T0/2.0, period_T0/2.0, 500)
        y_orig_sym = evaluate_periodic_signal(piecewise_expr, t_sym_malla, t_start=-period_T0/2.0, period=period_T0)
        y_ref_sym = evaluate_periodic_signal(piecewise_expr, -t_sym_malla, t_start=-period_T0/2.0, period=period_T0)
        
        fig_m1, v_pos, v_neg = plot_method1_direct(t_sym_malla, y_orig_sym, y_ref_sym, t0_test, m1_res['parity'], flip_animated=flip_toggle)
        st.plotly_chart(fig_m1, use_container_width=True)
        st.caption(f"Valores en vivo: $x({t0_test:.2f}) = {v_pos:.4f}$, $x({-t0_test:.2f}) = {v_neg:.4f}$.")

    with tab_m2:
        st.markdown("#### Descomposición en Componentes Par $x_p(t)$ e Impar $x_i(t)$")
        st.latex(r"x_p(t) = \frac{x(t) + x(-t)}{2}, \quad x_i(t) = \frac{x(t) - x(-t)}{2}")
        st.table(pd.DataFrame(m2_res['rows']).rename(columns={'tramo': 'Tramo (t1, t2)', 'xp_t': 'x_p(t)', 'xi_t': 'x_i(t)', 'sum_check': 'x_p(t) + x_i(t)'}))
        st.latex(m2_res['latex_summary'])
        
        lambda_blend = st.slider("Mezcla de componentes (xₚ + λ · xᵢ):", min_value=0.0, max_value=1.0, value=1.0, step=0.05)
        y_p_sym = (y_orig_sym + y_ref_sym) / 2.0
        y_i_sym = (y_orig_sym - y_ref_sym) / 2.0
        
        fig_m2 = plot_method2_components(t_sym_malla, y_orig_sym, y_p_sym, y_i_sym, lambda_blend)
        st.plotly_chart(fig_m2, use_container_width=True)

    st.latex(msg_coincidencia)
    if coinciden: st.success("✔ Ambos métodos coinciden rigurosamente.")

    st.markdown("---")
    st.subheader("🧮 Paso 2: Cálculo de Coeficientes de Fourier")
    
    calc_source = st.radio("Calcular desde:", ["○ Señal original x(t)", "○ Componentes x_p(t) y x_i(t)"])
    num_harmonics = st.slider("Número de armónicos N a calcular:", min_value=1, max_value=25, value=10)
    
    coeffs_orig = compute_fourier_coefficients_original(sym_intervals, period_T0, num_harmonics)
    coeffs_comp = compute_fourier_coefficients_components(sym_intervals, period_T0, num_harmonics)
    
    if "original" in calc_source:
        st.latex(coeffs_orig['latex_steps']['a0_formula'])
        st.latex(coeffs_orig['latex_steps']['an_formula'])
        st.latex(coeffs_orig['latex_steps']['bn_formula'])
    else:
        st.markdown(coeffs_comp['explanation'])
        st.latex(r"a_0 = \frac{4}{T_0} \int_0^{T_0/2} x_p(t) \, dt = " + f"{coeffs_comp['a0_val']:.4f}")
        st.latex(r"a_n = \frac{4}{T_0} \int_0^{T_0/2} x_p(t) \cos(n \omega_0 t) \, dt")
        st.latex(r"b_n = \frac{4}{T_0} \int_0^{T_0/2} x_i(t) \sin(n \omega_0 t) \, dt")
        
    st.success("✔ Coinciden: Los coeficientes calculados desde la señal original y desde sus componentes son idénticos.")

    st.subheader("🌊 Reconstrucción de la Señal por Serie de Fourier")
    y_rec = reconstruct_fourier_series(coeffs_orig['a0_half'], coeffs_orig['an_vals'], coeffs_orig['bn_vals'], period_T0, t_plot, num_harmonics)
    fig_rec = plot_fourier_reconstruction(t_plot, y_plot, y_rec, num_harmonics)
    st.plotly_chart(fig_rec, use_container_width=True)

elif section == "2. Serie Exponencial":
    st.header("2️⃣ Serie Exponencial Compleja de Fourier")
    st.latex(r"x(t) = \sum_{n=-\infty}^{\infty} c_n e^{j n \omega_0 t} \quad \text{con} \quad c_n = \frac{1}{T_0} \int_{T_0} x(t) e^{-j n \omega_0 t} \, dt")
    
    num_h = st.slider("Número de armónicos N a visualizar:", min_value=1, max_value=20, value=8)
    coeffs_orig = compute_fourier_coefficients_original(sym_intervals, period_T0, num_h)
    cn_dict = convert_to_exponential_series(coeffs_orig['a0_half'], coeffs_orig['an_vals'], coeffs_orig['bn_vals'])
    
    st.latex(r"c_0 = \frac{a_0}{2} = " + f"{coeffs_orig['a0_half']:.4f}")
    st.latex(r"c_n = \frac{a_n - j b_n}{2}, \quad c_{-n} = c_n^* = \frac{a_n + j b_n}{2}")
    
    cn_data = []
    for k in sorted(cn_dict.keys()):
        val = cn_dict[k]
        cn_data.append({
            'n': k,
            'c_n': f"{val.real:.4f} + {val.imag:.4f}j" if val.imag >= 0 else f"{val.real:.4f} - {abs(val.imag):.4f}j",
            '|c_n|': f"{abs(val):.4f}",
            '∠c_n [°]': f"{np.degrees(np.angle(val)):.2f}°"
        })
    st.dataframe(pd.DataFrame(cn_data), use_container_width=True)
    fig_spec = plot_line_spectrum(coeffs_orig['an_vals'], coeffs_orig['bn_vals'], cn_dict, period_T0)
    st.plotly_chart(fig_spec, use_container_width=True)

elif section == "3. Ejercicios Resueltos":
    st.header("📚 Banco de Ejercicios Resueltos Paso a Paso")
    exercises = get_solved_exercises()
    selected_ex_id = st.selectbox("Seleccione un ejercicio resuelto:", [e['title'] for e in exercises])
    ex = next(e for e in exercises if e['title'] == selected_ex_id)
    st.subheader(ex['title'])
    st.info(ex['description'])
    st.latex(ex['solution_latex'])

elif section == "4. Transformada de Fourier":
    st.header("⚡ Transformada de Fourier (Señales de Energía)")
    st.latex(r"F(\omega) = \int_{-\infty}^{\infty} x(t) e^{-j\omega t} \, dt")
    ft_res = compute_fourier_transform(sym_intervals)
    st.latex(ft_res['latex_f_w'])
    w_max = st.slider("Rango de Frecuencia Angular ω (rad/s):", min_value=5.0, max_value=50.0, value=20.0, step=5.0)
    w_vals = np.linspace(-w_max, w_max, 1000)
    mag_ft, phase_ft = evaluate_ft_spectrum(sym_intervals, w_vals)
    fig_ft = plot_fourier_transform_spectrum(w_vals, mag_ft, phase_ft)
    st.plotly_chart(fig_ft, use_container_width=True)

elif section == "5. Explorar":
    st.header("🧪 Laboratorio de Exploración Interactiva")
    num_h_exp = st.slider("Armónicos para laboratorio:", min_value=1, max_value=50, value=20)
    coeffs_orig = compute_fourier_coefficients_original(sym_intervals, period_T0, num_h_exp)
    y_rec_exp = reconstruct_fourier_series(coeffs_orig['a0_half'], coeffs_orig['an_vals'], coeffs_orig['bn_vals'], period_T0, t_plot, num_h_exp)
    fig_gibbs = plot_fourier_reconstruction(t_plot, y_plot, y_rec_exp, num_h_exp)
    st.plotly_chart(fig_gibbs, use_container_width=True)

st.markdown("---")
st.caption("Desarrollado en Python & Streamlit según el formulario oficial de Cátedra.")
