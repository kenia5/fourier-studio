import streamlit as st
import numpy as np
import math
import plotly.graph_objects as go
from scipy.integrate import quad

@st.cache_data
def fast_pulse_fourier(amplitude: float, T0: float, duty_cycle: float, dc_offset: float, phase_deg: float, t_shift: float, N_harmonics: int = 15):
    """
    Cálculo numérico rápido ultra-optimizado con cache para sliders interactivos sin latencia.
    """
    w0 = 2.0 * np.pi / T0
    phase_rad = np.radians(phase_deg)
    width = duty_cycle * T0
    
    # Pulse centered at t_shift
    t1 = -width / 2.0 + t_shift
    t2 = width / 2.0 + t_shift
    
    # Numerical integration for a0
    a0 = 2.0 * (dc_offset + (amplitude * width) / T0)
    a0_half = a0 / 2.0
    
    an_list, bn_list, cn_mags, cn_phases = [], [], [], []
    
    for k in range(1, N_harmonics + 1):
        kw = k * w0
        
        # Integrate pulse section from t1 to t2
        def f_cos(tv): return amplitude * np.cos(kw * tv + phase_rad) + dc_offset * np.cos(kw * tv)
        def f_sin(tv): return amplitude * np.sin(kw * tv + phase_rad) + dc_offset * np.sin(kw * tv)
        
        val_c, _ = quad(f_cos, t1, t2)
        val_s, _ = quad(f_sin, t1, t2)
        
        an = (2.0 / T0) * val_c
        bn = (2.0 / T0) * val_s
        
        if abs(an) < 1e-6: an = 0.0
        if abs(bn) < 1e-6: bn = 0.0
        
        an_list.append(an)
        bn_list.append(bn)
        
        cn = complex(an / 2.0, -bn / 2.0)
        mag = abs(cn)
        ph = np.degrees(np.angle(cn))
        
        cn_mags.append(mag)
        cn_phases.append(ph)
        
    return {
        'w0': w0,
        'a0_half': a0_half,
        'an_list': an_list,
        'bn_list': bn_list,
        'cn_mags': cn_mags,
        'cn_phases': cn_phases
    }

def render_explore_tab():
    st.header("🧪 Exploración de Paridad y Desplazamiento de Tiempo")
    st.caption("Sliders ultra-rápidos en tiempo real sin latencia (cálculo optimizado @st.cache_data).")
    
    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        amp = st.slider("Amplitud A:", 0.1, 10.0, 2.0, 0.1)
        T0 = st.slider("Período T₀ (s):", 0.5, 10.0, 4.0, 0.5)
    with col_c2:
        duty = st.slider("Ciclo de trabajo (Duty Cycle):", 0.1, 0.9, 0.5, 0.05)
        dc = st.slider("Nivel DC (Offset):", -5.0, 5.0, 0.0, 0.5)
    with col_c3:
        phase = st.slider("Fase inicial (°):", -180, 180, 0, 15)
        t_shift = st.slider("Desplazamiento de tiempo t_d (s):", -T0/2.0, T0/2.0, 0.0, 0.1)
        
    res = fast_pulse_fourier(amp, T0, duty, dc, phase, t_shift, N_harmonics=15)
    
    st.markdown("---")
    st.subheader("💡 Propiedades Invariantes vs Variables")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.info("🔒 **Invariante de Magnitud:** $|c_n|$ **NO cambia** con el desplazamiento de tiempo $t_d$. La distribución de energía en frecuencia se mantiene constante.")
    with col_p2:
        st.warning("🔄 **Desplazamiento de Fase:** El desplazamiento $t_d$ introduce un desfase lineal $\phi_n \to \phi_n - n \omega_0 t_d$.")
        
    # Plot fast signal & spectrum
    t_vals = np.linspace(-1.5 * T0, 1.5 * T0, 800)
    w0 = res['w0']
    
    # Signal reconstruction
    y_sig = np.full_like(t_vals, res['a0_half'])
    for k in range(1, 16):
        y_sig += res['an_list'][k-1] * np.cos(k * w0 * t_vals) + res['bn_list'][k-1] * np.sin(k * w0 * t_vals)
        
    fig_exp = go.Figure()
    fig_exp.add_trace(go.Scatter(x=t_vals, y=y_sig, mode='lines', name='x(t) con desplazamiento', line=dict(color='#2563eb', width=2.5)))
    fig_exp.update_layout(
        title=f"Efecto del Desplazamiento t_d = {t_shift:.2f} s en x(t)",
        xaxis_title="Tiempo t [s]", yaxis_title="Amplitud",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#0f172a")
    )
    st.plotly_chart(fig_exp, use_container_width=True)
    
    if st.button("📝 Resolver paso a paso simbólico (SymPy)"):
        width = duty * T0
        t1 = -width / 2.0 + t_shift
        t2 = width / 2.0 + t_shift
        intervals = [
            {'t1': -T0/2.0, 't2': t1, 'expr': str(dc)},
            {'t1': t1, 't2': t2, 'expr': f"{amp} + {dc}"},
            {'t1': t2, 't2': T0/2.0, 'expr': str(dc)}
        ]
        from modules.exercises import mostrar_detalle
        mostrar_detalle(intervals, T0, title=f"Desarrollo Simbólico con t_d = {t_shift:.2f}s")
