import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

def plot_periodicity_check(t_vals: np.ndarray, y_orig: np.ndarray, y_shifted: np.ndarray, tau: float, period: float):
    fig = go.Figure()
    fig.add_vrect(
        x0=-period/2.0, x1=period/2.0,
        fillcolor="rgba(0, 100, 250, 0.12)", opacity=0.5,
        layer="below", line_width=1, line_dash="dash", line_color="blue",
        annotation_text="Período T₀", annotation_position="top left"
    )
    fig.add_trace(go.Scatter(x=t_vals, y=y_orig, mode='lines', name='x(t) Original', line=dict(color='#1f77b4', width=2.5)))
    fig.add_trace(go.Scatter(x=t_vals, y=y_shifted, mode='lines', name=f'x(t + {tau:.2f}) Desplazada', line=dict(color='#ff7f0e', width=2, dash='dot')))
    fig.update_layout(
        title=f"Verificación de Periodicidad x(t + τ) = x(t) [τ = {tau:.2f} s, T₀ = {period:.2f} s]",
        xaxis_title="Tiempo t [s]", yaxis_title="Amplitud x(t)", template="plotly_white", margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_method1_direct(t_vals: np.ndarray, y_orig: np.ndarray, y_ref: np.ndarray, t0_test: float, parity: str, flip_animated: bool = False):
    fig = go.Figure()
    fig.add_vline(x=0, line_width=2, line_color="black")
    fig.add_trace(go.Scatter(x=t_vals, y=y_orig, mode='lines', name='x(t) Original', line=dict(color='#1f77b4', width=3)))
    
    ref_x = -t_vals if flip_animated else t_vals
    fig.add_trace(go.Scatter(x=ref_x, y=y_ref, mode='lines', name='x(-t) Reflejada en t=0', line=dict(color='#d62728', width=2.5, dash='dash')))
    
    if parity == 'IMPAR':
        fig.add_trace(go.Scatter(x=t_vals, y=-y_orig, mode='lines', name='-x(t) Invertida en Amplitud', line=dict(color='#2ca02c', width=2, dash='dot')))
        
    idx_pos = np.argmin(np.abs(t_vals - t0_test))
    idx_neg = np.argmin(np.abs(t_vals - (-t0_test)))
    val_pos = y_orig[idx_pos]
    val_neg_ref = y_ref[idx_neg]
    
    fig.add_trace(go.Scatter(
        x=[t0_test, -t0_test], y=[val_pos, val_neg_ref],
        mode='markers+text', name=f'Puntos de prueba (±t₀ = ±{t0_test:.2f})',
        text=[f"x({t0_test:.2f}) = {val_pos:.2f}", f"x({-t0_test:.2f}) = {val_neg_ref:.2f}"],
        textposition="top center", marker=dict(size=10, color='purple', symbol='diamond')
    ))
    
    fig.update_layout(
        title=f"Método 1 (Directo): Reflejo Simétrico respecto al Eje t=0 [{parity}]",
        xaxis_title="Tiempo t [s]", yaxis_title="Amplitud", template="plotly_white", margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig, val_pos, val_neg_ref

def plot_method2_components(t_vals: np.ndarray, y_orig: np.ndarray, y_p: np.ndarray, y_i: np.ndarray, lambda_blend: float):
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=(
            "Componente Par xₚ(t) = [x(t) + x(-t)] / 2",
            "Componente Impar xᵢ(t) = [x(t) - x(-t)] / 2",
            f"Reconstrucción xₚ(t) + λ · xᵢ(t)  [λ = {lambda_blend:.2f}]"
        )
    )
    fig.add_trace(go.Scatter(x=t_vals, y=y_p, mode='lines', name='xₚ(t) Componente Par', line=dict(color='#2ca02c', width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_vals, y=y_i, mode='lines', name='xᵢ(t) Componente Impar', line=dict(color='#ff7f0e', width=2.5)), row=2, col=1)
    
    y_blend = y_p + lambda_blend * y_i
    fig.add_trace(go.Scatter(x=t_vals, y=y_orig, mode='lines', name='x(t) Original', line=dict(color='#1f77b4', width=2, dash='dot')), row=3, col=1)
    fig.add_trace(go.Scatter(x=t_vals, y=y_blend, mode='lines', name=f'Mezcla λ={lambda_blend:.2f}', line=dict(color='#9467bd', width=2.5)), row=3, col=1)
    
    for r in range(1, 4):
        fig.add_vline(x=0, line_width=1, line_color="gray", line_dash="dash", row=r, col=1)
        
    fig.update_layout(height=650, title="Método 2 (Componentes): Descomposición en Componente Par e Impar", template="plotly_white", margin=dict(l=40, r=40, t=60, b=40))
    return fig

def plot_fourier_reconstruction(t_vals: np.ndarray, y_orig: np.ndarray, y_rec: np.ndarray, num_harmonics: int):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_vals, y=y_orig, mode='lines', name='x(t) Original', line=dict(color='#1f77b4', width=2.5)))
    fig.add_trace(go.Scatter(x=t_vals, y=y_rec, mode='lines', name=f'S_{num_harmonics}(t) ({num_harmonics} armónicos)', line=dict(color='#d62728', width=2)))
    fig.update_layout(title=f"Reconstrucción por Serie de Fourier con N = {num_harmonics} Armónicos", xaxis_title="Tiempo t [s]", yaxis_title="Amplitud", template="plotly_white", margin=dict(l=40, r=40, t=50, b=40))
    return fig

def plot_line_spectrum(an_vals: list, bn_vals: list, cn_dict: dict, period: float):
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.15, subplot_titles=("Espectro Trigonométrico de Líneas (aₙ y bₙ)", "Espectro Exponencial Complejo (|cₙ| y Fase ∠cₙ)"))
    n_pos = np.arange(1, len(an_vals) + 1)
    fig.add_trace(go.Bar(x=n_pos - 0.15, y=an_vals, name='aₙ (Cosenos)', width=0.3, marker_color='#1f77b4'), row=1, col=1)
    fig.add_trace(go.Bar(x=n_pos + 0.15, y=bn_vals, name='bₙ (Senos)', width=0.3, marker_color='#ff7f0e'), row=1, col=1)
    
    n_exp = sorted(cn_dict.keys())
    mags = [abs(cn_dict[k]) for k in n_exp]
    fig.add_trace(go.Bar(x=n_exp, y=mags, name='|cₙ| Magnitud', width=0.4, marker_color='#2ca02c'), row=2, col=1)
    
    fig.update_layout(height=550, title="Espectro de Frecuencias Discreto", template="plotly_white", barmode='group', margin=dict(l=40, r=40, t=60, b=40))
    return fig
