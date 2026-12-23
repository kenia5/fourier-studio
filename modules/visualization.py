import plotly.graph_objects as go
import numpy as np
import sympy as sp
from modules.classification import build_piecewise_sympy, evaluate_periodic_signal

def plot_signal_multi_period(intervals: list, period: float, num_periods: int = 3, animated_t: float = None):
    piecewise_expr = build_piecewise_sympy(intervals, period=period)
    half_p = (num_periods / 2.0) * period
    t_vals = np.linspace(-half_p, half_p, 1200)
    y_vals = evaluate_periodic_signal(piecewise_expr, t_vals, t_start=-period/2.0, period=period)
    
    fig = go.Figure()
    
    # Fundamental period shaded
    fig.add_vrect(
        x0=-period/2.0, x1=period/2.0,
        fillcolor="rgba(37, 99, 235, 0.12)", opacity=0.8,
        layer="below", line_width=1.5, line_dash="dash", line_color="#2563eb",
        annotation_text=f"Período T₀ = {period:.2f}s", annotation_position="top left",
        annotation_font=dict(color="#0f172a", size=12)
    )
    
    # Boundary vertical dashed lines per piece
    for item in intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        fig.add_vline(x=t1, line_width=1, line_dash="dot", line_color="#64748b")
        fig.add_vline(x=t2, line_width=1, line_dash="dot", line_color="#64748b")
        
    # Main signal trace
    fig.add_trace(go.Scatter(
        x=t_vals, y=y_vals, mode='lines', name='x(t)',
        line=dict(color='#2563eb', width=3)
    ))
    
    # Animated test point
    if animated_t is not None:
        y_anim = evaluate_periodic_signal(piecewise_expr, np.array([animated_t]), t_start=-period/2.0, period=period)[0]
        fig.add_trace(go.Scatter(
            x=[animated_t], y=[y_anim],
            mode='markers+text', name='Punto animado',
            text=[f"t={animated_t:.2f}s<br>x(t)={y_anim:.2f}"],
            textposition="top center",
            marker=dict(size=12, color='#ef4444', symbol='circle')
        ))
        
    fig.update_layout(
        title=f"Señal Periódica x(t) en {num_periods} Períodos",
        xaxis_title="Tiempo t [s]",
        yaxis_title="Amplitud x(t)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0f172a"),
        margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8"),
        yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8")
    )
    return fig

def plot_reconstruction_and_gibbs(t_vals: np.ndarray, y_orig: np.ndarray, y_rec: np.ndarray, num_harmonics: int):
    fig = go.Figure()
    
    # Original signal
    fig.add_trace(go.Scatter(
        x=t_vals, y=y_orig, mode='lines', name='x(t) Original',
        line=dict(color='#0284c7', width=2.5)
    ))
    
    # Reconstructed signal
    fig.add_trace(go.Scatter(
        x=t_vals, y=y_rec, mode='lines', name=f'x_{{{num_harmonics}}}(t) Reconstruida',
        line=dict(color='#dc2626', width=2)
    ))
    
    # Calculate ECM (Mean Squared Error)
    ecm = np.mean((y_orig - y_rec) ** 2)
    
    # Gibbs phenomenon detection (peak overshoot near jump discontinuities)
    diff = np.abs(y_rec - y_orig)
    max_err_idx = np.argmax(diff)
    max_err_t = t_vals[max_err_idx]
    max_err_val = y_rec[max_err_idx]
    
    # If there is a jump discontinuity, highlight Gibbs overshoot
    if np.max(diff) > 0.15:
        fig.add_trace(go.Scatter(
            x=[max_err_t], y=[max_err_val],
            mode='markers+text', name='Fenómeno de Gibbs (Sobrepico ~8.95%)',
            text=[f"Gibbs (~8.95%)<br>t={max_err_t:.2f}s"],
            textposition="top center",
            marker=dict(size=11, color='#eab308', symbol='star')
        ))
        
    fig.update_layout(
        title=f"Reconstrucción x_N(t) con N = {num_harmonics} Armónicos | ECM = {ecm:.5f}",
        xaxis_title="Tiempo t [s]",
        yaxis_title="Amplitud",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0f172a"),
        margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8"),
        yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8")
    )
    return fig
