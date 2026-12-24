import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import sympy as sp
from modules.classification import build_piecewise_sympy, evaluate_periodic_signal
from modules.fourier_series import reconstruct_fourier_series

COLOR_PALETTE = ['#00d4ff', '#ff007f', '#10b981', '#f59e0b', '#8b5cf6', '#06b6d4', '#d97706', '#6366f1']

def fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}"
    else:
        return f"{val:.4f}".rstrip('0').rstrip('.')

def get_theme_colors(theme: str = "dark"):
    if theme == "dark":
        return {
            'bg': '#161616',
            'text': '#f8fafc',
            'grid': '#333333',
            'zeroline': '#555555',
            'period_shade': 'rgba(239, 191, 4, 0.15)',
            'period_line': '#EFBF04',
            'orig_line': '#00d4ff',
            'ref_line': '#ff007f',
            'rec_line': '#EFBF04',
            'test_point': '#a855f7'
        }
    else:
        return {
            'bg': '#E4E4E5',
            'text': '#161616',
            'grid': '#cccccc',
            'zeroline': '#999999',
            'period_shade': 'rgba(239, 191, 4, 0.25)',
            'period_line': '#d4a000',
            'orig_line': '#0066cc',
            'ref_line': '#dc2626',
            'rec_line': '#b38600',
            'test_point': '#8b5cf6'
        }

def plot_periodicity_check_v2(intervals: list, period: float, tau: float, theme: str = "dark"):
    colors = get_theme_colors(theme)
    piecewise_expr = build_piecewise_sympy(intervals, period=period)
    fig = go.Figure()
    
    # Shade fundamental period [-T0/2, T0/2]
    fig.add_vrect(
        x0=-period/2.0, x1=period/2.0,
        fillcolor=colors['period_shade'], opacity=0.8,
        layer="below", line_width=1.5, line_dash="dash", line_color=colors['period_line'],
        annotation_text=f"Período T₀ = {fmt_num(period)}s", annotation_position="top left",
        annotation_font=dict(color=colors['text'], size=12)
    )
    
    t_full = np.linspace(-1.5 * period, 1.5 * period, 1200)
    y_orig = evaluate_periodic_signal(piecewise_expr, t_full, t_start=-period/2.0, period=period)
    
    fig.add_trace(go.Scatter(
        x=t_full, y=y_orig, mode='lines',
        name='x(t) Original',
        line=dict(color=colors['orig_line'], width=3)
    ))
    
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    for item in sorted_intervals:
        t1 = float(item['t1'])
        for k in [-1, 0, 1]:
            st1 = t1 + k * period
            if -1.5 * period <= st1 <= 1.5 * period:
                fig.add_vline(x=st1, line_width=1, line_dash="dot", line_color=colors['zeroline'])
            
    y_shifted = evaluate_periodic_signal(piecewise_expr, t_full + tau, t_start=-period/2.0, period=period)
    fig.add_trace(go.Scatter(
        x=t_full, y=y_shifted, mode='lines',
        name=f"x(t + {tau:.2f}s) Desplazada",
        line=dict(color=colors['ref_line'], width=2, dash='dot')
    ))
    
    is_match = (abs(tau) > 1e-4) and (abs(abs(tau) - period) < 1e-3 or abs(tau % period) < 1e-3)
    if is_match or abs(tau) < 1e-4:
        match_msg = f"✔ coincide con τ = {fmt_num(tau)}s (es el período T₀)"
    else:
        match_msg = f"❌ no coincide con τ = {tau:.2f}s (desfasada respecto a T₀ = {fmt_num(period)}s)"
        
    fig.update_layout(
        title=f"Comprobación de Periodicidad: {match_msg}",
        xaxis_title="Tiempo t [s]", yaxis_title="Amplitud x(t)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=colors['text']), margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline']),
        yaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline'])
    )
    return fig, match_msg

def plot_parity_direct_v2(intervals: list, period: float, test_t0: float = 0.5, theme: str = "dark"):
    colors = get_theme_colors(theme)
    piecewise_expr = build_piecewise_sympy(intervals, period=period)
    fig = go.Figure()
    
    fig.add_vline(x=0, line_width=2.5, line_color=colors['text'])
    
    t_sym = np.linspace(-period/2.0, period/2.0, 600)
    y_orig = evaluate_periodic_signal(piecewise_expr, t_sym, t_start=-period/2.0, period=period)
    y_ref = evaluate_periodic_signal(piecewise_expr, -t_sym, t_start=-period/2.0, period=period)
    
    fig.add_trace(go.Scatter(
        x=t_sym, y=y_orig, mode='lines',
        name='x(t) Original',
        line=dict(color=colors['orig_line'], width=3)
    ))
        
    fig.add_trace(go.Scatter(
        x=t_sym, y=y_ref, mode='lines',
        name='x(-t) Reflejada',
        line=dict(color=colors['ref_line'], width=2.5, dash='dash')
    ))
    
    val_pos = float(evaluate_periodic_signal(piecewise_expr, np.array([test_t0]), t_start=-period/2.0, period=period)[0])
    val_neg = float(evaluate_periodic_signal(piecewise_expr, np.array([-test_t0]), t_start=-period/2.0, period=period)[0])
    
    fig.add_trace(go.Scatter(
        x=[test_t0, -test_t0], y=[val_pos, val_neg],
        mode='markers+text', name=f'Puntos de prueba (±t₀ = ±{test_t0:.2f}s)',
        text=[f"x({test_t0:.2f})={val_pos:.2f}", f"x({-test_t0:.2f})={val_neg:.2f}"],
        textposition="top center",
        marker=dict(size=11, color=colors['test_point'], symbol='diamond')
    ))
    
    fig.update_layout(
        title=f"Método Directo: Comparación x(t) vs x(-t) [Eje t=0 resaltado]",
        xaxis_title="Tiempo t [s]", yaxis_title="Amplitud",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=colors['text']), margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline']),
        yaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline'])
    )
    return fig, val_pos, val_neg

def plot_parity_components_v2(intervals: list, period: float, theme: str = "dark"):
    colors = get_theme_colors(theme)
    piecewise_expr = build_piecewise_sympy(intervals, period=period)
    t_sym = np.linspace(-period/2.0, period/2.0, 600)
    y_orig = evaluate_periodic_signal(piecewise_expr, t_sym, t_start=-period/2.0, period=period)
    y_ref = evaluate_periodic_signal(piecewise_expr, -t_sym, t_start=-period/2.0, period=period)
    
    y_p = (y_orig + y_ref) / 2.0
    y_i = (y_orig - y_ref) / 2.0
    
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=(
            "Componente Par xₚ(t) = [x(t) + x(-t)] / 2",
            "Componente Impar xᵢ(t) = [x(t) - x(-t)] / 2",
            "Suma xₚ(t) + xᵢ(t) superpuesta a la original x(t)"
        )
    )
    
    fig.add_trace(go.Scatter(x=t_sym, y=y_p, mode='lines', name='xₚ(t) Par', line=dict(color='#10b981', width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_sym, y=y_i, mode='lines', name='xᵢ(t) Impar', line=dict(color='#f59e0b', width=2.5)), row=2, col=1)
    
    fig.add_trace(go.Scatter(x=t_sym, y=y_orig, mode='lines', name='x(t) Original', line=dict(color=colors['orig_line'], width=2, dash='dot')), row=3, col=1)
    fig.add_trace(go.Scatter(x=t_sym, y=y_p + y_i, mode='lines', name='xₚ(t) + xᵢ(t)', line=dict(color='#8b5cf6', width=2.5)), row=3, col=1)
    
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    for item in sorted_intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        for r in range(1, 4):
            fig.add_vline(x=t1, line_width=1, line_dash="dash", line_color=colors['zeroline'], row=r, col=1)
            fig.add_vline(x=t2, line_width=1, line_dash="dash", line_color=colors['zeroline'], row=r, col=1)
            
    fig.update_layout(
        height=600, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=colors['text']), margin=dict(l=40, r=40, t=60, b=40),
        xaxis3_title="Tiempo t [s]"
    )
    return fig

def plot_signal_multi_period(intervals: list, period: float, num_periods: int = 3, animated_t: float = None, theme: str = "dark"):
    colors = get_theme_colors(theme)
    piecewise_expr = build_piecewise_sympy(intervals, period=period)
    half_p = (num_periods / 2.0) * period
    t_vals = np.linspace(-half_p, half_p, 1200)
    y_vals = evaluate_periodic_signal(piecewise_expr, t_vals, t_start=-period/2.0, period=period)
    
    fig = go.Figure()
    fig.add_vrect(
        x0=-period/2.0, x1=period/2.0,
        fillcolor=colors['period_shade'], opacity=0.8,
        layer="below", line_width=1.5, line_dash="dash", line_color=colors['period_line'],
        annotation_text=f"Período T₀ = {fmt_num(period)}s", annotation_position="top left",
        annotation_font=dict(color=colors['text'], size=12)
    )
    
    fig.add_trace(go.Scatter(
        x=t_vals, y=y_vals, mode='lines',
        name='x(t)',
        line=dict(color=colors['orig_line'], width=3)
    ))
    
    for k in range(-int(num_periods/2 + 1), int(num_periods/2 + 2)):
        st_val = k * period - period/2.0
        if -half_p <= st_val <= half_p:
            fig.add_vline(x=st_val, line_width=1, line_dash="dot", line_color=colors['zeroline'])
                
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
        xaxis_title="Tiempo t [s]", yaxis_title="Amplitud x(t)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=colors['text']), margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline']),
        yaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline'])
    )
    return fig

def plot_reconstruction_and_gibbs(t_vals: np.ndarray, y_orig: np.ndarray, y_rec: np.ndarray, num_harmonics: int, theme: str = "dark"):
    colors = get_theme_colors(theme)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_vals, y=y_orig, mode='lines', name='x(t) Original', line=dict(color=colors['orig_line'], width=2.5)))
    fig.add_trace(go.Scatter(x=t_vals, y=y_rec, mode='lines', name=f'x_{{{num_harmonics}}}(t) Reconstruida', line=dict(color=colors['rec_line'], width=2)))
    
    ecm = float(np.mean((y_orig - y_rec) ** 2))
    diff = np.abs(y_rec - y_orig)
    max_err_idx = np.argmax(diff)
    max_err_t = t_vals[max_err_idx]
    max_err_val = y_rec[max_err_idx]
    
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
        xaxis_title="Tiempo t [s]", yaxis_title="Amplitud",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=colors['text']), margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline']),
        yaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline'])
    )
    return fig, ecm

def plot_reconstruction_animated(t_vals: np.ndarray, y_orig: np.ndarray, a0_val: float, an_vals: list, bn_vals: list, period: float, max_N: int = 30, theme: str = "dark"):
    colors = get_theme_colors(theme)
    w0 = 2.0 * np.pi / period
    
    trace_orig = go.Scatter(x=t_vals, y=y_orig, mode='lines', name='x(t) Original', line=dict(color=colors['orig_line'], width=2.5))
    
    y_rec_1 = reconstruct_fourier_series(a0_val, an_vals, bn_vals, period, t_vals, 1)
    trace_rec_1 = go.Scatter(x=t_vals, y=y_rec_1, mode='lines', name='x_1(t) Reconstruida', line=dict(color=colors['rec_line'], width=2))
    
    frames = []
    for k in range(1, max_N + 1):
        y_rec_k = reconstruct_fourier_series(a0_val, an_vals, bn_vals, period, t_vals, k)
        ecm_k = float(np.mean((y_orig - y_rec_k) ** 2))
        frames.append(go.Frame(
            data=[
                go.Scatter(x=t_vals, y=y_orig, mode='lines', name='x(t) Original', line=dict(color=colors['orig_line'], width=2.5)),
                go.Scatter(x=t_vals, y=y_rec_k, mode='lines', name=f'x_{{{k}}}(t) Reconstruida', line=dict(color=colors['rec_line'], width=2))
            ],
            name=str(k),
            layout=go.Layout(title=dict(text=f"Reconstrucción animada por armónicos (N = {k}) | ECM = {ecm_k:.5f}"))
        ))
        
    updatemenus = [
        dict(
            type="buttons",
            showactive=False,
            x=0.0, y=1.14,
            xanchor="left", yanchor="bottom",
            font=dict(color="#161616", size=13),
            bgcolor="#EFBF04",
            bordercolor="#EFBF04",
            buttons=[
                dict(
                    label="▶ Animar",
                    method="animate",
                    args=[None, {"frame": {"duration": 120, "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}}]
                ),
                dict(
                    label="⏸ Pausa",
                    method="animate",
                    args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate", "transition": {"duration": 0}}]
                )
            ]
        )
    ]
    
    fig = go.Figure(data=[trace_orig, trace_rec_1], frames=frames)
    fig.update_layout(
        title=dict(text=f"Reconstrucción animada por armónicos (N = 1 a {max_N})"),
        xaxis_title="Tiempo t [s]", yaxis_title="Amplitud",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=colors['text']), margin=dict(l=40, r=40, t=75, b=40),
        xaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline']),
        yaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline']),
        updatemenus=updatemenus
    )
    return fig

def plot_magnitude_phase_spectrums(an_vals: list, bn_vals: list, a0_val: float, period: float, theme: str = "dark"):
    colors = get_theme_colors(theme)
    w0 = 2.0 * np.pi / period
    
    n_harm = len(an_vals)
    n_indices = list(range(0, n_harm + 1))
    
    mags = [abs(a0_val)]
    phases = [0.0]
    
    for k in range(1, n_harm + 1):
        an = an_vals[k-1]
        bn = bn_vals[k-1]
        cn = complex(an / 2.0, -bn / 2.0)
        mag = abs(cn)
        ph_deg = np.degrees(np.angle(cn))
        mags.append(mag)
        phases.append(ph_deg)
        
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.15,
        subplot_titles=("Espectro Discreto de Magnitud |cₙ|", "Espectro Discreto de Fase ∠cₙ [°]")
    )
    
    fig.add_trace(go.Bar(
        x=n_indices, y=mags, name='|cₙ| Magnitud',
        marker_color=colors['orig_line'], width=0.35
    ), row=1, col=1)
    
    fig.add_trace(go.Bar(
        x=n_indices, y=phases, name='∠cₙ Fase [°]',
        marker_color=colors['ref_line'], width=0.35
    ), row=2, col=1)
    
    fig.update_layout(
        height=520, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=colors['text']), margin=dict(l=40, r=40, t=60, b=40),
        xaxis2_title="Armónico n",
        xaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline']),
        yaxis=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline']),
        xaxis2=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline']),
        yaxis2=dict(gridcolor=colors['grid'], zerolinecolor=colors['zeroline'])
    )
    return fig
