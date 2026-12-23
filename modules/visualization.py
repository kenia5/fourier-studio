import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import sympy as sp
from modules.classification import build_piecewise_sympy, evaluate_periodic_signal

COLOR_PALETTE = ['#2563eb', '#10b981', '#f59e0b', '#8b5cf6', '#ec4899', '#06b6d4', '#d97706', '#6366f1']

def fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}"
    else:
        return f"{val:.4f}".rstrip('0').rstrip('.')

def plot_periodicity_check_v2(intervals: list, period: float, tau: float):
    """
    D1: Periodicidad x(t) en 3 periodos con T0 sombreado, x(t+tau) punteada y slider tau.
    Colores distintos por tramo con su expresión en la leyenda.
    """
    piecewise_expr = build_piecewise_sympy(intervals, period=period)
    fig = go.Figure()
    
    # Shade fundamental period [-T0/2, T0/2]
    fig.add_vrect(
        x0=-period/2.0, x1=period/2.0,
        fillcolor="rgba(37, 99, 235, 0.12)", opacity=0.8,
        layer="below", line_width=1.5, line_dash="dash", line_color="#2563eb",
        annotation_text=f"Período T₀ = {fmt_num(period)}s", annotation_position="top left",
        annotation_font=dict(color="#0f172a", size=12)
    )
    
    # Plot x(t) in 3 periods with colors per tramo
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    for i, item in enumerate(sorted_intervals):
        t1, t2 = float(item['t1']), float(item['t2'])
        expr_str = item.get('expr', '')
        color = COLOR_PALETTE[i % len(COLOR_PALETTE)]
        
        # Plot across k in [-1, 0, 1]
        for k in [-1, 0, 1]:
            st1 = t1 + k * period
            st2 = t2 + k * period
            t_slice = np.linspace(st1, st2, 200)
            y_slice = evaluate_periodic_signal(piecewise_expr, t_slice, t_start=-period/2.0, period=period)
            
            show_leg = (k == 0)
            fig.add_trace(go.Scatter(
                x=t_slice, y=y_slice, mode='lines',
                name=f"Tramo {i+1}: {expr_str} ({fmt_num(t1)} ≤ t < {fmt_num(t2)})",
                line=dict(color=color, width=3),
                showlegend=show_leg
            ))
            
            fig.add_vline(x=st1, line_width=1, line_dash="dot", line_color="#94a3b8")
            fig.add_vline(x=st2, line_width=1, line_dash="dot", line_color="#94a3b8")
            
    # Overlay x(t + tau) as dashed red line
    t_full = np.linspace(-1.5 * period, 1.5 * period, 1000)
    y_shifted = evaluate_periodic_signal(piecewise_expr, t_full + tau, t_start=-period/2.0, period=period)
    fig.add_trace(go.Scatter(
        x=t_full, y=y_shifted, mode='lines',
        name=f"x(t + {tau:.2f}s) Desplazada",
        line=dict(color='#dc2626', width=2, dash='dot')
    ))
    
    # Check match
    is_match = (abs(tau) > 1e-4) and (abs(abs(tau) - period) < 1e-3 or abs(tau % period) < 1e-3)
    if is_match or abs(tau) < 1e-4:
        match_msg = f"✔ coincide con τ = {fmt_num(tau)}s (es el período T₀)"
    else:
        match_msg = f"❌ no coincide con τ = {tau:.2f}s (desfasada respecto a T₀ = {fmt_num(period)}s)"
        
    fig.update_layout(
        title=f"Comprobación de Periodicidad: {match_msg}",
        xaxis_title="Tiempo t [s]", yaxis_title="Amplitud x(t)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0f172a"), margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8"),
        yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8")
    )
    return fig, match_msg

def plot_parity_direct_v2(intervals: list, period: float, test_t0: float = 0.5):
    """
    D2: Paridad método directo: x(t) y x(-t) superpuestas (reflejada punteada),
    eje t=0 resaltado y punto de prueba +-t0 con sus valores.
    """
    piecewise_expr = build_piecewise_sympy(intervals, period=period)
    fig = go.Figure()
    
    # Highlight axis t = 0
    fig.add_vline(x=0, line_width=2.5, line_color="#0f172a")
    
    t_sym = np.linspace(-period/2.0, period/2.0, 600)
    y_orig = evaluate_periodic_signal(piecewise_expr, t_sym, t_start=-period/2.0, period=period)
    y_ref = evaluate_periodic_signal(piecewise_expr, -t_sym, t_start=-period/2.0, period=period)
    
    # Plot x(t) with colors per tramo
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    for i, item in enumerate(sorted_intervals):
        t1, t2 = float(item['t1']), float(item['t2'])
        color = COLOR_PALETTE[i % len(COLOR_PALETTE)]
        t_slice = np.linspace(t1, t2, 200)
        y_slice = evaluate_periodic_signal(piecewise_expr, t_slice, t_start=-period/2.0, period=period)
        fig.add_trace(go.Scatter(
            x=t_slice, y=y_slice, mode='lines',
            name=f"x(t) Tramo {i+1}: {item['expr']}",
            line=dict(color=color, width=3)
        ))
        
    # Plot x(-t) reflected as dashed
    fig.add_trace(go.Scatter(
        x=t_sym, y=y_ref, mode='lines',
        name='x(-t) Reflejada',
        line=dict(color='#dc2626', width=2.5, dash='dash')
    ))
    
    # Test points at +-t0
    val_pos = float(evaluate_periodic_signal(piecewise_expr, np.array([test_t0]), t_start=-period/2.0, period=period)[0])
    val_neg = float(evaluate_periodic_signal(piecewise_expr, np.array([-test_t0]), t_start=-period/2.0, period=period)[0])
    
    fig.add_trace(go.Scatter(
        x=[test_t0, -test_t0], y=[val_pos, val_neg],
        mode='markers+text', name=f'Puntos de prueba (±t₀ = ±{test_t0:.2f}s)',
        text=[f"x({test_t0:.2f})={val_pos:.2f}", f"x({-test_t0:.2f})={val_neg:.2f}"],
        textposition="top center",
        marker=dict(size=11, color='#8b5cf6', symbol='diamond')
    ))
    
    fig.update_layout(
        title=f"Método Directo: Comparación x(t) vs x(-t) [Eje t=0 resaltado]",
        xaxis_title="Tiempo t [s]", yaxis_title="Amplitud",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0f172a"), margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8"),
        yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8")
    )
    return fig, val_pos, val_neg

def plot_parity_components_v2(intervals: list, period: float):
    """
    D3: Paridad método componentes: tres gráficas alineadas (xp, xi, xp+xi vs x(t)),
    con los límites de los tramos marcados y sus intervalos escritos en el eje.
    """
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
    
    fig.add_trace(go.Scatter(x=t_sym, y=y_orig, mode='lines', name='x(t) Original', line=dict(color='#2563eb', width=2, dash='dot')), row=3, col=1)
    fig.add_trace(go.Scatter(x=t_sym, y=y_p + y_i, mode='lines', name='xₚ(t) + xᵢ(t)', line=dict(color='#8b5cf6', width=2.5)), row=3, col=1)
    
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    for item in sorted_intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        for r in range(1, 4):
            fig.add_vline(x=t1, line_width=1, line_dash="dash", line_color="#94a3b8", row=r, col=1)
            fig.add_vline(x=t2, line_width=1, line_dash="dash", line_color="#94a3b8", row=r, col=1)
            
    fig.update_layout(
        height=600, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0f172a"), margin=dict(l=40, r=40, t=60, b=40),
        xaxis3_title="Tiempo t [s]"
    )
    return fig

def plot_signal_multi_period(intervals: list, period: float, num_periods: int = 3, animated_t: float = None):
    piecewise_expr = build_piecewise_sympy(intervals, period=period)
    half_p = (num_periods / 2.0) * period
    t_vals = np.linspace(-half_p, half_p, 1200)
    
    fig = go.Figure()
    fig.add_vrect(
        x0=-period/2.0, x1=period/2.0,
        fillcolor="rgba(37, 99, 235, 0.12)", opacity=0.8,
        layer="below", line_width=1.5, line_dash="dash", line_color="#2563eb",
        annotation_text=f"Período T₀ = {fmt_num(period)}s", annotation_position="top left",
        annotation_font=dict(color="#0f172a", size=12)
    )
    
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    for i, item in enumerate(sorted_intervals):
        t1, t2 = float(item['t1']), float(item['t2'])
        color = COLOR_PALETTE[i % len(COLOR_PALETTE)]
        for k in range(-int(num_periods/2 + 1), int(num_periods/2 + 2)):
            st1 = t1 + k * period
            st2 = t2 + k * period
            if st2 >= -half_p and st1 <= half_p:
                t_slice = np.linspace(max(-half_p, st1), min(half_p, st2), 150)
                y_slice = evaluate_periodic_signal(piecewise_expr, t_slice, t_start=-period/2.0, period=period)
                show_leg = (k == 0)
                fig.add_trace(go.Scatter(
                    x=t_slice, y=y_slice, mode='lines',
                    name=f"Tramo {i+1}: {item['expr']} ([{fmt_num(t1)}, {fmt_num(t2)}])",
                    line=dict(color=color, width=3),
                    showlegend=show_leg
                ))
                fig.add_vline(x=st1, line_width=1, line_dash="dot", line_color="#94a3b8")
                fig.add_vline(x=st2, line_width=1, line_dash="dot", line_color="#94a3b8")
                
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
        font=dict(color="#0f172a"), margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8"),
        yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8")
    )
    return fig

def plot_reconstruction_and_gibbs(t_vals: np.ndarray, y_orig: np.ndarray, y_rec: np.ndarray, num_harmonics: int):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_vals, y=y_orig, mode='lines', name='x(t) Original', line=dict(color='#0284c7', width=2.5)))
    fig.add_trace(go.Scatter(x=t_vals, y=y_rec, mode='lines', name=f'x_{{{num_harmonics}}}(t) Reconstruida', line=dict(color='#dc2626', width=2)))
    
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
        font=dict(color="#0f172a"), margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8"),
        yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8")
    )
    return fig, ecm
