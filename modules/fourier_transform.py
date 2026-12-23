import sympy as sp
import numpy as np
from scipy.integrate import quad

t = sp.Symbol('t', real=True)
w = sp.Symbol('w', real=True)

def compute_fourier_transform(intervals: list):
    from modules.parser import parse_expression
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    F_w_parts = []
    
    for item in sorted_intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        expr_raw = item['expr']
        expr = parse_expression(expr_raw) if isinstance(expr_raw, str) else expr_raw
        try:
            part = sp.integrate(expr * sp.exp(-sp.I * w * t), (t, t1, t2))
            F_w_parts.append(part)
        except Exception:
            pass
            
    if F_w_parts:
        F_w_sym = sp.simplify(sp.Add(*F_w_parts))
        latex_f_w = sp.latex(F_w_sym)
    else:
        F_w_sym = None
        latex_f_w = r"F(\omega) = \int_{-\infty}^{\infty} x(t) e^{-j\omega t} \, dt"
        
    return {'F_w_sym': F_w_sym, 'latex_f_w': latex_f_w}

def evaluate_ft_spectrum(intervals: list, w_vals: np.ndarray):
    from modules.parser import parse_expression
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    F_vals = []
    
    for wv in w_vals:
        total_real, total_imag = 0.0, 0.0
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = parse_expression(item['expr'])
            f_real = sp.lambdify(t, expr * sp.cos(wv * t), 'numpy')
            f_imag = sp.lambdify(t, -expr * sp.sin(wv * t), 'numpy')
            val_r, _ = quad(lambda tv: float(f_real(tv)), t1, t2)
            val_i, _ = quad(lambda tv: float(f_imag(tv)), t1, t2)
            total_real += val_r
            total_imag += val_i
        F_vals.append(complex(total_real, total_imag))
        
    F_vals = np.array(F_vals)
    return np.abs(F_vals), np.degrees(np.angle(F_vals))

def plot_fourier_transform_spectrum(w_vals: np.ndarray, mag: np.ndarray, phase_deg: np.ndarray):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, subplot_titles=("Espectro Continuo de Magnitud |F(ω)|", "Espectro Continuo de Fase ∠F(ω) [°]"))
    fig.add_trace(go.Scatter(x=w_vals, y=mag, mode='lines', name='|F(ω)|', line=dict(color='#1f77b4', width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=w_vals, y=phase_deg, mode='lines', name='∠F(ω)', line=dict(color='#ff7f0e', width=2)), row=2, col=1)
    fig.update_layout(height=550, title="Transformada de Fourier - Espectro Continuo", xaxis2_title="Frecuencia angular ω [rad/s]", template="plotly_white", margin=dict(l=40, r=40, t=60, b=40))
    return fig
