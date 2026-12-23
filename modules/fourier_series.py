import sympy as sp
import numpy as np
from scipy.integrate import quad

t = sp.Symbol('t', real=True)

def compute_fourier_coefficients_original(intervals: list, period: float, num_harmonics: int = 10):
    from modules.parser import parse_expression
    w0_sym = 2 * sp.pi / period
    sorted_intervals = sorted(intervals, key=lambda x: x['t1'])
    
    a0_numeric = 0.0
    for item in sorted_intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        expr_raw = item['expr']
        expr = parse_expression(expr_raw) if isinstance(expr_raw, str) else expr_raw
        
        f_num = sp.lambdify(t, expr, 'numpy')
        val, _ = quad(lambda tv: float(f_num(tv)), t1, t2)
        a0_numeric += val
        
    a0_val = (2.0 / period) * a0_numeric
    a0_term_const = a0_val / 2.0
    
    an_vals, bn_vals = [], []
    for k in range(1, num_harmonics + 1):
        an_k_num, bn_k_num = 0.0, 0.0
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = parse_expression(item['expr'])
            
            f_cos = sp.lambdify(t, expr * sp.cos(k * w0_sym * t), 'numpy')
            val_cos, _ = quad(lambda tv: float(f_cos(tv)), t1, t2)
            an_k_num += val_cos
            
            f_sin = sp.lambdify(t, expr * sp.sin(k * w0_sym * t), 'numpy')
            val_sin, _ = quad(lambda tv: float(f_sin(tv)), t1, t2)
            bn_k_num += val_sin
            
        an_k = (2.0 / period) * an_k_num
        bn_k = (2.0 / period) * bn_k_num
        
        if abs(an_k) < 1e-6: an_k = 0.0
        if abs(bn_k) < 1e-6: bn_k = 0.0
        an_vals.append(an_k)
        bn_vals.append(bn_k)
        
    latex_steps = {
        'a0_formula': r"a_0 = rac{2}{T_0} \int_{-T_0/2}^{T_0/2} x(t) \, dt = " + f"{a0_val:.4f}" + r"\implies rac{a_0}{2} = " + f"{a0_term_const:.4f}",
        'an_formula': r"a_n = rac{2}{T_0} \int_{-T_0/2}^{T_0/2} x(t) \cos(n \omega_0 t) \, dt",
        'bn_formula': r"b_n = rac{2}{T_0} \int_{-T_0/2}^{T_0/2} x(t) \sin(n \omega_0 t) \, dt"
    }
    
    return {
        'a0_val': a0_val,
        'a0_half': a0_term_const,
        'an_vals': an_vals,
        'bn_vals': bn_vals,
        'latex_steps': latex_steps
    }

def reconstruct_fourier_series(a0_half: float, an_vals: list, bn_vals: list, period: float, t_vals: np.ndarray, num_harmonics: int) -> np.ndarray:
    w0 = 2.0 * np.pi / period
    y_rec = np.full_like(t_vals, a0_half)
    for k in range(1, min(num_harmonics, len(an_vals)) + 1):
        an, bn = an_vals[k-1], bn_vals[k-1]
        y_rec += an * np.cos(k * w0 * t_vals) + bn * np.sin(k * w0 * t_vals)
    return y_rec
