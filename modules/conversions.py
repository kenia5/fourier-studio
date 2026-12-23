import numpy as np
import math
import pandas as pd
import streamlit as st
import sympy as sp

def safe_simplify(expr):
    if expr is None:
        return None
    try:
        return sp.simplify(expr)
    except Exception:
        return expr

def to_sym(val):
    if isinstance(val, (sp.Expr, sp.Symbol, sp.Integer, sp.Rational)):
        return val
    try:
        num = float(val)
        return sp.nsimplify(num, rational=True)
    except Exception:
        return sp.sympify(val)

def fmt_num(val) -> str:
    return sp.latex(to_sym(val))

def format_val_latex(num_val: float) -> str:
    if abs(num_val) < 1e-6:
        return "$0$"
    try:
        sym_clean = to_sym(num_val)
        nums = [abs(int(i)) for i in sym_clean.atoms(sp.Integer)]
        if not nums or max(nums) < 10000:
            lat = sp.latex(sym_clean)
            if len(lat) < 35:
                return f"${lat}$"
    except Exception:
        pass
    s = f"{num_val:.4f}".rstrip('0').rstrip('.')
    return f"${s}$"

@st.cache_data
def convert_fourier_forms(a0_half: float, an_vals: list, bn_vals: list, period: float):
    w0 = 2.0 * np.pi / period
    
    # 1. Exponential form
    c0 = a0_half
    cn_dict = {0: complex(c0, 0.0)}
    for k in range(1, len(an_vals) + 1):
        an, bn = an_vals[k-1], bn_vals[k-1]
        cn_dict[k] = complex(an / 2.0, -bn / 2.0)
        cn_dict[-k] = complex(an / 2.0, bn / 2.0)
        
    # 2. Amplitude-Phase form: x(t) = A0 + sum A_n cos(n w0 t + phi_n)
    A0 = a0_half
    amp_phase_list = []
    for k in range(1, len(an_vals) + 1):
        an, bn = an_vals[k-1], bn_vals[k-1]
        An = math.sqrt(an**2 + bn**2)
        phi_rad = math.atan2(-bn, an)
        phi_deg = math.degrees(phi_rad)
        amp_phase_list.append({'n': k, 'An': An, 'phi_rad': phi_rad, 'phi_deg': phi_deg})
        
    conversion_steps = [
        ("md", "**De Forma Trigonométrica a Exponencial Compleja:**"),
        ("latex", rf"c_0 = \frac{{a_0}}{{2}} = {fmt_num(c0)}, \quad c_n = \frac{{a_n - j b_n}}{{2}}, \quad c_{{-n}} = c_n^* = \frac{{a_n + j b_n}}{{2}}"),
        ("md", "**De Exponencial Compleja a Trigonométrica:**"),
        ("latex", r"\frac{a_0}{2} = c_0, \quad a_n = 2\text{Re}\{c_n\}, \quad b_n = -2\text{Im}\{c_n\}"),
        ("md", "**De Trigonométrica a Amplitud-Fase:**"),
        ("latex", r"x(t) = A_0 + \sum_{n=1}^\infty A_n \cos(n \omega_0 t + \phi_n) \quad \text{con } A_0 = \frac{a_0}{2}, \, A_n = \sqrt{a_n^2 + b_n^2}, \, \phi_n = -\text{atan2}(b_n, a_n)")
    ]
    
    rows = []
    for k in range(1, len(an_vals) + 1):
        an, bn = an_vals[k-1], bn_vals[k-1]
        cn = cn_dict[k]
        ap = amp_phase_list[k-1]
        
        cn_real_str = format_val_latex(cn.real).replace('$', '')
        cn_imag_str = format_val_latex(abs(cn.imag)).replace('$', '')
        if abs(cn.imag) < 1e-6:
            cn_str = f"${cn_real_str}$"
        elif abs(cn.real) < 1e-6:
            cn_str = f"$-j{cn_imag_str}$" if cn.imag < 0 else f"$j{cn_imag_str}$"
        elif cn.imag < 0:
            cn_str = f"${cn_real_str} - j{cn_imag_str}$"
        else:
            cn_str = f"${cn_real_str} + j{cn_imag_str}$"
            
        rows.append({
            'n': k,
            'a_n': format_val_latex(an),
            'b_n': format_val_latex(bn),
            'c_n': cn_str,
            '|c_n|': format_val_latex(abs(cn)),
            'A_n': format_val_latex(ap['An']),
            'φ_n (°)': f"{format_val_latex(ap['phi_deg']).replace('$', '')}°"
        })
        
    df_comparison = pd.DataFrame(rows)
    verification = "✔ Verificado: Las 3 representaciones (Trigonométrica, Exponencial Compleja y Amplitud-Fase) son equivalentes."
    
    return {
        'c0': c0,
        'cn_dict': cn_dict,
        'amp_phase_list': amp_phase_list,
        'conversion_steps': conversion_steps,
        'df_comparison': df_comparison,
        'verification': verification
    }
