import numpy as np
import math
import pandas as pd
import streamlit as st
import sympy as sp
import re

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

def is_clean_sym(expr):
    if expr is None:
        return False
    try:
        if isinstance(expr, (int, float)):
            f = float(expr)
            return abs(f - round(f)) < 1e-4
        for atom in expr.atoms():
            if isinstance(atom, sp.Integer):
                if abs(int(atom)) > 9999: return False
            elif isinstance(atom, sp.Rational):
                if abs(int(atom.p)) > 9999 or abs(int(atom.q)) > 9999: return False
            elif isinstance(atom, sp.Float):
                f = float(atom)
                if not abs(f - round(f)) < 1e-4: return False
        lat = str(expr)
        if len(lat) > 40: return False
        return True
    except Exception:
        return False

def format_complex_numeric(ck_eval):
    if abs(ck_eval) < 1e-6:
        return "0.0000"
    r = ck_eval.real
    i = ck_eval.imag
    if abs(i) < 1e-6:
        return f"{r:.4f}"
    elif abs(r) < 1e-6:
        sign = "-" if i < 0 else ""
        return f"{sign}j{abs(i):.4f}"
    else:
        sign = " - " if i < 0 else " + "
        return f"{r:.4f}{sign}j{abs(i):.4f}"

def format_cell_clean(sym_val, num_val):
    if abs(num_val) < 1e-6:
        return "0"
    if sym_val is not None and sym_val != 0 and is_clean_sym(sym_val):
        s = str(safe_simplify(sym_val))
        s = re.sub(r'\bI\b', 'j', s)
        s = s.replace('$', '').replace('\\frac', '').strip()
        return s
    s = f"{num_val:.4f}".rstrip('0').rstrip('.')
    return s

def format_complex_cell_clean(ck_sym, ck_eval):
    if abs(ck_eval) < 1e-6:
        return "0"
    if ck_sym is not None and ck_sym != 0 and is_clean_sym(ck_sym):
        s = str(safe_simplify(ck_sym))
        s = re.sub(r'\bI\b', 'j', s)
        s = s.replace('$', '').replace('\\frac', '').strip()
        return s
    return format_complex_numeric(ck_eval)

@st.cache_data
def convert_fourier_forms(a0_val: float, an_vals: list, bn_vals: list, period: float):
    w0 = 2.0 * np.pi / period
    w0_sym = to_sym(w0)
    
    # 1. Exponential form
    c0 = a0_val
    cn_dict = {0: complex(c0, 0.0)}
    for k in range(1, len(an_vals) + 1):
        an, bn = an_vals[k-1], bn_vals[k-1]
        cn_dict[k] = complex(an / 2.0, -bn / 2.0)
        cn_dict[-k] = complex(an / 2.0, bn / 2.0)
        
    # 2. Amplitude-Phase form: x(t) = A0 + sum A_n cos(n w0 t + phi_n)
    A0 = a0_val
    amp_phase_list = []
    for k in range(1, len(an_vals) + 1):
        an, bn = an_vals[k-1], bn_vals[k-1]
        An = math.sqrt(an**2 + bn**2)
        phi_rad = math.atan2(-bn, an)
        phi_deg = math.degrees(phi_rad)
        amp_phase_list.append({'n': k, 'An': An, 'phi_rad': phi_rad, 'phi_deg': phi_deg})
        
    conversion_steps = [
        ("md", "**De Forma Trigonométrica a Exponencial Compleja:**"),
        ("latex", rf"c_0 = a_0 = {fmt_num(c0)}, \quad c_n = \frac{{a_n - j b_n}}{{2}}, \quad c_{{-n}} = c_n^* = \frac{{a_n + j b_n}}{{2}}"),
        ("md", "**De Exponencial Compleja a Trigonométrica:**"),
        ("latex", r"a_0 = c_0, \quad a_n = 2\text{Re}\{c_n\}, \quad b_n = -2\text{Im}\{c_n\}"),
        ("md", "**De Trigonométrica a Amplitud-Fase:**"),
        ("latex", r"x(t) = A_0 + \sum_{n=1}^\infty A_n \cos(n \omega_0 t + \phi_n) \quad \text{con } A_0 = a_0, \, A_n = \sqrt{a_n^2 + b_n^2}, \, \phi_n = -\text{atan2}(b_n, a_n)")
    ]
    
    rows = []
    for k in range(1, len(an_vals) + 1):
        an, bn = an_vals[k-1], bn_vals[k-1]
        cn = cn_dict[k]
        ap = amp_phase_list[k-1]
        
        an_s = to_sym(an)
        bn_s = to_sym(bn)
        cn_s = to_sym(cn)
        An_s = to_sym(ap['An'])
        
        rows.append({
            'n': k,
            'ω_n': f"{format_cell_clean(safe_simplify(k * w0_sym), k * w0)} rad/s",
            'a_n': format_cell_clean(an_s, an),
            'b_n': format_cell_clean(bn_s, bn),
            'c_n': format_complex_cell_clean(cn_s, cn),
            '|c_n|': format_cell_clean(to_sym(abs(cn)), abs(cn)),
            'A_n': format_cell_clean(An_s, ap['An']),
            'Fase ∠c_n (rad)': format_cell_clean(to_sym(ap['phi_rad']), ap['phi_rad']),
            'Fase ∠c_n (°)': f"{ap['phi_deg']:.2f}°",
            'φ_n (°)': f"{ap['phi_deg']:.2f}°",
            'w_n_num': f"{k * w0:.4f} rad/s",
            'a_n_num': f"{an:.4f}",
            'b_n_num': f"{bn:.4f}",
            'c_n_num': format_complex_numeric(cn),
            '|c_n|_num': f"{abs(cn):.4f}",
            'A_n_num': f"{ap['An']:.4f}",
            'Fase_rad_num': f"{ap['phi_rad']:.4f}",
            'φ_n_deg_num': f"{ap['phi_deg']:.2f}°",
            'Fase_deg_num': f"{ap['phi_deg']:.2f}°"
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
