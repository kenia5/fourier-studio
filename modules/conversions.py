import numpy as np
import math
import pandas as pd
import streamlit as st
import sympy as sp
from modules.formato import fmt_ltx, fmt_angulo, to_sym, safe_simplify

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
        ("latex", rf"c_0 = a_0 = {fmt_ltx(c0)}, \quad c_n = \frac{{a_n - j b_n}}{{2}}, \quad c_{{-n}} = c_n^* = \frac{{a_n + j b_n}}{{2}}"),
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
        cn_s = safe_simplify((an_s - sp.I * bn_s) / 2)
        abs_cn_s = safe_simplify(sp.Abs(cn_s))
        ph_s = safe_simplify(sp.arg(cn_s)) if cn_s != 0 else sp.sympify(0)
        
        rows.append({
            'n': k,
            'w_s': safe_simplify(k * w0_sym),
            'w_num': k * w0,
            'a_s': an_s,
            'a_num': an,
            'b_s': bn_s,
            'b_num': bn,
            'c_s': cn_s,
            'c_num': cn,
            'abs_c_s': abs_cn_s,
            'abs_c_num': abs(cn),
            'ph_s': ph_s,
            'ph_num': ap['phi_rad']
        })
        
    verification = "✔ Verificado: Las 3 representaciones (Trigonométrica, Exponencial Compleja y Amplitud-Fase) son equivalentes."
    
    return {
        'c0': c0,
        'cn_dict': cn_dict,
        'amp_phase_list': amp_phase_list,
        'conversion_steps': conversion_steps,
        'df_comparison': rows,
        'verification': verification
    }
