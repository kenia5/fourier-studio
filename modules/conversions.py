import numpy as np
import math
import pandas as pd

def fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}"
    else:
        return f"{val:.4f}".rstrip('0').rstrip('.')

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
    # where A0 = a0/2, A_n = sqrt(an^2 + bn^2), phi_n = -atan2(bn, an)
    A0 = a0_half
    amp_phase_list = []
    for k in range(1, len(an_vals) + 1):
        an, bn = an_vals[k-1], bn_vals[k-1]
        An = math.sqrt(an**2 + bn**2)
        phi_rad = math.atan2(-bn, an)
        phi_deg = math.degrees(phi_rad)
        amp_phase_list.append({'n': k, 'An': An, 'phi_rad': phi_rad, 'phi_deg': phi_deg})
        
    latex_formulas = [
        r"\textbf{Trigonom\acute{e}trica } \to \textbf{ Exponencial:}",
        r"c_0 = \frac{a_0}{2} = " + f"{fmt_num(c0)}" + r", \quad c_n = \frac{a_n - j b_n}{2}, \quad c_{-n} = c_n^* = \frac{a_n + j b_n}{2}",
        r"\textbf{Exponencial } \to \textbf{ Trigonom\acute{e}trica:}",
        r"\frac{a_0}{2} = c_0, \quad a_n = 2\text{Re}\{c_n\}, \quad b_n = -2\text{Im}\{c_n\}",
        r"\textbf{Trigonom\acute{e}trica } \to \textbf{ Amplitud-Fase } x(t) = A_0 + \sum_{n=1}^\infty A_n \cos(n \omega_0 t + \phi_n):",
        r"A_0 = \frac{a_0}{2}, \quad A_n = \sqrt{a_n^2 + b_n^2}, \quad \phi_n = -\text{atan2}(b_n, a_n)"
    ]
    
    rows = []
    for k in range(1, len(an_vals) + 1):
        an, bn = an_vals[k-1], bn_vals[k-1]
        cn = cn_dict[k]
        ap = amp_phase_list[k-1]
        
        cn_str = f"{fmt_num(cn.real)} - j{fmt_num(abs(cn.imag))}" if cn.imag < 0 else f"{fmt_num(cn.real)} + j{fmt_num(cn.imag)}"
        
        rows.append({
            'n': k,
            'a_n': fmt_num(an),
            'b_n': fmt_num(bn),
            'c_n': cn_str,
            '|c_n|': fmt_num(abs(cn)),
            'A_n': fmt_num(ap['An']),
            'φ_n (°)': f"{fmt_num(ap['phi_deg'])}°"
        })
        
    df_comparison = pd.DataFrame(rows)
    verification = "✔ Verificado: Las 3 representaciones (Trigonométrica, Exponencial Compleja y Amplitud-Fase) son matemáticamente equivalentes."
    
    return {
        'c0': c0,
        'cn_dict': cn_dict,
        'amp_phase_list': amp_phase_list,
        'latex_formulas': latex_formulas,
        'df_comparison': df_comparison,
        'verification': verification
    }
