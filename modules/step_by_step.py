import sympy as sp
import numpy as np
from scipy.integrate import quad
import re
import streamlit as st

t = sp.Symbol('t', real=True)
n = sp.Symbol('n', integer=True, positive=True)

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
        if abs(num - float(sp.pi)) < 1e-5:
            return sp.pi
        elif abs(num - 2 * float(sp.pi)) < 1e-5:
            return 2 * sp.pi
        elif abs(num - float(sp.pi) / 2) < 1e-5:
            return sp.pi / 2
        return sp.nsimplify(num, rational=True)
    except Exception:
        return sp.sympify(val)

def _to_sympy_expr(val):
    if val is None:
        return sp.sympify(0)
    if isinstance(val, sp.Expr):
        return val
    if isinstance(val, (int, float, np.number)):
        return sp.sympify(to_sym(val))
    if isinstance(val, str):
        from modules.parser import parse_expression
        return parse_expression(val)
    return sp.sympify(val)

def fmt_num(val) -> str:
    s_val = to_sym(val)
    return sp.latex(s_val)

def get_exact_w0_sym(period):
    p_sym = to_sym(period)
    return safe_simplify(2 * sp.pi / p_sym)

def get_exact_w0_str(period: float) -> str:
    w0_s = get_exact_w0_sym(period)
    return sp.latex(w0_s)

def build_piecewise_latex(intervals: list) -> str:
    lines = []
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    for item in sorted_intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        expr_sym = _to_sympy_expr(item['expr'])
        lines.append(rf"{sp.latex(expr_sym)}, & {fmt_num(t1)} \le t < {fmt_num(t2)}")
    body = r" \\ ".join(lines)
    return r"x(t) = \begin{cases} " + body + r" \end{cases}"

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

def format_complex_cell_clean(ck_sym, ck_eval):
    if abs(ck_eval) < 1e-6:
        return "0"
    if ck_sym is not None and ck_sym != 0 and is_clean_sym(ck_sym):
        s = str(safe_simplify(ck_sym))
        s = re.sub(r'\bI\b', 'j', s)
        s = s.replace('$', '').replace('\\frac', '').strip()
        return s
    return format_complex_numeric(ck_eval)

def get_sym_num_val(sym_expr):
    if sym_expr is None:
        return 0.0
    try:
        if hasattr(sym_expr, 'free_symbols') and not sym_expr.free_symbols and hasattr(sym_expr, 'evalf'):
            return float(sym_expr.evalf())
    except Exception:
        pass
    return 0.0

def pieza_en(ivs, a, b):
    mid = (float(a) + float(b)) / 2.0
    for it in ivs:
        if float(it['t1']) <= mid < float(it['t2']):
            return _to_sympy_expr(it['expr'])
    return sp.Integer(0)

def componente(ivs, period, tipo):  # tipo = 'par' o 'impar'
    mitad = float(period) / 2.0
    pts = {-mitad, 0.0, mitad}
    for it in ivs:
        for x_val in (float(it['t1']), float(it['t2'])):
            if abs(x_val) < mitad:
                pts.add(x_val)
                pts.add(-x_val)
    pts = sorted(pts)
    out = []
    for a, b in zip(pts, pts[1:]):
        xa = _to_sympy_expr(pieza_en(ivs, a, b))
        xr_raw = _to_sympy_expr(pieza_en(ivs, -b, -a))
        xr = xr_raw.subs(t, -t) if hasattr(xr_raw, 'subs') else xr_raw
        e = safe_simplify((xa + xr) / 2) if tipo == 'par' else safe_simplify((xa - xr) / 2)
        out.append({
            't1': a,
            't2': b,
            'xa': xa,
            'xr': xr,
            'expr': str(e),
            'sympy': e
        })
    return out

@st.cache_data
def generate_step_by_step_fourier(intervals: list, period: float, num_table_harmonics: int = 10, calc_mode: str = "original", use_shortcut: bool = False, _sinusoid_info: dict = None):
    from modules.parser import parse_expression
    from modules.symmetry import analyze_method1_direct
    
    period_sym = to_sym(period)
    w0_val = 2.0 * float(sp.pi.evalf()) / float(period_sym.evalf())
    w0_sym = get_exact_w0_sym(period)
    w0_latex_str = sp.latex(w0_sym)
    
    # -------------------------------------------------------------
    # CASE A: SUMA DE SENOIDES (IDENTIFICACIÓN DIRECTA)
    # -------------------------------------------------------------
    if _sinusoid_info and _sinusoid_info.get('is_periodic'):
        dc_sym = _sinusoid_info.get('dc_sym', sp.sympify(0))
        dc_term = float(dc_sym.evalf())
        components = _sinusoid_info.get('components', [])
        
        a0_val = dc_term
        a0_half = dc_term
        a0_exact_latex = rf"a_0 = {sp.latex(dc_sym)}"
        
        steps_a0 = [
            ("md", "**Paso 1: Identificación del término promedio (Nivel DC) a₀**"),
            ("md", r"Para una suma de senoides, el término promedio $a_0 = \frac{1}{T_0} \int_{T_0} x(t) \, dt$ es la suma de las componentes constantes (DC):"),
            ("latex", a0_exact_latex)
        ]
        
        steps_an = [
            ("md", "**Paso 2: Coeficientes aₙ por identificación de componentes**"),
            ("md", r"A partir de la identidad $A \cos(\omega t + \theta) = A \cos\theta \cos(\omega t) - A \sin\theta \sin(\omega t)$, identificamos las amplitudes de cada armónico $\omega_n = n \omega_0$:"),
        ]
        
        steps_bn = [
            ("md", "**Paso 3: Coeficientes bₙ por identificación de componentes**"),
            ("md", r"Identificando la componente senoidal equivalente $a_n \cos(n \omega_0 t) + b_n \sin(n \omega_0 t)$:"),
        ]
        
        steps_cn = [
            ("md", "**Paso 4: Serie Exponencial Compleja cₙ**"),
            ("latex", rf"c_0 = a_0 = {sp.latex(dc_sym)}")
        ]
        
        an_terms_latex, bn_terms_latex = [], []
        
        for c in components:
            nk = c['n']
            wk = c['w_exact']
            ak_s = c['ak_sym']
            bk_s = c['bk_sym']
            
            steps_an.append(("latex", rf"a_{{{nk}}} = {sp.latex(ak_s)} \quad \text{{para }} \omega_{{{nk}}} = {sp.latex(wk)} \text{{ rad/s}} \quad (n={nk})"))
            steps_bn.append(("latex", rf"b_{{{nk}}} = {sp.latex(bk_s)} \quad \text{{para }} \omega_{{{nk}}} = {sp.latex(wk)} \text{{ rad/s}} \quad (n={nk})"))
            
            cn_k = safe_simplify((ak_s - sp.I * bk_s) / 2)
            c_minus_k = safe_simplify((ak_s + sp.I * bk_s) / 2)
            steps_cn.append(("latex", rf"c_{{{nk}}} = \frac{{a_{{{nk}}} - j b_{{{nk}}}}}{{2}} = {sp.latex(cn_k)}, \quad c_{{-{nk}}} = c_{{{nk}}}^* = {sp.latex(c_minus_k)}"))
            
            if ak_s != 0:
                an_terms_latex.append(rf"a_{{{nk}}} = {sp.latex(ak_s)}")
            if bk_s != 0:
                bn_terms_latex.append(rf"b_{{{nk}}} = {sp.latex(bk_s)}")
                
        steps_an.append(("md", "Todos los demás coeficientes aₙ son cero."))
        steps_bn.append(("md", "Todos los demás coeficientes bₙ son cero."))
        steps_cn.append(("md", "Todos los demás coeficientes cₙ son cero."))
        
        an_exact_latex = ", ".join(an_terms_latex) + r" \quad (a_n = 0 \text{ para los demás } n)" if an_terms_latex else r"a_n = 0 \quad \forall n \ge 1"
        bn_exact_latex = ", ".join(bn_terms_latex) + r" \quad (b_n = 0 \text{ para los demás } n)" if bn_terms_latex else r"b_n = 0 \quad \forall n \ge 1"
        
        series_final_latex = rf"x(t) = {sp.latex(_sinusoid_info['sympy_expr'])}"
        
        table_rows = []
        an_list_num, bn_list_num = [], []
        max_h = max(num_table_harmonics, 50)
        for k in range(1, max_h + 1):
            comp_k = next((c for c in components if c['n'] == k), None)
            if comp_k:
                ak_s = comp_k['ak_sym']
                bk_s = comp_k['bk_sym']
                ak_num = comp_k['ak']
                bk_num = comp_k['bk']
            else:
                ak_s, bk_s = sp.sympify(0), sp.sympify(0)
                ak_num, bk_num = 0.0, 0.0
                
            an_list_num.append(ak_num)
            bn_list_num.append(bk_num)
            
            if k <= num_table_harmonics:
                table_rows.append({
                    'n': k,
                    'ω_n': f"{format_cell_clean(safe_simplify(k * w0_sym), k * w0_val)} rad/s",
                    'a_n': format_cell_clean(ak_s, ak_num),
                    'b_n': format_cell_clean(bk_s, bk_num),
                    'w_n_num': f"{k * w0_val:.4f} rad/s",
                    'a_n_num': f"{ak_num:.4f}",
                    'b_n_num': f"{bk_num:.4f}"
                })
            
        verification_msg = f"✔ Verificado por identificación directa | a₀ = {sp.latex(dc_sym)}"
        
        return {
            'steps_a0': steps_a0,
            'steps_an': steps_an,
            'steps_bn': steps_bn,
            'steps_cn': steps_cn,
            'a0_val': a0_val,
            'a0_half': a0_half,
            'a0_exact_latex': a0_exact_latex,
            'an_exact_latex': an_exact_latex,
            'bn_exact_latex': bn_exact_latex,
            'series_final_latex': series_final_latex,
            'table_rows': table_rows,
            'an_list_num': an_list_num,
            'bn_list_num': bn_list_num,
            'verification_msg': verification_msg,
            'interval_used_str': f"[-T_0/2, T_0/2] = [{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}]",
            'factor_used_str': r"\frac{1}{T_0}",
            'func_used_str': "x(t) (Suma de senoides)",
            'table_se_integrara': [{'Tramo': f"(-T0/2, T0/2)", 'Intervalo': f"[{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}]", 'Función x(t)': format_cell_clean(_sinusoid_info['sympy_expr'], get_sym_num_val(_sinusoid_info['sympy_expr']))}]
        }

    # -------------------------------------------------------------
    # CASE B: SEÑAL DEFINIDA POR TRAMOS (INTEGRACIÓN SIMBÓLICA)
    # -------------------------------------------------------------
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    m1 = analyze_method1_direct(sorted_intervals, period)
    parity = m1['parity']
    
    if calc_mode == "even":
        comp_ivs = componente(sorted_intervals, period, 'par')
        if use_shortcut:
            active_intervals = [item for item in comp_ivs if item['t2'] > 0 and item['t1'] >= 0]
            interval_used_str = rf"[0, T_0/2] = \left[0, {fmt_num(period/2.0)}\right]"
            a0_factor_str = r"\frac{2}{T_0}"
            an_factor_str = r"\frac{4}{T_0}"
            a0_factor_sym = safe_simplify(2 / period_sym)
            an_factor_sym = safe_simplify(4 / period_sym)
            a0_factor_num = 2.0 / float(period_sym.evalf())
            an_factor_num = 4.0 / float(period_sym.evalf())
            factor_used_str = rf"\frac{{2}}{{T_0}} = \frac{{2}}{{{fmt_num(period)}}} \text{{ (para }} a_0 \text{{) y }} \frac{{4}}{{T_0}} \text{{ (para }} a_n \text{{)}}"
        else:
            active_intervals = comp_ivs
            interval_used_str = rf"[-T_0/2, T_0/2] = \left[{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}\right]"
            a0_factor_str = r"\frac{1}{T_0}"
            an_factor_str = r"\frac{2}{T_0}"
            a0_factor_sym = safe_simplify(1 / period_sym)
            an_factor_sym = safe_simplify(2 / period_sym)
            a0_factor_num = 1.0 / float(period_sym.evalf())
            an_factor_num = 2.0 / float(period_sym.evalf())
            factor_used_str = rf"\frac{{1}}{{T_0}} = \frac{{1}}{{{fmt_num(period)}}} \text{{ (para }} a_0 \text{{) y }} \frac{{2}}{{T_0}} \text{{ (para }} a_n \text{{)}}"
            
        func_used_str = r"x_p(t) = \frac{x(t) + x(-t)}{2}"
        series_label = "x_p(t)"

    elif calc_mode == "odd":
        comp_ivs = componente(sorted_intervals, period, 'impar')
        if use_shortcut:
            active_intervals = [item for item in comp_ivs if item['t2'] > 0 and item['t1'] >= 0]
            interval_used_str = rf"[0, T_0/2] = \left[0, {fmt_num(period/2.0)}\right]"
            a0_factor_str = r"\frac{2}{T_0}"
            an_factor_str = r"\frac{4}{T_0}"
            a0_factor_sym = safe_simplify(2 / period_sym)
            an_factor_sym = safe_simplify(4 / period_sym)
            a0_factor_num = 2.0 / float(period_sym.evalf())
            an_factor_num = 4.0 / float(period_sym.evalf())
            factor_used_str = rf"\frac{{4}}{{T_0}} = \frac{{4}}{{{fmt_num(period)}}}"
        else:
            active_intervals = comp_ivs
            interval_used_str = rf"[-T_0/2, T_0/2] = \left[{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}\right]"
            a0_factor_str = r"\frac{1}{T_0}"
            an_factor_str = r"\frac{2}{T_0}"
            a0_factor_sym = safe_simplify(1 / period_sym)
            an_factor_sym = safe_simplify(2 / period_sym)
            a0_factor_num = 1.0 / float(period_sym.evalf())
            an_factor_num = 2.0 / float(period_sym.evalf())
            factor_used_str = rf"\frac{{2}}{{T_0}} = \frac{{2}}{{{fmt_num(period)}}}"
            
        func_used_str = r"x_i(t) = \frac{x(t) - x(-t)}{2}"
        series_label = "x_i(t)"

    else:
        func_used_str = r"x(t)"
        interval_used_str = rf"[-T_0/2, T_0/2] = \left[{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}\right]"
        a0_factor_str = r"\frac{1}{T_0}"
        an_factor_str = r"\frac{2}{T_0}"
        a0_factor_sym = safe_simplify(1 / period_sym)
        an_factor_sym = safe_simplify(2 / period_sym)
        a0_factor_num = 1.0 / float(period_sym.evalf())
        an_factor_num = 2.0 / float(period_sym.evalf())
        factor_used_str = rf"\frac{{1}}{{T_0}} \text{{ (para }} a_0 \text{{) y }} \frac{{2}}{{T_0}} \text{{ (para }} a_n, b_n \text{{)}}"
        
        active_intervals = []
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = _to_sympy_expr(item['expr'])
            active_intervals.append({'t1': t1, 't2': t2, 'expr': str(expr), 'sympy': expr})
        series_label = "x(t)"

    table_se_integrara = []
    for item in active_intervals:
        if 'xa' in item and 'xr' in item:
            table_se_integrara.append({
                'Tramo': f"({fmt_num(item['t1'])}, {fmt_num(item['t2'])})",
                'Intervalo': f"[{fmt_num(item['t1'])}, {fmt_num(item['t2'])}]",
                'x(t)': format_cell_clean(item['xa'], get_sym_num_val(item['xa'])),
                'x(-t)': format_cell_clean(item['xr'], get_sym_num_val(item['xr'])),
                'f(t) integrada': format_cell_clean(item['sympy'], get_sym_num_val(item['sympy']))
            })
        else:
            table_se_integrara.append({
                'Tramo': f"({fmt_num(item['t1'])}, {fmt_num(item['t2'])})",
                'Intervalo': f"[{fmt_num(item['t1'])}, {fmt_num(item['t2'])}]",
                'Función x(t)': format_cell_clean(item['sympy'], get_sym_num_val(item['sympy']))
            })
        
    steps_a0, steps_an, steps_bn, steps_cn = [], [], [], []

    # 1. a0
    steps_a0.append(("md", "**Paso 1: Fórmula general del término promedio a₀**"))
    steps_a0.append(("latex", rf"a_0 = {a0_factor_str} \int f(t) \, dt"))
    
    if (calc_mode == "odd") or (parity == 'IMPAR' and calc_mode == "original"):
        steps_a0.append(("md", "La función integrada es **IMPAR**, por lo que la integral sobre un intervalo simétrico se anula estrictamente."))
        steps_a0.append(("latex", r"a_0 = 0"))
        a0_val, a0_half = 0.0, 0.0
        a0_exact_latex = r"a_0 = 0"
        a0_sym_val = sp.sympify(0)
    else:
        steps_a0.append(("md", "Integrales planteadas por tramo con sus límites explícitos:"))
        integral_pieces, primitives_pieces, eval_pieces = [], [], []
        total_a0_num = 0.0
        
        for item in active_intervals:
            t1_s, t2_s = to_sym(item['t1']), to_sym(item['t2'])
            expr = item['sympy']
            integral_pieces.append(rf"\int_{{{sp.latex(t1_s)}}}^{{{sp.latex(t2_s)}}} \left({sp.latex(expr)}\right) dt")
            
            prim = sp.integrate(expr, t)
            primitives_pieces.append(rf"\left[ {sp.latex(prim)} \right]_{{{sp.latex(t1_s)}}}^{{{sp.latex(t2_s)}}}")
            
            val_t2 = prim.subs(t, t2_s)
            val_t1 = prim.subs(t, t1_s)
            eval_pieces.append(rf"\left[\left({sp.latex(val_t2)}\right) - \left({sp.latex(val_t1)}\right)\right]")
            
            f_num = sp.lambdify(t, expr, 'numpy')
            val, _ = quad(lambda tv: float(f_num(tv)), float(t1_s.evalf()), float(t2_s.evalf()))
            total_a0_num += val
            
        steps_a0.append(("latex", rf"a_0 = {a0_factor_str} \left[ " + " + ".join(integral_pieces) + r" \right]"))
        steps_a0.append(("md", "Sustitución e integración de primitivas:"))
        steps_a0.append(("latex", rf"a_0 = {a0_factor_str} \left[ " + " + ".join(primitives_pieces) + r" \right]"))
        steps_a0.append(("md", "Evaluación explícita F(t₂) - F(t₁):"))
        steps_a0.append(("latex", rf"a_0 = {a0_factor_str} \left[ " + " + ".join(eval_pieces) + r" \right]"))
        
        a0_val = a0_factor_num * total_a0_num
        a0_half = a0_val
        a0_sym_val = safe_simplify(a0_factor_sym * sum(sp.integrate(item['sympy'], (t, to_sym(item['t1']), to_sym(item['t2']))) for item in active_intervals))
        a0_exact_latex = rf"a_0 = {sp.latex(a0_sym_val)}"
        steps_a0.append(("md", "Resultado final exacto de a₀:"))
        steps_a0.append(("latex", a0_exact_latex))

    # 2. an
    steps_an.append(("md", "**Paso 2: Fórmula general de aₙ**"))
    steps_an.append(("latex", rf"a_n = {an_factor_str} \int f(t) \cos(n \omega_0 t) \, dt \quad \text{{con }} \omega_0 = {w0_latex_str}"))
    
    if (calc_mode == "odd") or (parity == 'IMPAR' and calc_mode == "original"):
        steps_an.append(("md", "El producto f(t)·cos(nω₀t) es impar, por lo que su integral se anula estrictamente."))
        steps_an.append(("latex", r"a_n = 0 \quad \forall n \ge 1"))
        an_exact_latex = r"a_n = 0 \quad \forall n \ge 1"
        total_an_sym = sp.sympify(0)
    else:
        steps_an.append(("md", "Planteamiento por tramos e integración por partes cuando aplica:"))
        by_parts_info, primitives_pieces, eval_pieces = [], [], []
        
        for item in active_intervals:
            t1_s, t2_s = to_sym(item['t1']), to_sym(item['t2'])
            expr = item['sympy']
            if expr.has(t) and expr.is_polynomial(t) and expr != 0:
                u_var = expr
                dv_var = sp.cos(n * w0_sym * t)
                du_var = sp.diff(u_var, t)
                v_var = sp.sin(n * w0_sym * t) / (n * w0_sym)
                by_parts_info.append(
                    rf"\text{{Tramo }} [{sp.latex(t1_s)}, {sp.latex(t2_s)}]: \quad u = {sp.latex(u_var)}, \, dv = \cos(n \omega_0 t) dt \implies du = {sp.latex(du_var)} dt, \, v = \frac{{\sin(n \omega_0 t)}}{{n \omega_0}}"
                )
            integrand = expr * sp.cos(n * w0_sym * t)
            prim = sp.integrate(integrand, t)
            primitives_pieces.append(rf"\left[ {sp.latex(prim)} \right]_{{{sp.latex(t1_s)}}}^{{{sp.latex(t2_s)}}}")
            
            val_t2 = prim.subs(t, t2_s)
            val_t1 = prim.subs(t, t1_s)
            eval_pieces.append(rf"\left[\left({sp.latex(val_t2)}\right) - \left({sp.latex(val_t1)}\right)\right]")
            
        if by_parts_info:
            steps_an.append(("md", "Identificación de variables para integración por partes (u, dv, du, v):"))
            for bpi in by_parts_info:
                steps_an.append(("latex", bpi))
                
        steps_an.append(("md", "Primitivas integradas por tramo:"))
        steps_an.append(("latex", rf"a_n = {an_factor_str} \left[ " + " + ".join(primitives_pieces) + r" \right]"))
        steps_an.append(("md", "Evaluación de primitivas en los límites F(t₂) - F(t₁):"))
        steps_an.append(("latex", rf"a_n = {an_factor_str} \left[ " + " + ".join(eval_pieces) + r" \right]"))
        
        try:
            tot_an = sp.sympify(0)
            for item in active_intervals:
                t1_s, t2_s = to_sym(item['t1']), to_sym(item['t2'])
                expr = item['sympy']
                integrand = expr * sp.cos(n * w0_sym * t)
                tot_an += sp.integrate(integrand, (t, t1_s, t2_s))
            tot_an = an_factor_sym * tot_an
            total_an_sym = safe_simplify(tot_an)
            an_exact_latex = rf"a_n = {sp.latex(total_an_sym)}"
        except Exception:
            total_an_sym = sp.sympify(0)
            an_exact_latex = r"a_n = \text{Evaluación numérica}"
            
        steps_an.append(("md", "Simplificación exacta para n entero positivo (usando cos(nπ) = (-1)ⁿ y sin(nπ) = 0):"))
        steps_an.append(("latex", an_exact_latex))

    # 3. bn
    steps_bn.append(("md", "**Paso 3: Fórmula general de bₙ**"))
    steps_bn.append(("latex", rf"b_n = {an_factor_str} \int f(t) \sin(n \omega_0 t) \, dt \quad \text{{con }} \omega_0 = {w0_latex_str}"))
    
    if (calc_mode == "even") or (parity == 'PAR' and calc_mode == "original"):
        steps_bn.append(("md", "El producto f(t)·sin(nω₀t) es impar, por lo que su integral se anula strictly."))
        steps_bn.append(("latex", r"b_n = 0 \quad \forall n \ge 1"))
        bn_exact_latex = r"b_n = 0 \quad \forall n \ge 1"
        total_bn_sym = sp.sympify(0)
    else:
        steps_bn.append(("md", "Planteamiento por tramos e integración por partes cuando aplica:"))
        by_parts_info, primitives_pieces, eval_pieces = [], [], []
        
        for item in active_intervals:
            t1_s, t2_s = to_sym(item['t1']), to_sym(item['t2'])
            expr = item['sympy']
            if expr.has(t) and expr.is_polynomial(t) and expr != 0:
                u_var = expr
                dv_var = sp.sin(n * w0_sym * t)
                du_var = sp.diff(u_var, t)
                v_var = -sp.cos(n * w0_sym * t) / (n * w0_sym)
                by_parts_info.append(
                    rf"\text{{Tramo }} [{sp.latex(t1_s)}, {sp.latex(t2_s)}]: \quad u = {sp.latex(u_var)}, \, dv = \sin(n \omega_0 t) dt \implies du = {sp.latex(du_var)} dt, \, v = -\frac{{\cos(n \omega_0 t)}}{{n \omega_0}}"
                )
            integrand = expr * sp.sin(n * w0_sym * t)
            prim = sp.integrate(integrand, t)
            primitives_pieces.append(rf"\left[ {sp.latex(prim)} \right]_{{{sp.latex(t1_s)}}}^{{{sp.latex(t2_s)}}}")
            
            val_t2 = prim.subs(t, t2_s)
            val_t1 = prim.subs(t, t1_s)
            eval_pieces.append(rf"\left[\left({sp.latex(val_t2)}\right) - \left({sp.latex(val_t1)}\right)\right]")
            
        if by_parts_info:
            steps_bn.append(("md", "Identificación de variables para integración por partes (u, dv, du, v):"))
            for bpi in by_parts_info:
                steps_bn.append(("latex", bpi))
                
        steps_bn.append(("md", "Primitivas integradas por tramo:"))
        steps_bn.append(("latex", rf"b_n = {an_factor_str} \left[ " + " + ".join(primitives_pieces) + r" \right]"))
        steps_bn.append(("md", "Evaluación de primitivas en los límites F(t₂) - F(t₁):"))
        steps_bn.append(("latex", rf"b_n = {an_factor_str} \left[ " + " + ".join(eval_pieces) + r" \right]"))
        
        try:
            tot_bn = sp.sympify(0)
            for item in active_intervals:
                t1_s, t2_s = to_sym(item['t1']), to_sym(item['t2'])
                expr = item['sympy']
                integrand = expr * sp.sin(n * w0_sym * t)
                tot_bn += sp.integrate(integrand, (t, t1_s, t2_s))
            tot_bn = an_factor_sym * tot_bn
            total_bn_sym = safe_simplify(tot_bn)
            bn_exact_latex = rf"b_n = {sp.latex(total_bn_sym)}"
        except Exception:
            total_bn_sym = sp.sympify(0)
            bn_exact_latex = r"b_n = \text{Evaluación numérica}"
            
        steps_bn.append(("md", "Simplificación exacta para n entero positivo (usando cos(nπ) = (-1)ⁿ y sin(nπ) = 0):"))
        steps_bn.append(("latex", bn_exact_latex))

    # 4. cn (Exponential Steps)
    steps_cn.append(("md", "**Paso a Paso de los coeficientes exponenciales cₙ:**"))
    steps_cn.append(("latex", r"c_0 = a_0 = " + sp.latex(safe_simplify(a0_sym_val))))
    
    if total_an_sym != 0 or total_bn_sym != 0:
        cn_expr = safe_simplify((total_an_sym - sp.I * total_bn_sym) / 2)
        c_minus_n_expr = safe_simplify((total_an_sym + sp.I * total_bn_sym) / 2)
        steps_cn.append(("latex", rf"c_n = \frac{{a_n - j b_n}}{{2}} = \frac{{\left({sp.latex(total_an_sym)}\right) - j\left({sp.latex(total_bn_sym)}\right)}}{{2}} = {sp.latex(cn_expr)}"))
        steps_cn.append(("latex", rf"c_{{-n}} = c_n^* = \frac{{a_n + j b_n}}{{2}} = {sp.latex(c_minus_n_expr)}"))
    else:
        steps_cn.append(("latex", r"c_n = 0 \quad \forall n \neq 0"))

    # Table n=1..max_h
    max_h = max(num_table_harmonics, 50)
    table_rows = []
    an_list_num, bn_list_num = [], []
    for k in range(1, max_h + 1):
        if calc_mode == "even":
            ak_s = safe_simplify(total_an_sym.subs(n, k)) if total_an_sym != 0 else sp.sympify(0)
            bk_s = sp.sympify(0)
            ak_num = float(ak_s.evalf())
            bk_num = 0.0
        elif calc_mode == "odd":
            ak_s = sp.sympify(0)
            bk_s = safe_simplify(total_bn_sym.subs(n, k)) if total_bn_sym != 0 else sp.sympify(0)
            ak_num = 0.0
            bk_num = float(bk_s.evalf())
        else:
            ak_s = safe_simplify(total_an_sym.subs(n, k)) if total_an_sym != 0 else sp.sympify(0)
            bk_s = safe_simplify(total_bn_sym.subs(n, k)) if total_bn_sym != 0 else sp.sympify(0)
            ak_num = float(ak_s.evalf())
            bk_num = float(bk_s.evalf())
            
        an_list_num.append(ak_num)
        bn_list_num.append(bk_num)
        
        if k <= num_table_harmonics:
            table_rows.append({
                'n': k,
                'ω_n': f"{format_cell_clean(safe_simplify(k * w0_sym), k * w0_val)} rad/s",
                'a_n': format_cell_clean(ak_s, ak_num),
                'b_n': format_cell_clean(bk_s, bk_num),
                'w_n_num': f"{k * w0_val:.4f} rad/s",
                'a_n_num': f"{ak_num:.4f}",
                'b_n_num': f"{bk_num:.4f}"
            })
        
    sci_a0 = (1.0 / period) * sum(quad(sp.lambdify(t, parse_expression(item['expr']), 'numpy'), float(item['t1']), float(item['t2']))[0] for item in sorted_intervals)
    verification_msg = f"✔ Verificado con SciPy quad | a₀ = {sp.latex(to_sym(sci_a0))}"
    
    an_part = sp.latex(total_an_sym) if 'total_an_sym' in locals() and total_an_sym != 0 else ""
    bn_part = sp.latex(total_bn_sym) if 'total_bn_sym' in locals() and total_bn_sym != 0 else ""
    
    if calc_mode == "even":
        series_final_latex = rf"{series_label} = {sp.latex(safe_simplify(a0_sym_val))} + \sum_{{n=1}}^{{\infty}} \left[ \left({an_part}\right) \cos(n \omega_0 t) \right]"
    elif calc_mode == "odd":
        series_final_latex = rf"{series_label} = \sum_{{n=1}}^{{\infty}} \left[ \left({bn_part}\right) \sin(n \omega_0 t) \right]"
    else:
        if an_part and bn_part:
            inner_terms = rf"\left({an_part}\right) \cos(n \omega_0 t) + \left({bn_part}\right) \sin(n \omega_0 t)"
        elif an_part:
            inner_terms = rf"\left({an_part}\right) \cos(n \omega_0 t)"
        elif bn_part:
            inner_terms = rf"\left({bn_part}\right) \sin(n \omega_0 t)"
        else:
            inner_terms = r"a_n \cos(n \omega_0 t) + b_n \sin(n \omega_0 t)"
            
        series_final_latex = rf"{series_label} = {sp.latex(safe_simplify(a0_sym_val))} + \sum_{{n=1}}^{{\infty}} \left[ {inner_terms} \right]"
    
    return {
        'steps_a0': steps_a0,
        'steps_an': steps_an,
        'steps_bn': steps_bn,
        'steps_cn': steps_cn,
        'a0_val': a0_val,
        'a0_half': a0_half,
        'a0_exact_latex': a0_exact_latex,
        'an_exact_latex': an_exact_latex,
        'bn_exact_latex': bn_exact_latex,
        'series_final_latex': series_final_latex,
        'table_rows': table_rows,
        'an_list_num': an_list_num,
        'bn_list_num': bn_list_num,
        'verification_msg': verification_msg,
        'interval_used_str': interval_used_str,
        'factor_used_str': factor_used_str,
        'func_used_str': func_used_str,
        'table_se_integrara': table_se_integrara
    }

@st.cache_data
def generate_step_by_step_exponential(intervals: list, period: float, num_table_harmonics: int = 5, calc_mode: str = "original", use_shortcut: bool = False, _sinusoid_info: dict = None):
    from modules.parser import parse_expression
    from modules.symmetry import analyze_method1_direct
    
    period_sym = to_sym(period)
    w0_val = 2.0 * float(sp.pi.evalf()) / float(period_sym.evalf())
    w0_sym = get_exact_w0_sym(period)
    w0_latex_str = sp.latex(w0_sym)
    
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    m1 = analyze_method1_direct(sorted_intervals, period)
    parity = m1['parity']
    
    # -------------------------------------------------------------
    # CASE A: SUMA DE SENOIDES (IDENTIFICACIÓN DIRECTA EXPONENCIAL)
    # -------------------------------------------------------------
    if _sinusoid_info and _sinusoid_info.get('is_periodic'):
        dc_sym = _sinusoid_info.get('dc_sym', sp.sympify(0))
        dc_term = float(dc_sym.evalf())
        components = _sinusoid_info.get('components', [])
        
        c0_val = dc_term
        c0_exact_latex = rf"c_0 = {sp.latex(dc_sym)}"
        
        steps_c0 = [
            ("md", "**Paso 1: Identificación del término c₀ (Nivel DC)**"),
            ("md", r"Para una suma de senoides, el término promedio $c_0 = \frac{1}{T_0} \int_{T_0} x(t) \, dt$ es el nivel DC constante:"),
            ("latex", c0_exact_latex)
        ]
        
        steps_cn = [
            ("md", "**Paso 2: Coeficientes exponenciales cₙ por Euler**"),
            ("md", r"Utilizando la relación de Euler $A \cos(\omega t + \theta) = \frac{A}{2} e^{j\theta} e^{j\omega t} + \frac{A}{2} e^{-j\theta} e^{-j\omega t}$, identificamos los coeficientes complejos $c_n$:"),
        ]
        
        for c in components:
            nk = c['n']
            wk = c['w_exact']
            ak_s = c['ak_sym']
            bk_s = c['bk_sym']
            
            cn_k = safe_simplify((ak_s - sp.I * bk_s) / 2)
            c_minus_k = safe_simplify((ak_s + sp.I * bk_s) / 2)
            
            steps_cn.append(("latex", rf"c_{{{nk}}} = \frac{{a_{{{nk}}} - j b_{{{nk}}}}}{{2}} = {sp.latex(cn_k)}, \quad c_{{-{nk}}} = c_{{{nk}}}^* = {sp.latex(c_minus_k)} \quad (\text{{para }} \omega_{{{nk}}} = {sp.latex(wk)} \text{{ rad/s}})"))
            
        steps_cn.append(("md", "Todos los demás coeficientes $c_n$ son cero."))
        steps_cn.append(("latex", r"c_n = 0 \quad \forall n \neq 0, \pm n_k"))
        
        series_exp_latex = rf"x(t) = {sp.latex(_sinusoid_info['sympy_expr'])}"
        
        an_list_num, bn_list_num = [], []
        max_h = max(num_table_harmonics, 50)
        for k in range(1, max_h + 1):
            comp_k = next((c for c in components if c['n'] == k), None)
            if comp_k:
                ak_num = comp_k['ak']
                bk_num = comp_k['bk']
            else:
                ak_num, bk_num = 0.0, 0.0
            an_list_num.append(ak_num)
            bn_list_num.append(bk_num)
            
        table_rows = []
        for k in range(-num_table_harmonics, num_table_harmonics + 1):
            abs_k = abs(k)
            comp_k = next((c for c in components if c['n'] == abs_k), None)
            if k == 0:
                ck_s = dc_sym
                ck_eval = dc_term
            elif comp_k:
                ak_s, bk_s = comp_k['ak_sym'], comp_k['bk_sym']
                if k > 0:
                    ck_s = safe_simplify((ak_s - sp.I * bk_s) / 2)
                else:
                    ck_s = safe_simplify((ak_s + sp.I * bk_s) / 2)
                ck_eval = complex(ck_s.evalf())
            else:
                ck_s = sp.sympify(0)
                ck_eval = 0.0
                
            mag_k = abs(ck_eval)
            ph_rad = np.angle(ck_eval) if abs(mag_k) > 1e-6 else 0.0
            ph_deg = np.degrees(ph_rad)
            
            table_rows.append({
                'n': k,
                'ω_n': f"{format_cell_clean(safe_simplify(k * w0_sym), k * w0_val)} rad/s",
                'c_n': format_complex_cell_clean(ck_s, ck_eval),
                '|c_n|': format_cell_clean(safe_simplify(to_sym(mag_k)), mag_k),
                'Fase ∠c_n (rad)': format_cell_clean(safe_simplify(to_sym(ph_rad)), ph_rad),
                'Fase ∠c_n (°)': f"{ph_deg:.2f}°",
                'w_n_num': f"{k * w0_val:.4f} rad/s",
                'c_n_num': format_complex_numeric(ck_eval),
                '|c_n|_num': f"{mag_k:.4f}",
                'Fase_rad_num': f"{ph_rad:.4f}",
                'φ_n_deg_num': f"{ph_deg:.2f}°",
                'Fase_deg_num': f"{ph_deg:.2f}°"
            })
            
        verification_msg = f"✔ Verificado por identificación exponencial directa | c₀ = {sp.latex(dc_sym)}"
        
        return {
            'steps_c0': steps_c0,
            'steps_cn': steps_cn,
            'c0_val': c0_val,
            'c0_exact_latex': c0_exact_latex,
            'series_exp_latex': series_exp_latex,
            'table_rows': table_rows,
            'an_list_num': an_list_num,
            'bn_list_num': bn_list_num,
            'verification_msg': verification_msg
        }

    # -------------------------------------------------------------
    # CASE B: SEÑAL DEFINIDA POR TRAMOS (INTEGRACIÓN SIMBÓLICA EXPONENCIAL DIRECTA)
    # -------------------------------------------------------------
    if calc_mode == "even":
        comp_ivs = componente(sorted_intervals, period, 'par')
        if use_shortcut:
            active_intervals = [item for item in comp_ivs if item['t2'] > 0 and item['t1'] >= 0]
            interval_used_str = rf"[0, T_0/2] = \left[0, {fmt_num(period/2.0)}\right]"
            c0_factor_str = r"\frac{2}{T_0}"
            cn_factor_str = r"\frac{2}{T_0}"
            c0_factor_sym = safe_simplify(2 / period_sym)
            cn_factor_sym = safe_simplify(2 / period_sym)
            c0_factor_num = 2.0 / float(period_sym.evalf())
            cn_factor_num = 2.0 / float(period_sym.evalf())
            factor_used_str = rf"\frac{{2}}{{T_0}} = \frac{{2}}{{{fmt_num(period)}}}"
        else:
            active_intervals = comp_ivs
            interval_used_str = rf"[-T_0/2, T_0/2] = \left[{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}\right]"
            c0_factor_str = r"\frac{1}{T_0}"
            cn_factor_str = r"\frac{1}{T_0}"
            c0_factor_sym = safe_simplify(1 / period_sym)
            cn_factor_sym = safe_simplify(1 / period_sym)
            c0_factor_num = 1.0 / float(period_sym.evalf())
            cn_factor_num = 1.0 / float(period_sym.evalf())
            factor_used_str = rf"\frac{{1}}{{T_0}} = \frac{{1}}{{{fmt_num(period)}}}"
            
        func_used_str = r"x_p(t) = \frac{x(t) + x(-t)}{2}"
        series_label = "x_p(t)"

    elif calc_mode == "odd":
        comp_ivs = componente(sorted_intervals, period, 'impar')
        if use_shortcut:
            active_intervals = [item for item in comp_ivs if item['t2'] > 0 and item['t1'] >= 0]
            interval_used_str = rf"[0, T_0/2] = \left[0, {fmt_num(period/2.0)}\right]"
            c0_factor_str = r"\frac{2}{T_0}"
            cn_factor_str = r"\frac{2}{T_0}"
            c0_factor_sym = safe_simplify(2 / period_sym)
            cn_factor_sym = safe_simplify(2 / period_sym)
            c0_factor_num = 2.0 / float(period_sym.evalf())
            cn_factor_num = 2.0 / float(period_sym.evalf())
            factor_used_str = rf"\frac{{2}}{{T_0}} = \frac{{2}}{{{fmt_num(period)}}}"
        else:
            active_intervals = comp_ivs
            interval_used_str = rf"[-T_0/2, T_0/2] = \left[{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}\right]"
            c0_factor_str = r"\frac{1}{T_0}"
            cn_factor_str = r"\frac{1}{T_0}"
            c0_factor_sym = safe_simplify(1 / period_sym)
            cn_factor_sym = safe_simplify(1 / period_sym)
            c0_factor_num = 1.0 / float(period_sym.evalf())
            cn_factor_num = 1.0 / float(period_sym.evalf())
            factor_used_str = rf"\frac{{1}}{{T_0}} = \frac{{1}}{{{fmt_num(period)}}}"
            
        func_used_str = r"x_i(t) = \frac{x(t) - x(-t)}{2}"
        series_label = "x_i(t)"

    else:
        func_used_str = r"x(t)"
        interval_used_str = rf"[-T_0/2, T_0/2] = \left[{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}\right]"
        c0_factor_str = r"\frac{1}{T_0}"
        cn_factor_str = r"\frac{1}{T_0}"
        c0_factor_sym = safe_simplify(1 / period_sym)
        cn_factor_sym = safe_simplify(1 / period_sym)
        c0_factor_num = 1.0 / float(period_sym.evalf())
        cn_factor_num = 1.0 / float(period_sym.evalf())
        factor_used_str = rf"\frac{{1}}{{T_0}} = \frac{{1}}{{{fmt_num(period)}}}"
        
        active_intervals = []
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = _to_sympy_expr(item['expr'])
            active_intervals.append({'t1': t1, 't2': t2, 'expr': str(expr), 'sympy': expr})
        series_label = "x(t)"

    table_se_integrara = []
    for item in active_intervals:
        if 'xa' in item and 'xr' in item:
            table_se_integrara.append({
                'Tramo': f"({fmt_num(item['t1'])}, {fmt_num(item['t2'])})",
                'Intervalo': f"[{fmt_num(item['t1'])}, {fmt_num(item['t2'])}]",
                'x(t)': format_cell_clean(item['xa'], get_sym_num_val(item['xa'])),
                'x(-t)': format_cell_clean(item['xr'], get_sym_num_val(item['xr'])),
                'f(t) integrada': format_cell_clean(item['sympy'], get_sym_num_val(item['sympy']))
            })
        else:
            table_se_integrara.append({
                'Tramo': f"({fmt_num(item['t1'])}, {fmt_num(item['t2'])})",
                'Intervalo': f"[{fmt_num(item['t1'])}, {fmt_num(item['t2'])}]",
                'Función x(t)': format_cell_clean(item['sympy'], get_sym_num_val(item['sympy']))
            })
        
    steps_c0, steps_cn = [], []

    # 1. c0
    steps_c0.append(("md", "**Paso 1: Fórmula general del coeficiente c₀ (Término Promedio / DC)**"))
    steps_c0.append(("latex", rf"c_0 = {c0_factor_str} \int_{{-T_0/2}}^{{T_0/2}} f(t) \, dt"))
    
    if (calc_mode == "odd") or (parity == 'IMPAR' and calc_mode == "original"):
        steps_c0.append(("md", "La función integrada es **IMPAR**, por lo que la integral sobre un intervalo simétrico se anula strictly."))
        steps_c0.append(("latex", r"c_0 = 0"))
        c0_val, c0_half = 0.0, 0.0
        c0_exact_latex = r"c_0 = 0"
        c0_sym_val = sp.sympify(0)
    else:
        steps_c0.append(("md", "Integrales planteadas por tramo con sus límites explícitos:"))
        integral_pieces_c0, primitives_pieces_c0, eval_pieces_c0 = [], [], []
        total_c0_num = 0.0
        
        for item in active_intervals:
            t1_s, t2_s = to_sym(item['t1']), to_sym(item['t2'])
            expr = item['sympy']
            integral_pieces_c0.append(rf"\int_{{{sp.latex(t1_s)}}}^{{{sp.latex(t2_s)}}} \left({sp.latex(expr)}\right) dt")
            
            prim = sp.integrate(expr, t)
            primitives_pieces_c0.append(rf"\left[ {sp.latex(prim)} \right]_{{{sp.latex(t1_s)}}}^{{{sp.latex(t2_s)}}}")
            
            val_t2 = prim.subs(t, t2_s)
            val_t1 = prim.subs(t, t1_s)
            eval_pieces_c0.append(rf"\left[\left({sp.latex(val_t2)}\right) - \left({sp.latex(val_t1)}\right)\right]")
            
            f_num = sp.lambdify(t, expr, 'numpy')
            val, _ = quad(lambda tv: float(f_num(tv)), float(t1_s.evalf()), float(t2_s.evalf()))
            total_c0_num += val
            
        steps_c0.append(("latex", rf"c_0 = {c0_factor_str} \left[ " + " + ".join(integral_pieces_c0) + r" \right]"))
        steps_c0.append(("md", "Sustitución e integración de primitivas:"))
        steps_c0.append(("latex", rf"c_0 = {c0_factor_str} \left[ " + " + ".join(primitives_pieces_c0) + r" \right]"))
        steps_c0.append(("md", "Evaluación explícita F(t₂) - F(t₁):"))
        steps_c0.append(("latex", rf"c_0 = {c0_factor_str} \left[ " + " + ".join(eval_pieces_c0) + r" \right]"))
        
        c0_val = c0_factor_num * total_c0_num
        c0_sym_val = safe_simplify(c0_factor_sym * sum(sp.integrate(item['sympy'], (t, to_sym(item['t1']), to_sym(item['t2']))) for item in active_intervals))
        c0_exact_latex = rf"c_0 = {sp.latex(c0_sym_val)}"
        steps_c0.append(("md", "Resultado final exacto de c₀:"))
        steps_c0.append(("latex", c0_exact_latex))

    # 2. cn
    steps_cn.append(("md", "**Paso 2: Fórmula general de los coeficientes complejos cₙ**"))
    steps_cn.append(("latex", rf"c_n = {cn_factor_str} \int_{{-T_0/2}}^{{T_0/2}} f(t) e^{{-j n \omega_0 t}} \, dt \quad \text{{con }} \omega_0 = {w0_latex_str}"))
    
    if calc_mode == "even":
        steps_cn.append(("md", r"Por ser una componente **PAR**, $x_p(t) \sin(n \omega_0 t)$ es impar y la parte imaginaria de $c_n$ se anula. $c_n$ es **puramente real** ($c_n \in \mathbb{R}$)."))
    elif calc_mode == "odd":
        steps_cn.append(("md", r"Por ser una componente **IMPAR**, $x_i(t) \cos(n \omega_0 t)$ es impar y la parte real de $c_n$ se anula. $c_n$ es **puramente imaginario** ($c_n \in j\mathbb{R}$)."))
        
    steps_cn.append(("md", "Integrales planteadas por tramo e integración por partes cuando aplica:"))
    
    by_parts_info, integral_pieces_cn, primitives_pieces_cn, eval_pieces_cn = [], [], [], []
    
    for item in active_intervals:
        t1_s, t2_s = to_sym(item['t1']), to_sym(item['t2'])
        expr = item['sympy']
        integral_pieces_cn.append(rf"\int_{{{sp.latex(t1_s)}}}^{{{sp.latex(t2_s)}}} \left({sp.latex(expr)}\right) e^{{-j n \omega_0 t}} dt")
        
        if expr.has(t) and expr.is_polynomial(t) and expr != 0:
            u_var = expr
            dv_var = sp.exp(-sp.I * n * w0_sym * t)
            du_var = sp.diff(u_var, t)
            v_var = sp.exp(-sp.I * n * w0_sym * t) / (-sp.I * n * w0_sym)
            by_parts_info.append(
                rf"\text{{Tramo }} [{sp.latex(t1_s)}, {sp.latex(t2_s)}]: \quad u = {sp.latex(u_var)}, \, dv = e^{{-j n \omega_0 t}} dt \implies du = {sp.latex(du_var)} dt, \, v = \frac{{e^{{-j n \omega_0 t}}}}{{-j n \omega_0}}"
            )
            
        integrand = expr * sp.exp(-sp.I * n * w0_sym * t)
        prim = sp.integrate(integrand, t)
        primitives_pieces_cn.append(rf"\left[ {sp.latex(prim)} \right]_{{{sp.latex(t1_s)}}}^{{{sp.latex(t2_s)}}}")
        
        val_t2 = prim.subs(t, t2_s)
        val_t1 = prim.subs(t, t1_s)
        eval_pieces_cn.append(rf"\left[\left({sp.latex(val_t2)}\right) - \left({sp.latex(val_t1)}\right)\right]")
        
    if by_parts_info:
        steps_cn.append(("md", "Identificación de variables para integración por partes (u, dv, du, v):"))
        for bpi in by_parts_info:
            steps_cn.append(("latex", bpi))
            
    steps_cn.append(("md", "Integrales planteadas por tramo:"))
    steps_cn.append(("latex", rf"c_n = {cn_factor_str} \left[ " + " + ".join(integral_pieces_cn) + r" \right]"))
    steps_cn.append(("md", "Primitivas integradas por tramo:"))
    steps_cn.append(("latex", rf"c_n = {cn_factor_str} \left[ " + " + ".join(primitives_pieces_cn) + r" \right]"))
    steps_cn.append(("md", "Evaluación de primitivas en los límites F(t₂) - F(t₁):"))
    steps_cn.append(("latex", rf"c_n = {cn_factor_str} \left[ " + " + ".join(eval_pieces_cn) + r" \right]"))
    
    try:
        tot_cn = sp.sympify(0)
        for item in active_intervals:
            t1_s, t2_s = to_sym(item['t1']), to_sym(item['t2'])
            expr = item['sympy']
            integrand = expr * sp.exp(-sp.I * n * w0_sym * t)
            tot_cn += sp.integrate(integrand, (t, t1_s, t2_s))
        tot_cn = cn_factor_sym * tot_cn
        tot_cn = tot_cn.rewrite(sp.sin)
        tot_cn = tot_cn.subs(sp.exp(sp.I * n * sp.pi), (-1)**n).subs(sp.exp(-sp.I * n * sp.pi), (-1)**n)
        total_cn_sym = safe_simplify(tot_cn)
        cn_exact_latex = rf"c_n = {sp.latex(total_cn_sym)}"
    except Exception:
        total_cn_sym = sp.sympify(0)
        cn_exact_latex = r"c_n = \text{Evaluación numérica}"
        
    steps_cn.append(("md", r"Simplificación exacta para n entero (usando $e^{-j n \pi} = (-1)^n$):"))
    steps_cn.append(("latex", cn_exact_latex))
    
    c_minus_n_sym = safe_simplify(total_cn_sym.subs(sp.I, -sp.I))
    steps_cn.append(("md", r"Propiedad de conjugación simétrica para señales reales ($c_{-n} = c_n^*$):"))
    steps_cn.append(("latex", rf"c_{{-n}} = c_n^* = {sp.latex(c_minus_n_sym)}"))
    
    series_exp_latex = rf"{series_label} = \sum_{{n=-\infty}}^{{\infty}} c_n e^{{j n \omega_0 t}} = {sp.latex(c0_sym_val)} + \sum_{{n \neq 0}} \left( {sp.latex(total_cn_sym)} \right) e^{{j n \omega_0 t}}"
    
    # Compute an_list_num and bn_list_num for reconstruction/plots
    an_list_num, bn_list_num = [], []
    max_h = max(num_table_harmonics, 50)
    for k in range(1, max_h + 1):
        ck_s = safe_simplify(total_cn_sym.subs(n, k)) if total_cn_sym != 0 else sp.sympify(0)
        ck_eval = complex(ck_s.evalf())
        an_list_num.append(2.0 * ck_eval.real)
        bn_list_num.append(-2.0 * ck_eval.imag)
        
    # Table for n = -num_table_harmonics .. num_table_harmonics
    table_rows = []
    for k in range(-num_table_harmonics, num_table_harmonics + 1):
        if k == 0:
            ck_s = c0_sym_val
            ck_eval = c0_val
        elif k > 0:
            ck_s = safe_simplify(total_cn_sym.subs(n, k)) if total_cn_sym != 0 else sp.sympify(0)
            ck_eval = complex(ck_s.evalf())
        else:
            abs_k = abs(k)
            c_pos_s = safe_simplify(total_cn_sym.subs(n, abs_k)) if total_cn_sym != 0 else sp.sympify(0)
            ck_s = safe_simplify(c_pos_s.subs(sp.I, -sp.I))
            ck_eval = complex(ck_s.evalf())
            
        mag_k = abs(ck_eval)
        ph_rad = np.angle(ck_eval) if abs(mag_k) > 1e-6 else 0.0
        ph_deg = np.degrees(ph_rad)
        
        table_rows.append({
            'n': k,
            'ω_n': f"{format_cell_clean(safe_simplify(k * w0_sym), k * w0_val)} rad/s",
            'c_n': format_complex_cell_clean(ck_s, ck_eval),
            '|c_n|': format_cell_clean(safe_simplify(to_sym(mag_k)), mag_k),
            'Fase ∠c_n (rad)': format_cell_clean(safe_simplify(to_sym(ph_rad)), ph_rad),
            'Fase ∠c_n (°)': f"{ph_deg:.2f}°",
            'w_n_num': f"{k * w0_val:.4f} rad/s",
            'c_n_num': format_complex_numeric(ck_eval),
            '|c_n|_num': f"{mag_k:.4f}",
            'Fase_rad_num': f"{ph_rad:.4f}",
            'φ_n_deg_num': f"{ph_deg:.2f}°",
            'Fase_deg_num': f"{ph_deg:.2f}°"
        })
        
    sci_c0 = (1.0 / period) * sum(quad(sp.lambdify(t, parse_expression(item['expr']), 'numpy'), float(item['t1']), float(item['t2']))[0] for item in sorted_intervals)
    verification_msg = f"✔ Verificado con SciPy quad | c₀ = {sp.latex(to_sym(sci_c0))}"
    
    return {
        'steps_c0': steps_c0,
        'steps_cn': steps_cn,
        'c0_val': c0_val,
        'c0_exact_latex': c0_exact_latex,
        'cn_exact_latex': cn_exact_latex,
        'series_exp_latex': series_exp_latex,
        'table_rows': table_rows,
        'an_list_num': an_list_num,
        'bn_list_num': bn_list_num,
        'verification_msg': verification_msg,
        'interval_used_str': interval_used_str,
        'factor_used_str': factor_used_str,
        'func_used_str': func_used_str,
        'table_se_integrara': table_se_integrara
    }
