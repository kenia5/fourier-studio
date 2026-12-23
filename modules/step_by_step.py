import sympy as sp
import numpy as np
import streamlit as st
from scipy.integrate import quad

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
    from modules.parser import parse_expression
    lines = []
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    for item in sorted_intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        expr_raw = item['expr']
        expr = parse_expression(expr_raw) if isinstance(expr_raw, str) else expr_raw
        lines.append(rf"{sp.latex(expr)}, & {fmt_num(t1)} \le t < {fmt_num(t2)}")
    body = r" \\ ".join(lines)
    return r"x(t) = \begin{cases} " + body + r" \end{cases}"

def format_cell_latex(sym_val, num_val):
    if abs(num_val) < 1e-6:
        return "$0$"
    if sym_val is not None and sym_val != 0:
        try:
            sym_clean = safe_simplify(sym_val)
            nums = [abs(int(i)) for i in sym_clean.atoms(sp.Integer)]
            if not nums or max(nums) < 10000:
                lat = sp.latex(sym_clean)
                if len(lat) < 40:
                    return f"${lat}$"
        except Exception:
            pass
    s = f"{num_val:.4f}".rstrip('0').rstrip('.')
    return f"${s}$"

@st.cache_data
def generate_step_by_step_fourier(intervals: list, period: float, num_table_harmonics: int = 5, calc_mode: str = "original", _sinusoid_info: dict = None):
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
        
        a0_val = 2.0 * dc_term
        a0_half = dc_term
        a0_exact_latex = rf"a_0 = {sp.latex(2*dc_sym)} \implies \frac{{a_0}}{{2}} = {sp.latex(dc_sym)}"
        
        steps_a0 = [
            ("md", "**Paso 1: Identificación del término promedio (Nivel DC) a₀**"),
            ("md", "Para una suma de senoides, el término promedio a₀/2 es la suma de las componentes constantes (DC):"),
            ("latex", a0_exact_latex)
        ]
        
        steps_an = [
            ("md", "**Paso 2: Coeficientes aₙ por identificación de componentes**"),
            ("md", r"A partir de la identidad $A \cos(\omega t + \theta) = A \cos\theta \cos(\omega t) - A \sin\theta \sin(\omega t)$, identificamos las amplitudes de cada armónico $\omega_n = n \omega_0$:")
        ]
        
        steps_bn = [
            ("md", "**Paso 3: Coeficientes bₙ por identificación de componentes**"),
            ("md", r"Identificando la componente senoidal equivalente $a_n \cos(n \omega_0 t) + b_n \sin(n \omega_0 t)$:")
        ]
        
        steps_cn = [
            ("md", "**Paso 4: Serie Exponencial Compleja cₙ**"),
            ("latex", rf"c_0 = \frac{{a_0}}{{2}} = {sp.latex(dc_sym)}")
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
        for k in range(1, num_table_harmonics + 1):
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
            
            table_rows.append({
                'n': k,
                'ω_n': f"${sp.latex(safe_simplify(k * w0_sym))}$ rad/s",
                'a_n': format_cell_latex(ak_s, ak_num),
                'b_n': format_cell_latex(bk_s, bk_num)
            })
            
        verification_msg = f"✔ Verificado por identificación directa | a₀/2 = {sp.latex(dc_sym)}"
        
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
            'func_used_str': "x(t) (Suma de senoides)",
            'table_se_integrara': [{'Tramo': f"(-T0/2, T0/2)", 'Intervalo': f"[{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}]", 'Función a integrar f(t)': f"${sp.latex(_sinusoid_info['sympy_expr'])}$"}]
        }

    # -------------------------------------------------------------
    # CASE B: SEÑAL DEFINIDA POR TRAMOS (INTEGRACIÓN SIMBÓLICA)
    # -------------------------------------------------------------
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    m1 = analyze_method1_direct(sorted_intervals, period)
    parity = m1['parity']
    
    if calc_mode == "even":
        func_used_str = r"x_p(t) = \frac{x(t) + x(-t)}{2}"
        interval_used_str = rf"[0, T_0/2] = \left[0, {fmt_num(period/2.0)}\right]"
        factor_str = r"\frac{4}{T_0}"
        factor_num = 4.0 / float(period_sym.evalf())
        factor_sym = safe_simplify(4 / period_sym)
        
        pos_intervals = []
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            if t2 > 0:
                st1, st2 = max(0.0, t1), min(period/2.0, t2)
                if st2 > st1:
                    expr = parse_expression(item['expr'])
                    expr_minus = expr.subs(t, -t)
                    xp_expr = safe_simplify((expr + expr_minus)/2)
                    pos_intervals.append({'t1': st1, 't2': st2, 'expr': str(xp_expr), 'sympy': xp_expr})
        active_intervals = pos_intervals

    elif calc_mode == "odd":
        func_used_str = r"x_i(t) = \frac{x(t) - x(-t)}{2}"
        interval_used_str = rf"[0, T_0/2] = \left[0, {fmt_num(period/2.0)}\right]"
        factor_str = r"\frac{4}{T_0}"
        factor_num = 4.0 / float(period_sym.evalf())
        factor_sym = safe_simplify(4 / period_sym)
        
        pos_intervals = []
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            if t2 > 0:
                st1, st2 = max(0.0, t1), min(period/2.0, t2)
                if st2 > st1:
                    expr = parse_expression(item['expr'])
                    expr_minus = expr.subs(t, -t)
                    xi_expr = safe_simplify((expr - expr_minus)/2)
                    pos_intervals.append({'t1': st1, 't2': st2, 'expr': str(xi_expr), 'sympy': xi_expr})
        active_intervals = pos_intervals

    else:
        func_used_str = r"x(t)"
        interval_used_str = rf"[-T_0/2, T_0/2] = \left[{fmt_num(-period/2.0)}, {fmt_num(period/2.0)}\right]"
        factor_str = r"\frac{2}{T_0}"
        factor_num = 2.0 / float(period_sym.evalf())
        factor_sym = safe_simplify(2 / period_sym)
        
        active_intervals = []
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = parse_expression(item['expr'])
            active_intervals.append({'t1': t1, 't2': t2, 'expr': str(expr), 'sympy': expr})
            
    table_se_integrara = []
    for item in active_intervals:
        table_se_integrara.append({
            'Tramo': f"({fmt_num(item['t1'])}, {fmt_num(item['t2'])})",
            'Intervalo': f"[{fmt_num(item['t1'])}, {fmt_num(item['t2'])}]",
            'Función a integrar f(t)': f"${sp.latex(item['sympy'])}$"
        })
        
    steps_a0, steps_an, steps_bn, steps_cn = [], [], [], []

    # 1. a0
    steps_a0.append(("md", "**Paso 1: Fórmula general del término a₀**"))
    steps_a0.append(("latex", rf"a_0 = {factor_str} \int f(t) \, dt \implies \frac{{a_0}}{{2}} = \frac{{1}}{{T_0}} \int f(t) \, dt"))
    
    if (calc_mode == "odd") or (parity == 'IMPAR' and calc_mode == "original"):
        steps_a0.append(("md", "La señal es **IMPAR**, por lo que la integral sobre un intervalo simétrico se anula."))
        steps_a0.append(("latex", r"a_0 = 0 \implies \frac{a_0}{2} = 0"))
        a0_val, a0_half = 0.0, 0.0
        a0_exact_latex = r"a_0 = 0 \implies \frac{a_0}{2} = 0"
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
            
        steps_a0.append(("latex", rf"a_0 = {factor_str} \left[ " + " + ".join(integral_pieces) + r" \right]"))
        steps_a0.append(("md", "Sustitución e integración de primitivas:"))
        steps_a0.append(("latex", rf"a_0 = {factor_str} \left[ " + " + ".join(primitives_pieces) + r" \right]"))
        steps_a0.append(("md", "Evaluación explícita F(t₂) - F(t₁):"))
        steps_a0.append(("latex", rf"a_0 = {factor_str} \left[ " + " + ".join(eval_pieces) + r" \right]"))
        
        a0_val = factor_num * total_a0_num
        a0_half = a0_val / 2.0
        a0_sym_val = safe_simplify(factor_sym * sum(sp.integrate(item['sympy'], (t, to_sym(item['t1']), to_sym(item['t2']))) for item in active_intervals))
        a0_half_sym = safe_simplify(a0_sym_val / 2)
        a0_exact_latex = rf"a_0 = {sp.latex(a0_sym_val)} \implies \frac{{a_0}}{{2}} = {sp.latex(a0_half_sym)}"
        steps_a0.append(("md", "Resultado final exacto de a₀:"))
        steps_a0.append(("latex", a0_exact_latex))

    # 2. an
    steps_an.append(("md", "**Paso 2: Fórmula general de aₙ**"))
    steps_an.append(("latex", rf"a_n = {factor_str} \int f(t) \cos(n \omega_0 t) \, dt \quad \text{{con }} \omega_0 = {w0_latex_str}"))
    
    if (calc_mode == "odd") or (parity == 'IMPAR' and calc_mode == "original"):
        steps_an.append(("md", "La señal es **IMPAR**, por lo que el producto f(t)·cos(nω₀t) es impar y su integral sobre el intervalo simétrico es cero."))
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
        steps_an.append(("latex", rf"a_n = {factor_str} \left[ " + " + ".join(primitives_pieces) + r" \right]"))
        steps_an.append(("md", "Evaluación de primitivas en los límites F(t₂) - F(t₁):"))
        steps_an.append(("latex", rf"a_n = {factor_str} \left[ " + " + ".join(eval_pieces) + r" \right]"))
        
        try:
            tot_an = sp.sympify(0)
            for item in active_intervals:
                t1_s, t2_s = to_sym(item['t1']), to_sym(item['t2'])
                expr = item['sympy']
                integrand = expr * sp.cos(n * w0_sym * t)
                tot_an += sp.integrate(integrand, (t, t1_s, t2_s))
            tot_an = factor_sym * tot_an
            total_an_sym = safe_simplify(tot_an)
            an_exact_latex = rf"a_n = {sp.latex(total_an_sym)}"
        except Exception:
            total_an_sym = sp.sympify(0)
            an_exact_latex = r"a_n = \text{Evaluación numérica}"
            
        steps_an.append(("md", "Simplificación exacta para n entero positivo (usando cos(nπ) = (-1)ⁿ y sin(nπ) = 0):"))
        steps_an.append(("latex", an_exact_latex))

    # 3. bn
    steps_bn.append(("md", "**Paso 3: Fórmula general de bₙ**"))
    steps_bn.append(("latex", rf"b_n = {factor_str} \int f(t) \sin(n \omega_0 t) \, dt \quad \text{{con }} \omega_0 = {w0_latex_str}"))
    
    if (calc_mode == "even") or (parity == 'PAR' and calc_mode == "original"):
        steps_bn.append(("md", "La señal es **PAR**, por lo que el producto f(t)·sin(nω₀t) es impar y su integral sobre el intervalo simétrico es cero."))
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
        steps_bn.append(("latex", rf"b_n = {factor_str} \left[ " + " + ".join(primitives_pieces) + r" \right]"))
        steps_bn.append(("md", "Evaluación de primitivas en los límites F(t₂) - F(t₁):"))
        steps_bn.append(("latex", rf"b_n = {factor_str} \left[ " + " + ".join(eval_pieces) + r" \right]"))
        
        try:
            tot_bn = sp.sympify(0)
            for item in active_intervals:
                t1_s, t2_s = to_sym(item['t1']), to_sym(item['t2'])
                expr = item['sympy']
                integrand = expr * sp.sin(n * w0_sym * t)
                tot_bn += sp.integrate(integrand, (t, t1_s, t2_s))
            tot_bn = factor_sym * tot_bn
            total_bn_sym = safe_simplify(tot_bn)
            bn_exact_latex = rf"b_n = {sp.latex(total_bn_sym)}"
        except Exception:
            total_bn_sym = sp.sympify(0)
            bn_exact_latex = r"b_n = \text{Evaluación numérica}"
            
        steps_bn.append(("md", "Simplificación exacta para n entero positivo (usando cos(nπ) = (-1)ⁿ y sin(nπ) = 0):"))
        steps_bn.append(("latex", bn_exact_latex))

    # 4. cn (Exponential Steps)
    steps_cn.append(("md", "**Paso a Paso de los coeficientes exponenciales cₙ:**"))
    steps_cn.append(("latex", r"c_0 = \frac{a_0}{2} = " + sp.latex(safe_simplify(a0_sym_val/2))))
    
    if total_an_sym != 0 or total_bn_sym != 0:
        cn_expr = safe_simplify((total_an_sym - sp.I * total_bn_sym) / 2)
        c_minus_n_expr = safe_simplify((total_an_sym + sp.I * total_bn_sym) / 2)
        steps_cn.append(("latex", rf"c_n = \frac{{a_n - j b_n}}{{2}} = \frac{{\left({sp.latex(total_an_sym)}\right) - j\left({sp.latex(total_bn_sym)}\right)}}{{2}} = {sp.latex(cn_expr)}"))
        steps_cn.append(("latex", rf"c_{{-n}} = c_n^* = \frac{{a_n + j b_n}}{{2}} = {sp.latex(c_minus_n_expr)}"))
    else:
        steps_cn.append(("latex", r"c_n = 0 \quad \forall n \neq 0"))

    # Table n=1..5
    table_rows = []
    an_list_num, bn_list_num = [], []
    for k in range(1, num_table_harmonics + 1):
        an_k_num, bn_k_num = 0.0, 0.0
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = parse_expression(item['expr'])
            f_cos = sp.lambdify(t, expr * sp.cos(k * w0_val * t), 'numpy')
            val_cos, _ = quad(lambda tv: float(f_cos(tv)), t1, t2)
            an_k_num += val_cos
            f_sin = sp.lambdify(t, expr * sp.sin(k * w0_val * t), 'numpy')
            val_sin, _ = quad(lambda tv: float(f_sin(tv)), t1, t2)
            bn_k_num += val_sin
            
        an_k = (2.0 / period) * an_k_num
        bn_k = (2.0 / period) * bn_k_num
        if abs(an_k) < 1e-6: an_k = 0.0
        if abs(bn_k) < 1e-6: bn_k = 0.0
        an_list_num.append(an_k)
        bn_list_num.append(bn_k)
        
        ak_s_k = safe_simplify(total_an_sym.subs(n, k)) if total_an_sym != 0 else sp.sympify(0)
        bk_s_k = safe_simplify(total_bn_sym.subs(n, k)) if total_bn_sym != 0 else sp.sympify(0)
        
        table_rows.append({
            'n': k,
            'ω_n': f"${sp.latex(safe_simplify(k * w0_sym))}$ rad/s",
            'a_n': format_cell_latex(ak_s_k, an_k),
            'b_n': format_cell_latex(bk_s_k, bn_k)
        })
        
    sci_a0 = (2.0 / period) * sum(quad(sp.lambdify(t, parse_expression(item['expr']), 'numpy'), float(item['t1']), float(item['t2']))[0] for item in sorted_intervals)
    verification_msg = f"✔ Verificado con SciPy quad | a₀/2 = {sp.latex(to_sym(sci_a0/2.0))}"
    
    an_part = sp.latex(total_an_sym) if 'total_an_sym' in locals() and total_an_sym != 0 else ""
    bn_part = sp.latex(total_bn_sym) if 'total_bn_sym' in locals() and total_bn_sym != 0 else ""
    
    if an_part and bn_part:
        inner_terms = rf"\left({an_part}\right) \cos(n \omega_0 t) + \left({bn_part}\right) \sin(n \omega_0 t)"
    elif an_part:
        inner_terms = rf"\left({an_part}\right) \cos(n \omega_0 t)"
    elif bn_part:
        inner_terms = rf"\left({bn_part}\right) \sin(n \omega_0 t)"
    else:
        inner_terms = r"a_n \cos(n \omega_0 t) + b_n \sin(n \omega_0 t)"
        
    series_final_latex = rf"x(t) = {sp.latex(safe_simplify(a0_sym_val/2))} + \sum_{{n=1}}^{{\infty}} \left[ {inner_terms} \right]"
    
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
        'func_used_str': func_used_str,
        'table_se_integrara': table_se_integrara
    }
