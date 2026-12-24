import sympy as sp
from modules.formato import fmt_ltx

t = sp.Symbol('t', real=True)

def safe_simplify(expr):
    if expr is None:
        return None
    try:
        return sp.simplify(expr)
    except Exception:
        return expr

def analyze_method1_direct(intervals: list, period: float):
    from modules.parser import parse_expression
    table_rows = []
    is_even_all = True
    is_odd_all = True
    
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    
    for item in sorted_intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        expr_raw = item['expr']
        expr = parse_expression(expr_raw) if isinstance(expr_raw, str) else expr_raw
        
        ref_t1, ref_t2 = -t2, -t1
        
        matching_expr_in_ref = None
        for ref_item in sorted_intervals:
            rt1, rt2 = float(ref_item['t1']), float(ref_item['t2'])
            if max(ref_t1, rt1) < min(ref_t2, rt2):
                matching_expr_raw = ref_item['expr']
                matching_expr_in_ref = parse_expression(matching_expr_raw) if isinstance(matching_expr_raw, str) else matching_expr_raw
                break
                
        if matching_expr_in_ref is None:
            ref_expr_minus_t = safe_simplify(expr.subs(t, -t))
            is_even = False
            is_odd = False
        else:
            ref_expr_minus_t = safe_simplify(matching_expr_in_ref.subs(t, -t))
            diff_even = safe_simplify(expr - ref_expr_minus_t)
            diff_odd = safe_simplify(expr + ref_expr_minus_t)
            is_even = (diff_even == 0)
            is_odd = (diff_odd == 0)
            
        if not is_even: is_even_all = False
        if not is_odd: is_odd_all = False
            
        table_rows.append({
            r"\text{Tramo } (t_1, t_2)": rf"({fmt_ltx(t1)}, {fmt_ltx(t2)})",
            r"x(t)": fmt_ltx(expr),
            r"\text{Tramo reflejado } (-t_2, -t_1)": rf"({fmt_ltx(ref_t1)}, {fmt_ltx(ref_t2)})",
            r"x(-t)": fmt_ltx(ref_expr_minus_t),
            r"\text{¿Par?}": r"\text{✓ Sí}" if is_even else r"\text{✗ No}",
            r"\text{¿Impar?}": r"\text{✓ Sí}" if is_odd else r"\text{✗ No}"
        })
        
    if is_even_all and not is_odd_all:
        parity = 'PAR'
        latex_summary = r"x(-t) = x(t) \implies \mathbf{Se\tilde{n}al\ Par}"
    elif is_odd_all and not is_even_all:
        parity = 'IMPAR'
        latex_summary = r"x(-t) = -x(t) \implies \mathbf{Se\tilde{n}al\ Impar}"
    elif is_even_all and is_odd_all:
        parity = 'PAR'
        latex_summary = r"x(t) \equiv 0 \implies \mathbf{Par\ e\ Impar\ (Nula)}"
    else:
        parity = 'NINGUNA'
        latex_summary = r"x(-t) \neq x(t) \quad \text{y} \quad x(-t) \neq -x(t) \implies \mathbf{Ni\ Par\ ni\ Impar}"
        
    return {
        'rows': table_rows,
        'parity': parity,
        'latex_summary': latex_summary
    }

def analyze_method2_components(intervals: list, period: float):
    from modules.parser import parse_expression
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    components_rows = []
    
    xp_zero_all = True
    xi_zero_all = True
    
    for item in sorted_intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        expr_raw = item['expr']
        expr = parse_expression(expr_raw) if isinstance(expr_raw, str) else expr_raw
        
        ref_t1, ref_t2 = -t2, -t1
        matching_expr = None
        for ref_item in sorted_intervals:
            rt1, rt2 = float(ref_item['t1']), float(ref_item['t2'])
            if max(ref_t1, rt1) < min(ref_t2, rt2):
                m_raw = ref_item['expr']
                matching_expr = parse_expression(m_raw) if isinstance(m_raw, str) else m_raw
                break
                
        if matching_expr is not None:
            xp_expr = safe_simplify((expr + matching_expr.subs(t, -t)) / 2)
            xi_expr = safe_simplify((expr - matching_expr.subs(t, -t)) / 2)
        else:
            expr_minus_t = safe_simplify(expr.subs(t, -t))
            xp_expr = safe_simplify((expr + expr_minus_t) / 2)
            xi_expr = safe_simplify((expr - expr_minus_t) / 2)
            
        if safe_simplify(xp_expr) != 0: xp_zero_all = False
        if safe_simplify(xi_expr) != 0: xi_zero_all = False
            
        components_rows.append({
            r"\text{Tramo}": rf"({fmt_ltx(t1)}, {fmt_ltx(t2)})",
            r"x_p(t)": fmt_ltx(xp_expr),
            r"x_i(t)": fmt_ltx(xi_expr),
            r"x_p(t) + x_i(t)": fmt_ltx(safe_simplify(xp_expr + xi_expr))
        })
        
    if xi_zero_all and not xp_zero_all:
        parity = 'PAR'
        latex_summary = r"x_i(t) \equiv 0 \implies \mathbf{Se\tilde{n}al\ PAR}"
    elif xp_zero_all and not xi_zero_all:
        parity = 'IMPAR'
        latex_summary = r"x_p(t) \equiv 0 \implies \mathbf{Se\tilde{n}al\ IMPAR}"
    elif xp_zero_all and xi_zero_all:
        parity = 'PAR'
        latex_summary = r"x_p(t) \equiv 0, x_i(t) \equiv 0 \implies \mathbf{Se\tilde{n}al\ Nula}"
    else:
        parity = 'NINGUNA'
        latex_summary = r"x_p(t) \neq 0 \quad \text{y} \quad x_i(t) \neq 0 \implies \mathbf{NI\ PAR\ NI\ IMPAR}"
        
    return {
        'rows': components_rows,
        'parity': parity,
        'latex_summary': latex_summary
    }

def verify_both_methods(m1_res: dict, m2_res: dict) -> tuple:
    p1 = m1_res['parity']
    p2 = m2_res['parity']
    coinciden = (p1 == p2)
    
    if coinciden:
        msg = f"✔ Ambos métodos coinciden: Clasificación {p1}"
    else:
        msg = f"❌ Discrepancia entre métodos: Método 1 = {p1}, Método 2 = {p2}"
        
    return coinciden, msg
