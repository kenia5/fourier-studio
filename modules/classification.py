import sympy as sp
import numpy as np

t = sp.Symbol('t', real=True)

def build_piecewise_sympy(intervals: list, period: float = None):
    args = []
    for item in intervals:
        expr = item['expr']
        if isinstance(expr, str):
            from modules.parser import parse_expression
            expr = parse_expression(expr)
        t1 = float(item['t1'])
        t2 = float(item['t2'])
        cond = sp.And(t >= t1, t < t2)
        args.append((expr, cond))
        
    args.append((0, True))
    piecewise_expr = sp.Piecewise(*args)
    return piecewise_expr

def evaluate_periodic_signal(piecewise_expr: sp.Expr, t_vals: np.ndarray, t_start: float, period: float) -> np.ndarray:
    t_mod = t_start + np.mod(t_vals - t_start, period)
    from sympy import lambdify
    modules = [{'Heaviside': lambda x: np.heaviside(x, 1.0)}, 'numpy']
    f_lambda = lambdify(t, piecewise_expr, modules=modules)
    
    try:
        y_vals = f_lambda(t_mod)
        if isinstance(y_vals, (int, float, np.number)):
            y_vals = np.full_like(t_vals, float(y_vals))
        return y_vals
    except Exception:
        y_out = []
        for tv in t_mod:
            try:
                val = float(piecewise_expr.subs(t, tv).evalf())
            except Exception:
                val = 0.0
            y_out.append(val)
        return np.array(y_out)

def normalize_intervals_to_symmetric(intervals: list, period: float) -> list:
    from modules.parser import parse_expression
    target_min = -period / 2.0
    target_max = period / 2.0
    
    normalized = []
    for item in intervals:
        t1, t2 = float(item['t1']), float(item['t2'])
        expr_raw = item['expr']
        expr = parse_expression(expr_raw) if isinstance(expr_raw, str) else expr_raw
        
        for k in range(-4, 5):
            st1 = t1 + k * period
            st2 = t2 + k * period
            
            st1_clamped = max(target_min, min(target_max, st1))
            st2_clamped = max(target_min, min(target_max, st2))
            
            if st2_clamped > st1_clamped + 1e-6:
                sexpr = expr.subs(t, t - k * period)
                normalized.append({
                    't1': st1_clamped,
                    't2': st2_clamped,
                    'expr': str(sp.simplify(sexpr))
                })
                
    normalized = sorted(normalized, key=lambda x: x['t1'])
    merged = []
    for item in normalized:
        if not merged:
            merged.append(item)
        else:
            prev = merged[-1]
            if abs(prev['t2'] - item['t1']) < 1e-5 and prev['expr'] == item['expr']:
                prev['t2'] = item['t2']
            else:
                merged.append(item)
                
    return merged

def shift_interval_to_symmetric(t_min: float, t_max: float, period: float):
    target_min = -period / 2.0
    target_max = period / 2.0
    is_symmetric = (abs(t_min - target_min) < 1e-4) and (abs(t_max - target_max) < 1e-4)
    
    if is_symmetric:
        return True, t_min, t_max, ""
    else:
        msg = f"⚠️ El intervalo ingresado [{t_min:.2f}, {t_max:.2f}] no está centrado en el origen. " \
              f"Se ha trasladado automáticamente al intervalo simétrico fundamental " \
              f"[-T₀/2, T₀/2] = [{target_min:.2f}, {target_max:.2f}] aprovechando la periodicidad x(t) = x(t + k T₀)."
        return False, target_min, target_max, msg
