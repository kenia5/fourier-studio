import sympy as sp
import re
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
    function_exponentiation
)
from math import gcd, isclose
from fractions import Fraction

t = sp.Symbol('t', real=True)

class Ramp(sp.Function):
    @classmethod
    def eval(cls, arg):
        return arg * sp.Heaviside(arg)

custom_dict = {
    't': t,
    'pi': sp.pi,
    'e': sp.E,
    'exp': sp.exp,
    'abs': sp.Abs,
    'Abs': sp.Abs,
    'sin': sp.sin,
    'cos': sp.cos,
    'tan': sp.tan,
    'u': sp.Heaviside,
    'Heaviside': sp.Heaviside,
    'r': Ramp,
    'delta': sp.DiracDelta,
    'DiracDelta': sp.DiracDelta,
    'sqrt': sp.sqrt
}

transformations = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
    function_exponentiation
)

def parse_expression(expr_str: str) -> sp.Expr:
    if not expr_str or not expr_str.strip():
        return sp.sympify(0)
    
    clean_str = expr_str.strip()
    clean_str = re.sub(r'\bdeg\b', '', clean_str)
    clean_str = clean_str.replace('°', '')
    
    try:
        expr = parse_expr(clean_str, local_dict=custom_dict, transformations=transformations)
        return expr
    except Exception as e:
        raise ValueError(f"Error al parsear la expresión '{expr_str}': {str(e)}")

def validate_piecewise_intervals(intervals: list) -> list:
    errors = []
    if not intervals:
        errors.append("Debe ingresar al menos un tramo.")
        return errors
    
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    
    for i, item in enumerate(sorted_intervals):
        t1 = float(item['t1'])
        t2 = float(item['t2'])
        expr_str = item.get('expr', '')
        
        if t1 >= t2:
            errors.append(f"Tramo {i+1} inválido: t_inicial ({t1}) >= t_final ({t2}).")
        
        try:
            parse_expression(expr_str)
        except Exception as e:
            errors.append(f"Tramo {i+1} expresión inválida '{expr_str}': {str(e)}")
            
    for i in range(len(sorted_intervals) - 1):
        curr_t2 = float(sorted_intervals[i]['t2'])
        next_t1 = float(sorted_intervals[i+1]['t1'])
        if not isclose(curr_t2, next_t1, abs_tol=1e-5) and curr_t2 < next_t1:
            errors.append(f"Existe un hueco en el intervalo entre t = {curr_t2:.4f} y t = {next_t1:.4f}.")
            
    return errors

def fix_trig_angles(e: sp.Expr, angle_unit: str = "deg") -> sp.Expr:
    if angle_unit != "deg":
        return e
    def transform(fn):
        arg = fn.args[0]
        w_term = sp.diff(arg, t)
        phi_term = sp.simplify(arg - w_term * t)
        if phi_term.is_number and phi_term != 0 and not phi_term.has(sp.pi):
            phi_rad = phi_term * sp.pi / 180
            return fn.func(w_term * t + phi_rad)
        return fn
    return e.replace(lambda node: node.is_Function and node.func in (sp.cos, sp.sin), transform)

def parse_sinusoid_sum(expr_str: str, angle_unit: str = "deg"):
    expr_raw = parse_expression(expr_str)
    expr_converted = fix_trig_angles(expr_raw, angle_unit=angle_unit)
    expanded = sp.expand(expr_converted)
    terms = sp.Add.make_args(expanded)
    
    trig_components = []
    dc_sym = sp.sympify(0)
    
    for term in terms:
        if not term.has(t):
            dc_sym += term
            continue
            
        d2 = sp.diff(term, t, 2)
        ratio = sp.simplify(-d2 / term)
        if ratio.is_number and ratio > 0:
            w_exact = sp.sqrt(ratio)
            w_float = float(w_exact.evalf())
            d1 = sp.diff(term, t, 1)
            ak_sym = sp.simplify(term.subs(t, 0))
            bk_sym = sp.simplify(d1.subs(t, 0) / w_exact)
            
            ak_float = float(ak_sym.evalf())
            bk_float = float(bk_sym.evalf())
            
            found = False
            for comp in trig_components:
                if abs(comp['w_float'] - w_float) < 1e-4:
                    comp['ak_sym'] = sp.simplify(comp['ak_sym'] + ak_sym)
                    comp['bk_sym'] = sp.simplify(comp['bk_sym'] + bk_sym)
                    comp['ak'] += ak_float
                    comp['bk'] += bk_float
                    found = True
                    break
            if not found:
                trig_components.append({
                    'w_exact': w_exact,
                    'w_float': w_float,
                    'ak_sym': ak_sym,
                    'bk_sym': bk_sym,
                    'ak': ak_float,
                    'bk': bk_float
                })
        else:
            return {
                'is_periodic': False,
                'reason': f"El término '{term}' no es una senoide pura.",
                'sympy_expr': expr_converted
            }
            
    dc_val = float(dc_sym.evalf())
    
    if not trig_components:
        return {
            'is_periodic': True,
            'w0': 0.0,
            'w0_exact': sp.sympify(0),
            'T0': float('inf'),
            'T0_exact': sp.sympify(0),
            'dc_term': dc_val,
            'dc_sym': dc_sym,
            'components': [],
            'sympy_expr': expr_converted
        }

    w_list = [c['w_exact'] for c in trig_components if c['w_float'] > 1e-6]
    if not w_list:
        return {
            'is_periodic': True,
            'w0': 0.0,
            'w0_exact': sp.sympify(0),
            'T0': float('inf'),
            'T0_exact': sp.sympify(0),
            'dc_term': dc_val,
            'dc_sym': dc_sym,
            'components': [],
            'sympy_expr': expr_converted
        }
        
    base_w = w_list[0]
    is_periodic = True
    ratios_frac = []
    
    for w_i in w_list:
        ratio_sym = sp.nsimplify(w_i / base_w)
        if not ratio_sym.is_rational:
            is_periodic = False
            break
        ratios_frac.append(sp.Rational(ratio_sym))
        
    if not is_periodic:
        return {
            'is_periodic': False,
            'reason': "Las frecuencias presentes no son conmensurables (su razón no es racional).",
            'components': trig_components,
            'dc_term': dc_val,
            'dc_sym': dc_sym,
            'sympy_expr': expr_converted
        }
        
    nums = [f.p for f in ratios_frac]
    dens = [f.q for f in ratios_frac]
    
    def lcm(a, b):
        return (a * b) // gcd(a, b)
        
    lcm_den = dens[0]
    for d in dens[1:]:
        lcm_den = lcm(lcm_den, d)
        
    gcd_num = nums[0]
    for n_val in nums[1:]:
        gcd_num = gcd(gcd_num, n_val)
        
    w0_exact = (base_w * gcd_num) / lcm_den
    w0 = float(w0_exact.evalf())
    T0_exact = (2 * sp.pi) / w0_exact
    T0 = float(T0_exact.evalf())
    
    import math
    for c in trig_components:
        ak = c['ak']
        bk = c['bk']
        A = math.sqrt(ak**2 + bk**2)
        theta_rad = math.atan2(-bk, ak)
        c['A'] = A
        c['theta_rad'] = theta_rad
        c['theta_deg'] = math.degrees(theta_rad)
        n_exact = sp.simplify(c['w_exact'] / w0_exact)
        c['n'] = int(n_exact) if n_exact.is_integer else int(round(c['w_float'] / w0))
        
    return {
        'is_periodic': True,
        'w0': w0,
        'w0_exact': w0_exact,
        'T0': T0,
        'T0_exact': T0_exact,
        'dc_term': dc_val,
        'dc_sym': dc_sym,
        'components': trig_components,
        'sympy_expr': expr_converted
    }
