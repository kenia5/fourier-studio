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
    if not expr_str or not str(expr_str).strip():
        return sp.sympify(0)
    
    clean_str = str(expr_str).strip()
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

def parse_sinusoid_sum(expr_str: str, angle_unit: str = "deg"):
    expr = parse_expression(expr_str)
    expanded = sp.expand_trig(expr)
    terms = sp.Add.make_args(expanded)
    
    trig_components = []
    dc_val = 0.0
    
    for term in terms:
        if term.has(t) == False:
            dc_val += float(term.evalf())
            continue
            
        d2 = sp.diff(term, t, 2)
        ratio = sp.simplify(-d2 / term)
        if ratio.is_number and ratio > 0:
            w = float(sp.sqrt(ratio).evalf())
            d1 = sp.diff(term, t, 1)
            ak = float(term.subs(t, 0).evalf())
            bk = float((d1.subs(t, 0) / w).evalf())
            
            found_w = False
            for comp in trig_components:
                if isclose(comp['w'], w, abs_tol=1e-4):
                    comp['ak'] += ak
                    comp['bk'] += bk
                    found_w = True
                    break
            if not found_w:
                trig_components.append({'w': w, 'ak': ak, 'bk': bk})
        else:
            return {
                'is_periodic': False,
                'reason': f"El término '{term}' no es una senoide pura.",
                'sympy_expr': expr
            }
            
    if not trig_components:
        return {
            'is_periodic': True,
            'w0': 0.0,
            'T0': float('inf'),
            'dc_term': dc_val,
            'components': [],
            'sympy_expr': expr
        }

    w_list = [c['w'] for c in trig_components if c['w'] > 1e-6]
    
    if not w_list:
        return {
            'is_periodic': True,
            'w0': 0.0,
            'T0': float('inf'),
            'dc_term': dc_val,
            'components': [],
            'sympy_expr': expr
        }
        
    is_periodic = True
    base_w = w_list[0]
    ratios_frac = []
    for w_i in w_list:
        r = w_i / base_w
        frac = Fraction(r).limit_denominator(1000)
        if not isclose(r, float(frac), abs_tol=1e-3):
            is_periodic = False
            break
        ratios_frac.append(frac)
        
    if not is_periodic:
        return {
            'is_periodic': False,
            'reason': "Las frecuencias presentes no son conmensurables (su razón no es racional).",
            'components': trig_components,
            'dc_term': dc_val,
            'sympy_expr': expr
        }
        
    nums = [f.numerator for f in ratios_frac]
    dens = [f.denominator for f in ratios_frac]
    
    def lcm(a, b):
        return (a * b) // gcd(a, b)
        
    lcm_den = dens[0]
    for d in dens[1:]:
        lcm_den = lcm(lcm_den, d)
        
    gcd_num = nums[0]
    for n_val in nums[1:]:
        gcd_num = gcd(gcd_num, n_val)
        
    w0 = (base_w * gcd_num) / lcm_den
    T0 = (2.0 * float(sp.pi.evalf())) / w0
    
    import math
    for c in trig_components:
        ak = c['ak']
        bk = c['bk']
        A = math.sqrt(ak**2 + bk**2)
        theta_rad = math.atan2(-bk, ak)
        c['A'] = A
        c['theta_rad'] = theta_rad
        c['theta_deg'] = math.degrees(theta_rad)
        c['n'] = int(round(c['w'] / w0))
        
    return {
        'is_periodic': True,
        'w0': w0,
        'T0': T0,
        'dc_term': dc_val,
        'components': trig_components,
        'sympy_expr': expr
    }
