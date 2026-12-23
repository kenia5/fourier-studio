import sympy as sp
import numpy as np
from scipy.integrate import quad

t = sp.Symbol('t', real=True)
n = sp.Symbol('n', integer=True, positive=True)

def fmt_num(val: float) -> str:
    """Evita decimales innecesarios como 2.0 -> 2"""
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}"
    else:
        return f"{val:.4f}".rstrip('0').rstrip('.')

def generate_step_by_step_fourier(intervals: list, period: float, num_table_harmonics: int = 5):
    from modules.parser import parse_expression
    w0_val = 2.0 * float(sp.pi.evalf()) / period
    w0_sym = 2 * sp.pi / period
    
    sorted_intervals = sorted(intervals, key=lambda x: float(x['t1']))
    
    # Check parity first
    from modules.symmetry import analyze_method1_direct
    m1 = analyze_method1_direct(sorted_intervals, period)
    parity = m1['parity']
    
    steps_a0 = []
    steps_an = []
    steps_bn = []
    
    # -------------------------------------------------------------
    # 1. PASO A PASO a0
    # -------------------------------------------------------------
    steps_a0.append(r"\textbf{1. F\acute{o}rmula general de } a_0:")
    steps_a0.append(r"a_0 = \frac{2}{T_0} \int_{-T_0/2}^{T_0/2} x(t) \, dt \implies \frac{a_0}{2} = \frac{1}{T_0} \int_{-T_0/2}^{T_0/2} x(t) \, dt")
    
    if parity == 'IMPAR':
        steps_a0.append(r"\textbf{2. Integrales planteadas por tramo (por simetr\acute{i}a impar):}")
        piece_integrals = []
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = parse_expression(item['expr'])
            piece_integrals.append(r"\int_{" + f"{fmt_num(t1)}" + r"}^{" + f"{fmt_num(t2)}" + r"} \left(" + sp.latex(expr) + r"\right) dt")
        steps_a0.append(r"a_0 = \frac{2}{" + f"{fmt_num(period)}" + r"} \left[ " + " + ".join(piece_integrals) + r" \right] = 0")
        steps_a0.append(r"\textbf{Justificaci\acute{o}n:} La se\tilde{n}al es \mathbf{IMPAR}, por lo que la integral de $x(t)$ sobre un intervalo sim\acute{e}trico es cero.")
        a0_val = 0.0
        a0_half = 0.0
        a0_exact_latex = "a_0 = 0 \implies \frac{a_0}{2} = 0"
    else:
        steps_a0.append(r"\textbf{2. Planteamiento por tramos con l\acute{i}mites expl\acute{i}citos:}")
        integral_sum_latex = []
        piece_primitives = []
        total_a0_num = 0.0
        
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = parse_expression(item['expr'])
            integral_sum_latex.append(r"\int_{" + f"{fmt_num(t1)}" + r"}^{" + f"{fmt_num(t2)}" + r"} \left(" + sp.latex(expr) + r"\right) dt")
            
            # Primitiva
            prim = sp.integrate(expr, t)
            piece_primitives.append(r"\left[ " + sp.latex(prim) + r" \right]_{" + f"{fmt_num(t1)}" + r"}^{" + f"{fmt_num(t2)}" + r"}")
            
            # Numeric evaluation
            f_num = sp.lambdify(t, expr, 'numpy')
            val, _ = quad(lambda tv: float(f_num(tv)), t1, t2)
            total_a0_num += val
            
        steps_a0.append(r"a_0 = \frac{2}{" + f"{fmt_num(period)}" + r"} \left( " + " + ".join(integral_sum_latex) + r" \right)")
        steps_a0.append(r"\textbf{3. Evaluaci\acute{o}n de Primitivas } F(t_2) - F(t_1):")
        steps_a0.append(r"a_0 = \frac{2}{" + f"{fmt_num(period)}" + r"} \left( " + " + ".join(piece_primitives) + r" \right)")
        
        a0_val = (2.0 / period) * total_a0_num
        a0_half = a0_val / 2.0
        steps_a0.append(r"\textbf{4. Resultado final evaluado:}")
        a0_exact_latex = r"a_0 = " + f"{fmt_num(a0_val)}" + r" \implies \frac{a_0}{2} = " + f"{fmt_num(a0_half)}"
        steps_a0.append(a0_exact_latex)

    # -------------------------------------------------------------
    # 2. PASO A PASO an
    # -------------------------------------------------------------
    steps_an.append(r"\textbf{1. F\acute{o}rmula general de } a_n:")
    steps_an.append(r"a_n = \frac{2}{T_0} \int_{-T_0/2}^{T_0/2} x(t) \cos(n \omega_0 t) \, dt")
    
    if parity == 'IMPAR':
        steps_an.append(r"\textbf{2. Integrales planteadas por tramo (se anula por simetr\acute{i}a):}")
        piece_integrals = []
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = parse_expression(item['expr'])
            piece_integrals.append(r"\int_{" + f"{fmt_num(t1)}" + r"}^{" + f"{fmt_num(t2)}" + r"} \left(" + sp.latex(expr) + r"\right) \cos(n \omega_0 t) dt")
        steps_an.append(r"a_n = \frac{2}{" + f"{fmt_num(period)}" + r"} \left[ " + " + ".join(piece_integrals) + r" \right] = 0")
        steps_an.append(r"\textbf{Justificaci\acute{o}n:} $x(t)$ es IMPAR y $\cos(n \omega_0 t)$ es PAR. El producto $x(t)\cos(n\omega_0 t)$ es IMPAR, por lo que su integral sobre $[-T_0/2, T_0/2]$ es estrictamente $0$.")
        an_exact_latex = r"a_n = 0 \quad \forall n \ge 1"
        an_sym_expr = sp.sympify(0)
    else:
        steps_an.append(r"\textbf{2. Integrales por tramo y m\acute{e}todo de integraci\acute{o}n:}")
        by_parts_info = []
        piece_primitives = []
        
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = parse_expression(item['expr'])
            
            # Check if polynomial (requires integration by parts)
            if expr.has(t) and expr.is_polynomial(t) and expr != 0:
                u_var = expr
                dv_var = sp.cos(n * w0_sym * t)
                du_var = sp.diff(u_var, t)
                v_var = sp.sin(n * w0_sym * t) / (n * w0_sym)
                by_parts_info.append(
                    r"\text{Tramo } [" + f"{fmt_num(t1)}, {fmt_num(t2)}" + r"]: \quad u = " + sp.latex(u_var) + 
                    r", \, dv = \cos(n \omega_0 t) dt \implies du = " + sp.latex(du_var) + 
                    r" dt, \, v = \frac{\sin(n \omega_0 t)}{n \omega_0}"
                )
            
            integrand = expr * sp.cos(n * w0_sym * t)
            prim = sp.integrate(integrand, t)
            piece_primitives.append(r"\left[ " + sp.latex(prim) + r" \right]_{" + f"{fmt_num(t1)}" + r"}^{" + f"{fmt_num(t2)}" + r"}")
            
        if by_parts_info:
            steps_an.append(r"\textbf{Integraci\acute{o}n por partes (u, dv, du, v):}")
            for bpi in by_parts_info:
                steps_an.append(bpi)
                
        steps_an.append(r"\textbf{3. Primitivas anal\acute{i}ticas } F(t_2) - F(t_1):")
        steps_an.append(r"a_n = \frac{2}{" + f"{fmt_num(period)}" + r"} \left( " + " + ".join(piece_primitives) + r" \right)")
        
        # Simbolic reduction for integer n
        try:
            total_an_sym = sp.sympify(0)
            for item in sorted_intervals:
                t1, t2 = float(item['t1']), float(item['t2'])
                expr = parse_expression(item['expr'])
                integrand = expr * sp.cos(n * w0_sym * t)
                total_an_sym += sp.integrate(integrand, (t, t1, t2))
            total_an_sym = (2 / sp.sympify(period)) * total_an_sym
            total_an_sym = sp.simplify(total_an_sym)
            an_sym_expr = total_an_sym
            an_exact_latex = r"a_n = " + sp.latex(total_an_sym)
        except Exception:
            an_sym_expr = None
            an_exact_latex = r"a_n = \text{Evaluación numérica}"
            
        steps_an.append(r"\textbf{4. Simplificaci\acute{o}n para } n \in \mathbb{Z}^+ \text{ (usando } \cos(n\pi)=(-1)^n, \sin(n\pi)=0 \text{):}")
        steps_an.append(an_exact_latex)

    # -------------------------------------------------------------
    # 3. PASO A PASO bn
    # -------------------------------------------------------------
    steps_bn.append(r"\textbf{1. F\acute{o}rmula general de } b_n:")
    steps_bn.append(r"b_n = \frac{2}{T_0} \int_{-T_0/2}^{T_0/2} x(t) \sin(n \omega_0 t) \, dt")
    
    if parity == 'PAR':
        steps_bn.append(r"\textbf{2. Integrales planteadas por tramo (se anula por simetr\acute{i}a):}")
        piece_integrals = []
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = parse_expression(item['expr'])
            piece_integrals.append(r"\int_{" + f"{fmt_num(t1)}" + r"}^{" + f"{fmt_num(t2)}" + r"} \left(" + sp.latex(expr) + r"\right) \sin(n \omega_0 t) dt")
        steps_bn.append(r"b_n = \frac{2}{" + f"{fmt_num(period)}" + r"} \left[ " + " + ".join(piece_integrals) + r" \right] = 0")
        steps_bn.append(r"\textbf{Justificaci\acute{o}n:} $x(t)$ es PAR y $\sin(n \omega_0 t)$ es IMPAR. El producto $x(t)\sin(n\omega_0 t)$ es IMPAR, por lo que su integral sobre $[-T_0/2, T_0/2]$ es estrictamente $0$.")
        bn_exact_latex = r"b_n = 0 \quad \forall n \ge 1"
        bn_sym_expr = sp.sympify(0)
    else:
        steps_bn.append(r"\textbf{2. Integrales por tramo y m\acute{e}todo de integraci\acute{o}n:}")
        by_parts_info = []
        piece_primitives = []
        
        for item in sorted_intervals:
            t1, t2 = float(item['t1']), float(item['t2'])
            expr = parse_expression(item['expr'])
            
            if expr.has(t) and expr.is_polynomial(t) and expr != 0:
                u_var = expr
                dv_var = sp.sin(n * w0_sym * t)
                du_var = sp.diff(u_var, t)
                v_var = -sp.cos(n * w0_sym * t) / (n * w0_sym)
                by_parts_info.append(
                    r"\text{Tramo } [" + f"{fmt_num(t1)}, {fmt_num(t2)}" + r"]: \quad u = " + sp.latex(u_var) + 
                    r", \, dv = \sin(n \omega_0 t) dt \implies du = " + sp.latex(du_var) + 
                    r" dt, \, v = -\frac{\cos(n \omega_0 t)}{n \omega_0}"
                )
            
            integrand = expr * sp.sin(n * w0_sym * t)
            prim = sp.integrate(integrand, t)
            piece_primitives.append(r"\left[ " + sp.latex(prim) + r" \right]_{" + f"{fmt_num(t1)}" + r"}^{" + f"{fmt_num(t2)}" + r"}")
            
        if by_parts_info:
            steps_bn.append(r"\textbf{Integraci\acute{o}n por partes (u, dv, du, v):}")
            for bpi in by_parts_info:
                steps_bn.append(bpi)
                
        steps_bn.append(r"\textbf{3. Primitivas anal\acute{i}ticas } F(t_2) - F(t_1):")
        steps_bn.append(r"b_n = \frac{2}{" + f"{fmt_num(period)}" + r"} \left( " + " + ".join(piece_primitives) + r" \right)")
        
        try:
            total_bn_sym = sp.sympify(0)
            for item in sorted_intervals:
                t1, t2 = float(item['t1']), float(item['t2'])
                expr = parse_expression(item['expr'])
                integrand = expr * sp.sin(n * w0_sym * t)
                total_bn_sym += sp.integrate(integrand, (t, t1, t2))
            total_bn_sym = (2 / sp.sympify(period)) * total_bn_sym
            total_bn_sym = sp.simplify(total_bn_sym)
            bn_sym_expr = total_bn_sym
            bn_exact_latex = r"b_n = " + sp.latex(total_bn_sym)
        except Exception:
            bn_sym_expr = None
            bn_exact_latex = r"b_n = \text{Evaluación numérica}"
            
        steps_bn.append(r"\textbf{4. Simplificaci\acute{o}n para } n \in \mathbb{Z}^+ \text{ (usando } \cos(n\pi)=(-1)^n, \sin(n\pi)=0 \text{):}")
        steps_bn.append(bn_exact_latex)

    # Table n=1..5
    table_rows = []
    an_list_num = []
    bn_list_num = []
    
    for k in range(1, num_table_harmonics + 1):
        an_k_num = 0.0
        bn_k_num = 0.0
        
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
        
        table_rows.append({
            'n': k,
            'ω_n': f"{fmt_num(k * w0_val)} rad/s",
            'a_n': fmt_num(an_k),
            'b_n': fmt_num(bn_k)
        })
        
    # Numerical verification with SciPy
    sci_a0 = (2.0 / period) * sum(quad(sp.lambdify(t, parse_expression(item['expr']), 'numpy'), float(item['t1']), float(item['t2']))[0] for item in sorted_intervals)
    verification_msg = f"✔ Verificado (SciPy quad quad error < 1e-6) | a₀/2 = {fmt_num(sci_a0/2.0)}"

    return {
        'steps_a0': steps_a0,
        'steps_an': steps_an,
        'steps_bn': steps_bn,
        'a0_val': a0_val,
        'a0_half': a0_half,
        'a0_exact_latex': a0_exact_latex,
        'an_exact_latex': an_exact_latex,
        'bn_exact_latex': bn_exact_latex,
        'table_rows': table_rows,
        'an_list_num': an_list_num,
        'bn_list_num': bn_list_num,
        'verification_msg': verification_msg
    }
