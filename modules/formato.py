import sympy as sp
import numpy as np
import streamlit as st
import re

t = sp.Symbol('t', real=True)

def safe_simplify(expr):
    if expr is None:
        return None
    try:
        return sp.simplify(expr)
    except Exception:
        return expr

def is_clean_sym(expr):
    if expr is None:
        return False
    try:
        if isinstance(expr, (int, float, np.number)):
            f = float(expr)
            return abs(f - round(f)) < 1e-4
        for atom in expr.atoms():
            if isinstance(atom, sp.Integer):
                if abs(int(atom)) >= 1000: return False
            elif isinstance(atom, sp.Rational):
                if abs(int(atom.p)) >= 1000 or abs(int(atom.q)) >= 1000: return False
            elif isinstance(atom, sp.Float):
                f = float(atom)
                if not abs(f - round(f)) < 1e-4: return False
        lat = str(expr)
        if len(lat) > 40: return False
        return True
    except Exception:
        return False

def to_sym(val):
    if val is None:
        return sp.Integer(0)
    if isinstance(val, (sp.Expr, sp.Symbol, sp.Integer, sp.Rational)):
        return val
    try:
        num = float(val)
        if not np.isfinite(num) or abs(num) < 1e-9:
            return sp.Integer(0)
        if abs(num - round(num)) < 1e-6:
            return sp.Integer(int(round(num)))
        if abs(num - float(sp.pi)) < 1e-5:
            return sp.pi
        elif abs(num - 2 * float(sp.pi)) < 1e-5:
            return 2 * sp.pi
        elif abs(num - float(sp.pi) / 2) < 1e-5:
            return sp.pi / 2
        sym_n = sp.nsimplify(num, constants=[sp.pi, sp.sqrt(2), sp.sqrt(3)], tolerance=1e-9)
        if is_clean_sym(sym_n):
            return sym_n
        return sp.sympify(val)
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

def fmt_ltx(valor, decimales=False):
    """
    Recibe una expresión sympy o un float y devuelve LaTeX exacto.
    Si decimales=True o no es limpio/finito, usa 4 decimales.
    Complejos con sp.latex(expr, imaginary_unit='j').
    Elimina ruido numérico: nunca "-0.00" ni "0.0000", solo 0.
    """
    if valor is None:
        return "0"

    if isinstance(valor, sp.Basic):
        if valor.has(sp.nan, sp.oo, sp.zoo):
            return "0"

    try:
        c_eval = complex(valor.evalf()) if hasattr(valor, 'evalf') else complex(valor)
        if not (np.isfinite(c_eval.real) and np.isfinite(c_eval.imag)):
            return "0"
        if abs(c_eval) < 1e-12:
            return "0"
    except Exception:
        c_eval = None

    if decimales:
        if c_eval is not None:
            r, i = c_eval.real, c_eval.imag
            if abs(r) < 1e-6: r = 0.0
            if abs(i) < 1e-6: i = 0.0
            if r == 0.0 and i == 0.0:
                return "0"
            if i == 0.0:
                s_r = f"{r:.4f}".rstrip('0').rstrip('.')
                if s_r in ("", "-0", "-0.00", "-0.0000"): s_r = "0"
                return s_r
            if r == 0.0:
                val_i = abs(i)
                s_i = f"{val_i:.4f}".rstrip('0').rstrip('.')
                if s_i in ("", "-0", "-0.00", "-0.0000"): return "0"
                sign = "-" if i < 0 else ""
                return f"{sign}{s_i}j" if s_i != "1" else f"{sign}j"
            s_r = f"{r:.4f}".rstrip('0').rstrip('.')
            if s_r in ("", "-0", "-0.00", "-0.0000"): s_r = "0"
            s_i = f"{abs(i):.4f}".rstrip('0').rstrip('.')
            if s_i in ("", "-0", "-0.00", "-0.0000"): return s_r
            sign_str = " + " if i > 0 else " - "
            return f"{s_r}{sign_str}{s_i}j"
        try:
            f_val = float(sp.sympify(valor).evalf())
            if not np.isfinite(f_val) or abs(f_val) < 1e-6:
                return "0"
            s_f = f"{f_val:.4f}".rstrip('0').rstrip('.')
            if s_f in ("", "-0", "-0.00", "-0.0000"): s_f = "0"
            return s_f
        except Exception:
            return "0"

    # Exact LaTeX (decimales=False)
    if isinstance(valor, (float, np.floating, int, np.integer)):
        f_val = float(valor)
        if not np.isfinite(f_val) or abs(f_val) < 1e-9:
            return "0"
        try:
            sym_v = sp.nsimplify(f_val, constants=[sp.pi, sp.sqrt(2), sp.sqrt(3)], tolerance=1e-9)
            if is_clean_sym(sym_v):
                valor = sym_v
            else:
                s_f = f"{f_val:.4f}".rstrip('0').rstrip('.')
                if s_f in ("", "-0", "-0.00", "-0.0000"): s_f = "0"
                return s_f
        except Exception:
            s_f = f"{f_val:.4f}".rstrip('0').rstrip('.')
            if s_f in ("", "-0", "-0.00", "-0.0000"): s_f = "0"
            return s_f

    try:
        expr = safe_simplify(sp.sympify(valor))
        if expr == 0:
            return "0"
        if hasattr(expr, 'evalf') and not getattr(expr, 'free_symbols', None):
            try:
                c_num = complex(expr.evalf())
                if not (np.isfinite(c_num.real) and np.isfinite(c_num.imag)) or abs(c_num) < 1e-9:
                    return "0"
            except Exception:
                pass

        if not is_clean_sym(expr):
            try:
                c_val = complex(expr.evalf())
                return fmt_ltx(c_val, decimales=True)
            except Exception:
                return "0"

        lat = sp.latex(expr, imaginary_unit='j')
        if lat in ("-0", "-0.00", "0.00", "-0.0"):
            return "0"
        return lat
    except Exception:
        return "0"

def fmt_angulo(rad, decimales=False, en_grados=False):
    """
    devuelve \\frac{\\pi}{4} y, si se pide, 45^\\circ. Las fases se muestran como múltiplos de π.
    """
    if rad is None:
        return r"0^\circ" if en_grados else "0"
    
    try:
        if isinstance(rad, (int, float, np.number)):
            r_float = float(rad)
            rad_expr = to_sym(rad)
        else:
            rad_expr = safe_simplify(sp.sympify(rad))
            r_float = float(rad_expr.evalf())
    except Exception:
        return r"0^\circ" if en_grados else "0"

    if abs(r_float) < 1e-6:
        return r"0^\circ" if en_grados else "0"

    if decimales:
        if en_grados:
            deg = np.degrees(r_float)
            if abs(deg - round(deg)) < 1e-4:
                return rf"{int(round(deg))}^\circ"
            return rf"{deg:.2f}^\circ"
        else:
            if abs(r_float - round(r_float)) < 1e-6:
                return f"{int(round(r_float))}"
            return f"{r_float:.4f}"

    if en_grados:
        try:
            deg_expr = safe_simplify(rad_expr * 180 / sp.pi)
            if is_clean_sym(deg_expr):
                return rf"{sp.latex(deg_expr)}^\circ"
            deg = np.degrees(r_float)
            if abs(deg - round(deg)) < 1e-4:
                return rf"{int(round(deg))}^\circ"
            return rf"{deg:.2f}^\circ"
        except Exception:
            deg = np.degrees(r_float)
            return rf"{deg:.2f}^\circ"
    else:
        try:
            if is_clean_sym(rad_expr):
                return sp.latex(rad_expr)
            sym_nsimp = sp.nsimplify(r_float, constants=[sp.pi], tolerance=1e-9)
            if is_clean_sym(sym_nsimp):
                return sp.latex(sym_nsimp)
            return f"{r_float:.4f}"
        except Exception:
            return f"{r_float:.4f}"

def tabla_latex(columnas, filas):
    """
    devuelve una tabla markdown con pipes donde cada celda va entre $...$.
    Úsala con st.markdown, no con st.dataframe ni HTML crudo.
    Trata None como $0$ y reemplaza | por \\vert.
    """
    def wrap_cell(val):
        if val is None:
            return "$0$"
        s = str(val).strip()
        if not s or s.lower() == "none":
            return "$0$"
        if s.startswith('$') and s.endswith('$') and len(s) >= 2:
            s = s[1:-1].strip()
        s = s.replace('|', r'\vert ')
        return f"${s}$"

    headers_wrapped = [wrap_cell(c) for c in columnas]
    header_row = "| " + " | ".join(headers_wrapped) + " |"
    separator_row = "| " + " | ".join([":---:"] * len(columnas)) + " |"

    body_rows = []
    for row in filas:
        if isinstance(row, dict):
            row_vals = [row.get(c, row.get(c.replace('$', '').strip(), "")) for c in columnas]
        else:
            row_vals = row
        cells_wrapped = [wrap_cell(v) for v in row_vals]
        body_rows.append("| " + " | ".join(cells_wrapped) + " |")

    return "\n".join([header_row, separator_row] + body_rows)

def render_harmonic_table(table_rows, columns=None, key_suffix="", theme="dark"):
    col_t1, col_t2 = st.columns([3, 1])
    with col_t2:
        decimales = st.toggle("Ver decimales", value=False, key=f"toggle_dec_{key_suffix}")

    if not table_rows:
        return

    col_n = "n"
    col_w = r"\omega_n"
    col_a = r"a_n"
    col_b = r"b_n"
    col_c = r"c_n"
    col_abs_c = r"|c_n|"
    col_fase = r"\text{Fase}"

    all_cols = [col_n, col_w, col_a, col_b, col_c, col_abs_c, col_fase]
    if columns:
        col_map_in = {
            'n': col_n,
            'ω_n': col_w, r'\omega_n': col_w,
            'a_n': col_a, r'a_n': col_a,
            'b_n': col_b, r'b_n': col_b,
            'c_n': col_c, r'c_n': col_c,
            '|c_n|': col_abs_c, r'|c_n|': col_abs_c,
            'Fase': col_fase, r'\text{Fase}': col_fase, 'fase': col_fase,
            'Fase ∠c_n (rad)': col_fase, 'Fase ∠c_n (°)': col_fase, 'φ_n (°)': col_fase
        }
        active_cols = []
        for c in columns:
            mapped = col_map_in.get(c, c)
            if mapped not in active_cols:
                active_cols.append(mapped)
    else:
        active_cols = all_cols

    formatted_rows = []
    for r in table_rows:
        row_dict = {}
        row_dict[col_n] = str(r['n'])

        # w_n
        w_sym = r.get('w_s', r.get('ω_n', None))
        w_num = r.get('w_num', r.get('w_n_num', None))
        val_w = w_num if decimales else w_sym
        if val_w is not None:
            row_dict[col_w] = fmt_ltx(val_w, decimales=decimales) + r"\text{ rad/s}"

        # a_n
        if 'a_s' in r or 'a_n' in r or 'a_num' in r:
            val_a = r.get('a_num' if decimales else 'a_s', r.get('a_s', r.get('a_n', None)))
            row_dict[col_a] = fmt_ltx(val_a, decimales=decimales)

        # b_n
        if 'b_s' in r or 'b_n' in r or 'b_num' in r:
            val_b = r.get('b_num' if decimales else 'b_s', r.get('b_s', r.get('b_n', None)))
            row_dict[col_b] = fmt_ltx(val_b, decimales=decimales)

        # c_n
        if 'c_s' in r or 'c_n' in r or 'c_num' in r:
            val_c = r.get('c_num' if decimales else 'c_s', r.get('c_s', r.get('c_n', None)))
            row_dict[col_c] = fmt_ltx(val_c, decimales=decimales)

        # |c_n|
        if 'abs_c_s' in r or '|c_n|' in r or 'abs_c_num' in r:
            val_abs_c = r.get('abs_c_num' if decimales else 'abs_c_s', r.get('abs_c_s', r.get('|c_n|', None)))
            row_dict[col_abs_c] = fmt_ltx(val_abs_c, decimales=decimales)

        # Fase
        if 'ph_s' in r or 'ph_num' in r or 'Fase' in r or 'fase' in r:
            val_ph = r.get('ph_num' if decimales else 'ph_s', r.get('ph_s', r.get('Fase', None)))
            row_dict[col_fase] = fmt_angulo(val_ph, decimales=decimales)

        formatted_rows.append(row_dict)

    present_cols = [c for c in active_cols if any(c in row for row in formatted_rows)]
    md_tbl = tabla_latex(present_cols, formatted_rows)
    st.markdown(md_tbl)
