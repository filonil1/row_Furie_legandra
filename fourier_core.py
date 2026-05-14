"""
fourier_core.py
===============
Символьное вычисление коэффициентов ряда Фурье
для функции, заданной на произвольном отрезке [a, b].

Формулы (нотация лабораторной):
  a0 = 2/(b-a) * ∫_a^b f(x) dx
  an = 2/(b-a) * ∫_a^b f(x)·cos(2πn(x-a)/(b-a)) dx
  bn = 2/(b-a) * ∫_a^b f(x)·sin(2πn(x-a)/(b-a)) dx
"""

import sympy as sp

x_s, n_s = sp.symbols("x n", real=True)


def compute_fourier_coeffs_ab(pieces, a_val, b_val):
    """
    Parameters
    ----------
    pieces  : list of (sympy_expr, x_start, x_end)
    a_val   : float  — левая граница
    b_val   : float  — правая граница

    Returns
    -------
    dict с символьными коэффициентами и числовыми lambdify-функциями.
    """
    a_s = sp.Rational(a_val).limit_denominator(1000)
    b_s = sp.Rational(b_val).limit_denominator(1000)
    T_s = b_s - a_s

    # Определяем переменную интегрирования
    free = pieces[0][0].free_symbols - {n_s}
    integ_var = list(free)[0] if free else x_s

    def to_x(expr):
        return expr.subs(integ_var, x_s) if integ_var != x_s else expr

    phase = 2 * sp.pi * n_s * (x_s - a_s) / T_s

    # a0
    a0_int = sum(sp.integrate(to_x(f), (x_s, x0, x1)) for f, x0, x1 in pieces)
    a0_sym = sp.simplify(2 * a0_int / T_s)

    # an
    an_int = sum(sp.integrate(to_x(f) * sp.cos(phase), (x_s, x0, x1))
                 for f, x0, x1 in pieces)
    an_sym = sp.simplify(2 * an_int / T_s)

    # bn
    bn_int = sum(sp.integrate(to_x(f) * sp.sin(phase), (x_s, x0, x1))
                 for f, x0, x1 in pieces)
    bn_sym = sp.simplify(2 * bn_int / T_s)

    a0_func = sp.lambdify([], a0_sym, modules="numpy")
    an_func  = sp.lambdify([n_s], an_sym, modules="numpy")
    bn_func  = sp.lambdify([n_s], bn_sym, modules="numpy")

    return dict(
        a0=a0_sym, an=an_sym, bn=bn_sym,
        a0_latex=sp.latex(a0_sym),
        an_latex=sp.latex(an_sym),
        bn_latex=sp.latex(bn_sym),
        a0_func=a0_func,
        an_func=an_func,
        bn_func=bn_func,
    )


def print_latex_report(coeffs, a_val, b_val):
    """Выводит LaTeX-формулы для отчёта."""
    T = int(b_val - a_val)
    print("\n" + "=" * 65)
    print("  LATEX-ФОРМУЛЫ ДЛЯ ОТЧЁТА")
    print("=" * 65)
    print(f"\nОтрезок $[{int(a_val)},\\,{int(b_val)}]$, "
          f"$b - a = {T}$\n")
    print(r"$$\frac{a_0}{2} = " + sp.latex(coeffs["a0"] / 2) + r"$$")
    print(r"$$a_n = " + coeffs["an_latex"] + r"$$")
    print(r"$$b_n = " + coeffs["bn_latex"] + r"$$")
    print(r"""
$$S_N(x)=\frac{a_0}{2}+\sum_{k=1}^{N}
\!\left[a_k\cos\!\frac{2\pi k(x+7)}{19}
       +b_k\sin\!\frac{2\pi k(x+7)}{19}\right]$$
""")
    print("=" * 65 + "\n")
