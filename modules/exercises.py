def get_solved_exercises():
    return [
        {
            'id': 'ex1',
            'title': '1. Onda Cuadrada Simétrica (Señal PAR)',
            'description': 'Señal periódica de período T_0 = 4 con valor 1 en [-1, 1] y 0 en el resto.',
            'period': 4.0,
            'intervals': [
                {'t1': -2.0, 't2': -1.0, 'expr': '0'},
                {'t1': -1.0, 't2': 1.0, 'expr': '1'},
                {'t1': 1.0, 't2': 2.0, 'expr': '0'}
            ],
            'parity': 'PAR',
            'solution_latex': r"""
\textbf{1. Clasificación y Paridad:}
x(-t) = x(t) \implies \mathbf{Se\tilde{n}al\ PAR.} \quad \text{Por ende: } b_n = 0.

\textbf{2. Coeficientes de Fourier:}
a_0 = \frac{4}{T_0} \int_0^{T_0/2} x(t) dt = \frac{4}{4} \int_0^1 (1) dt = 1 \implies \frac{a_0}{2} = 0.5
a_n = \frac{4}{T_0} \int_0^{T_0/2} x(t) \cos(n \omega_0 t) dt = \int_0^1 \cos\left(\frac{n \pi t}{2}\right) dt = \frac{2}{n \pi} \sin\left(\frac{n \pi}{2}\right)
"""
        },
        {
            'id': 'ex2',
            'title': '2. Onda Diente de Sierra (Señal IMPAR)',
            'description': 'Señal periódica de período T_0 = 2 definida como x(t) = t en [-1, 1].',
            'period': 2.0,
            'intervals': [{'t1': -1.0, 't2': 1.0, 'expr': 't'}],
            'parity': 'IMPAR',
            'solution_latex': r"""
\textbf{1. Clasificación y Paridad:}
x(-t) = -t = -x(t) \implies \mathbf{Se\tilde{n}al\ IMPAR.} \quad \text{Por ende: } a_0 = 0, \quad a_n = 0.

\textbf{2. Coeficiente } b_n:
b_n = \frac{4}{T_0} \int_0^{T_0/2} x_i(t) \sin(n \omega_0 t) dt = 2 \int_0^1 t \sin(n \pi t) dt = \frac{2 (-1)^{n+1}}{n\pi}
"""
        },
        {
            'id': 'ex3',
            'title': '3. Pulso Rectangular Aperiódico (Transformada de Fourier)',
            'description': 'Pulso único de amplitud A = 1 en [-1, 1].',
            'period': float('inf'),
            'intervals': [{'t1': -1.0, 't2': 1.0, 'expr': '1'}],
            'parity': 'PAR',
            'solution_latex': r"""
F(\omega) = \int_{-1}^1 (1) e^{-j\omega t} dt = \frac{e^{j\omega} - e^{-j\omega}}{j\omega} = 2 \, \text{sinc}(\omega)
"""
        }
    ]
