"""Least-child tail of the Pareto-Poisson example.

nu = (3/4) delta_d + (1/4) law(-Y), P(Y > y) = y^{-beta} (y >= 1), Poisson
offspring with intensity e^{t x} nu(dx).  The intensity of children below -y is
I(y) = (1/4) int_y^inf e^{-t s} beta s^{-beta-1} ds and theta(y) = 1 - e^{-I(y)}.
Checks theta(y) e^{t y} y^{beta+1} -> beta/(4t).  1 - e^{-I} is computed with
expm1 (a naive evaluation underflows for large y).
Output: data/pareto_poisson_tail.txt
"""
import sys
import mpmath as mp

mp.mp.dps = 40
out = []
for t, beta in [(1, 1.5), (1, 2.5), (2, 1.5), (0.5, 3.0)]:
    t = mp.mpf(t); beta = mp.mpf(beta)
    for y in [50, 500, 5000]:
        y = mp.mpf(y)
        # int_y^inf e^{-ts} s^{-beta-1} ds = t^beta Gamma(-beta, t y)
        I = beta / 4 * t ** beta * mp.gammainc(-beta, t * y)
        th = -mp.expm1(-I)
        out.append("t=%s beta=%s y=%5d: theta e^{ty} y^{beta+1} = %s   beta/(4t) = %s"
                   % (mp.nstr(t, 3), mp.nstr(beta, 3), int(y),
                      mp.nstr(th * mp.e ** (t * y) * y ** (beta + 1), 8), mp.nstr(beta / (4 * t), 8)))
txt = "\n".join(out) + "\n"
sys.stdout.write(txt)
open(sys.argv[1] if len(sys.argv) > 1 else "data/pareto_poisson_tail.txt", "w").write(txt)
