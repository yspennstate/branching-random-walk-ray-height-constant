"""Parameter arithmetic of the proofs.
(a) min over kappa of m kappa + (q-2)/(t kappa) equals 2 sqrt(m (q-2)/t)  (upper bound, (4)).
(b) The floor iteration b_0 = 0, b_{j+1} = D/(a - b_j) of Section 3: number of
    steps before b_j >= a, e.g. a = 2, D = 1.01 (t = m = 1, p - 1 close to 1).
(c) Without the iteration (b = 0 only) the first-moment argument reaches only
    a < sqrt(m (p-1)/t), the constant implicit in the source's Section 6.1.
Output: data/kappa_floor.txt
"""
import sys
import math
import numpy as np

lines = []
for (t, m, q) in [(1.0, 1.0, 4.0), (0.7, 2.3, 3.5), (2.0, 0.4, 6.0)]:
    kap = np.exp(np.linspace(-8, 8, 2_000_001))
    f = m * kap + (q - 2) / (t * kap)
    lines.append("t=%.2f m=%.2f q=%.2f: grid min %.8f  formula 2sqrt(m(q-2)/t) = %.8f"
                 % (t, m, q, f.min(), 2 * math.sqrt(m * (q - 2) / t)))
for (a, D) in [(2.0, 1.01), (2.0, 1.1), (2.0, 1.5), (1.9, 1.0)]:
    b, j = 0.0, 0
    while b < a:
        b = D / (a - b); j += 1
    lines.append("floor iteration a=%.2f D=%.2f (a^2/4=%.4f): b_j >= a after %d steps (b_j = %.4f)"
                 % (a, D, a * a / 4, j, b))
# fixed point check: for D <= a^2/4 the iteration converges to a fixed point below a
a, D = 2.0, 0.99
b = 0.0
for _ in range(10000):
    b = D / (a - b)
lines.append("a=2, D=0.99 < a^2/4: iteration converges to %.6f < a (fixed point %.6f)"
             % (b, (a - math.sqrt(a * a - 4 * D)) / 2))
txt = "\n".join(lines) + "\n"
sys.stdout.write(txt)
open(sys.argv[1] if len(sys.argv) > 1 else "data/kappa_floor.txt", "w").write(txt)
