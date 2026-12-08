"""Constants of the lattice example (t = m = 1).

nu{2} = 3/4, nu{-j} = d_j = 1/(j(j+1)(j+2)), j >= 1; Poisson offspring with
intensity e^{x} nu(dx).  Checks: total mass, mean, E_nu e^X, the minimal-root
property, the left moments, and theta(j) e^j j^3 -> e/(e-1).
Output: data/lattice_law.txt
"""
import sys
import mpmath as mp

mp.mp.dps = 40
out = []
d = lambda j: mp.mpf(1) / (j * (j + 1) * (j + 2))

mass_neg = mp.nsum(lambda j: d(j), [1, mp.inf])
mean_neg = mp.nsum(lambda j: j * d(j), [1, mp.inf])
out.append("sum_j d_j          = %s (exact 1/4)" % mp.nstr(mass_neg, 20))
out.append("sum_j j d_j        = %s (exact 1/2)" % mp.nstr(mean_neg, 20))
m = 2 * mp.mpf(3) / 4 - mean_neg
out.append("m = 3/2 - 1/2      = %s" % mp.nstr(m, 20))
Ee = mp.mpf(3) / 4 * mp.e ** 2 + mp.nsum(lambda j: mp.e ** (-j) * d(j), [1, mp.inf])
out.append("mu(R) = E_nu e^X   = %s (> 1: supercritical)" % mp.nstr(Ee, 12))
# phi(s) = log E_nu e^{(1-s)X}; for s>1 the series sum d_j e^{(s-1)j} diverges.
for s in [mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.99")]:
    val = mp.mpf(3) / 4 * mp.e ** (2 * (1 - s)) + mp.nsum(lambda j: d(j) * mp.e ** (-(1 - s) * j), [1, mp.inf])
    out.append("E_nu e^{(1-s)X} at s=%s: %s (> 1)" % (s, mp.nstr(val, 12)))
# left moments: sum j^p d_j finite iff p < 2
for p in [mp.mpf("1.5"), mp.mpf("1.9"), mp.mpf("1.99")]:
    val = mp.nsum(lambda j: j ** p * d(j), [1, mp.inf])
    out.append("sum j^%s d_j = %s" % (p, mp.nstr(val, 12)))
# least-child tail of the Poisson construction:
# theta(j) = 1 - exp(-sum_{k>=j} e^{-k} d_k)
for J in [10, 100, 1000, 10000]:
    I = mp.nsum(lambda k: mp.e ** (-k) * d(k), [J, mp.inf])
    th = -mp.expm1(-I)
    out.append("theta(%d) e^%d %d^3 = %s" % (J, J, J, mp.nstr(th * mp.e ** J * J ** 3, 12)))
out.append("limit e/(e-1)      = %s" % mp.nstr(mp.e / (mp.e - 1), 12))
out.append("Corollary 1.2: a_1 = 2 sqrt(m(beta-1)/t) with beta=2, t=m=1 gives 2")
txt = "\n".join(out) + "\n"
sys.stdout.write(txt)
open(sys.argv[1] if len(sys.argv) > 1 else "data/lattice_law.txt", "w").write(txt)
