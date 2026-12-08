"""Arithmetic of the sibling family of Section 6 (t = m = 1), for s in {0, 1/2, 1}.

d_j = 1/(j(j+1)(j+2)), pi_j = e^{-j} d_j / j, K_j = floor(j^s), L_j = 2^{ceil(j^{3/2})},
b_j = (j - K_j)/(L_j - K_j).  Checks: P(six positive children) = 3e^2/4 - 5 in [0,1];
sum_j pi_j < 1; b_j in [0,1]; K_j + b_j (L_j - K_j) = j; tilted masses
(3e^2/4) e^{-2} = 3/4 and e^j pi_j j = d_j; theta(y) e^y y^4 stays bounded above
and below; the small-family intensity d_j (1-b_j) K_j / j times j^{1+beta_s},
beta_s = 3 - s, stays bounded above and below; the partial sums of
sum_j d_j (1 + j + log L_j) converge; and the large-family probability
sum_{j > H^{3/4}} pi_j b_j against 2^{-H^{9/8}}.
Exact rational/integer arithmetic where it matters (fractions), mpmath otherwise.
Output: data/siblings_check.txt
"""
import sys
import math
from fractions import Fraction as F
import mpmath as mp

mp.mp.dps = 60
lines = []
p6 = 3 * mp.e ** 2 / 4 - 5
lines.append("P(six children at +2) = 3e^2/4 - 5 = %s" % mp.nstr(p6, 15))
lines.append("tilted mass at +2: (5 + p6) e^{-2} = %s" % mp.nstr((5 + p6) * mp.e ** -2, 15))
d = lambda j: F(1, j * (j + 1) * (j + 2))
lines.append("sum pi_j = %s (< 1)" % mp.nstr(mp.nsum(lambda j: mp.e ** (-j) / (j * j * (j + 1) * (j + 2)), [1, mp.inf]), 12))


def K(j, s):
    # floor(j^s) computed exactly for s in {0, 1/2, 1}
    if s == 0:
        return 1
    if s == 1:
        return j
    return math.isqrt(j)


def Lj(j):
    return 2 ** math.ceil(j ** 1.5 - 1e-12) if abs(round(j ** 1.5) - j ** 1.5) > 1e-9 else 2 ** round(j ** 1.5)


for s in (0, F(1, 2), 1):
    ok = True
    lo_hi = []
    for j in range(1, 3001):
        k, L = K(j, s), Lj(j)
        b = F(j - k, L - k)
        ok &= (0 <= b <= 1) and (k + b * (L - k) == j) and k >= 1
        if j >= 10:
            beta = 3 - float(s)
            val = float(d(j) * (1 - b) * k / j) * j ** (1 + beta)
            lo_hi.append(val)
    lines.append("s=%s: b_j in [0,1], K_j>=1 and mean count = j for j<=3000: %s; "
                 "small-family intensity * j^{1+beta_s} over 10<=j<=3000 in [%.4f, %.4f]"
                 % (s, ok, min(lo_hi), max(lo_hi)))
# tilted mass at -j: e^j pi_j j = d_j (exact identity, check numerically)
err = max(abs(mp.e ** j * (mp.e ** (-j) * mp.mpf(1) / (j * j * (j + 1) * (j + 2))) * j - mp.mpf(1) / (j * (j + 1) * (j + 2))) for j in range(1, 200))
lines.append("max_j<200 |e^j pi_j j - d_j| = %s" % mp.nstr(err, 5))
# least-child tail theta(y) = sum_{j >= ceil y} pi_j ; theta(y) e^y y^4
for y in [10, 100, 1000, 10000]:
    th = mp.nsum(lambda j: mp.e ** (-j) / (j * j * (j + 1) * (j + 2)), [y, mp.inf])
    lines.append("theta(%d) e^%d %d^4 = %s  (-> e/(e-1) = %s)" % (y, y, y, mp.nstr(th * mp.e ** y * y ** 4, 10), mp.nstr(mp.e / (mp.e - 1), 10)))
# W log W series: sum d_j (1 + j + log L_j)
for J in [10 ** 3, 10 ** 4, 10 ** 5]:
    S = sum(float(F(1, j * (j + 1) * (j + 2))) * (1 + j + math.ceil(j ** 1.5) * math.log(2)) for j in range(1, J + 1))
    lines.append("partial sum_{j<=%d} d_j (1 + j + log L_j) = %.6f" % (J, S))
# large families: sum_{j > H^{3/4}} pi_j b_j  vs 2^{-H^{9/8}}
for H in [16, 64, 256]:
    j0 = int(math.floor(H ** 0.75)) + 1
    tot = mp.mpf(0)
    for j in range(j0, j0 + 400):
        k = j  # worst case K_j for the bound b_j <= j/(L_j - j) uses K_j >= 1; take K_j = 1 (s = 0)
        b = mp.mpf(j - 1) / (mp.mpf(2) ** math.ceil(j ** 1.5) - 1)
        tot += mp.e ** (-j) / (j * j * (j + 1) * (j + 2)) * b
    lines.append("H=%d: sum_{j>H^{3/4}} pi_j b_j (s=0) = %s ; 2^{-H^{9/8}} = %s"
                 % (H, mp.nstr(tot, 5), mp.nstr(mp.mpf(2) ** (-mp.mpf(H) ** (mp.mpf(9) / 8)), 5)))
lines.append("interval of Theorem 1.1 for this nu and theta: p<2, q>4: [2, 2 sqrt 2] = [2, %.6f]" % (2 * math.sqrt(2)))
for s in (0, 0.25, 0.5, 0.75, 1):
    lines.append("a_1(s) = 2 sqrt(2 - s) at s=%.2f: %.6f" % (s, 2 * math.sqrt(2 - s)))
txt = "\n".join(lines) + "\n"
sys.stdout.write(txt)
open(sys.argv[1] if len(sys.argv) > 1 else "data/siblings_check.txt", "w").write(txt)
