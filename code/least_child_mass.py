"""Tilted mass of a least-child drop, Lemma 4.1, for the Poisson lattice example
(t = 1, nu{-j} = 1/(j(j+1)(j+2))).  Y = minus the least displacement, with
P(Y >= j) = 1 - exp(-sum_{k>=j} e^{-k} d_k).  Computes
E[e^{Y}; L <= Y <= 2L] * L^2, which should approach
L^2 * int_L^{2L} s^{-3} ds = 3/8, i.e. order H^{1-q} with q = 3 (q > 3 allowed).
Output: data/least_child_mass.txt
"""
import sys
import mpmath as mp

mp.mp.dps = 50
d = lambda j: mp.mpf(1) / (j * (j + 1) * (j + 2))


def tail_int(j):
    return mp.nsum(lambda k: mp.e ** (-k) * d(k), [j, mp.inf])


lines = []
for L in [50, 200, 1000]:
    # P(Y = j) = P(Y >= j) - P(Y >= j+1) = exp(-I(j+1)) - exp(-I(j)) = exp(-I(j+1)) (1 - exp(-e^{-j} d_j))
    I_next = tail_int(2 * L + 1)
    tot = mp.mpf(0)
    for j in range(2 * L, L - 1, -1):
        pj = mp.e ** (-I_next) * (-mp.expm1(-mp.e ** (-j) * d(j)))
        tot += mp.e ** j * pj
        I_next += mp.e ** (-j) * d(j)
    lines.append("L=%5d: E[e^Y; L<=Y<=2L] L^2 = %s   (limit 3/8 = 0.375)" % (L, mp.nstr(tot * L * L, 8)))
txt = "\n".join(lines) + "\n"
sys.stdout.write(txt)
open(sys.argv[1] if len(sys.argv) > 1 else "data/least_child_mass.txt", "w").write(txt)
