"""Exact computation of P(S_k <= d k) for the lattice walk with step law
nu{2} = 3/4, nu{-j} = 1/(j(j+1)(j+2)) (mean m = 1, left moments finite exactly
below 2), as a check of the rate k^{1-p+o(1)} in Lemma 2.5.

The walk can rise by at most 2 per step, so any path that goes below d k - 2k
ends below d k; such mass is absorbed and counted.  The remaining state space
is the integer window [d k - 2k, 2k].  Convolutions use FFT; the script also
compares with a direct convolution for small k.
The one-big-jump prediction is k P -> 1/(2 (m-d)^2), since
P(X <= -y) ~ 1/(2 y^2).
Output: data/one_big_jump_dp.txt
"""
import sys
import numpy as np
from scipy.signal import fftconvolve


def prob(k, d, direct=False):
    lo = int(np.floor(d * k - 2 * k))      # absorb strictly below lo
    hi = 2 * k
    n = hi - lo + 1
    J = n + 2                               # jumps larger than the window go straight to absorption
    j = np.arange(1, J + 1, dtype=float)
    dj = 1.0 / (j * (j + 1) * (j + 2))
    tail_beyond = 0.25 - dj.sum()           # mass of jumps of size > J (exact total 1/4)
    # kernel for downward jumps: index i corresponds to displacement -(J - i)
    ker = dj[::-1]
    v = np.zeros(n); v[0 - lo] = 1.0        # start at 0
    absorbed = 0.0
    for _ in range(k):
        up = np.zeros(n); up[2:] = 0.75 * v[:-2]
        lost_up = 0.75 * v[-2:].sum()       # cannot happen (positions <= 2k after k steps), kept as a check
        conv = (np.convolve(v, ker) if direct else fftconvolve(v, ker))
        # conv index c corresponds to position index c - J
        down = np.zeros(n)
        seg = conv[J:J + n]
        down[:len(seg)] = seg
        down_abs = conv[:J].sum() + tail_beyond * v.sum()
        down_abs = max(down_abs, 0.0)
        absorbed += down_abs
        v = np.clip(up + down, 0.0, None)
        assert lost_up < 1e-12  # only FFT round-off can sit there
    pos = np.arange(lo, hi + 1)
    return absorbed + v[pos <= d * k].sum()


lines = []
for k in [50, 100]:
    a, b = prob(k, 0.5), prob(k, 0.5, direct=True)
    lines.append("check fft vs direct, k=%d d=0.5: %.15e %.15e" % (k, a, b))
for d in [0.5, 0.0]:
    pred = 1 / (2 * (1 - d) ** 2)
    for k in [100, 200, 400, 800, 1600]:
        P = prob(k, d)
        lines.append("d=%.1f k=%5d  P=%.6e  k*P=%.4f  (one-big-jump limit %.3f)" % (d, k, P, k * P, pred))
txt = "\n".join(lines) + "\n"
sys.stdout.write(txt)
open(sys.argv[1] if len(sys.argv) > 1 else "data/one_big_jump_dp.txt", "w").write(txt)
