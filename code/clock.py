"""The block clock of Lemma 2.2: H_i = h(r_i), h(r) = sqrt(r log r),
k_i = floor(kappa H_i), r_{i+1} = r_i + k_i.  Prints the ratio
sum_{j<i} log H_j / (H_i / kappa), which tends to 1, at r_i ~ 10^6 ... 10^15,
together with the heuristic 1 + (log log r - 1)/log r for the ratio of increments.
Output: data/clock.txt
"""
import sys
import math

lines = []
for kappa in [0.5, 1.0, 2.0]:
    r = 10.0  # r_0
    S = 0.0
    targets = [10 ** e for e in (6, 9, 12, 15)]
    ti = 0
    while ti < len(targets):
        H = math.sqrt(r * math.log(r))
        if r >= targets[ti]:
            L = math.log(r)
            lines.append("kappa=%.1f r=%.3e i-th ratio sum log H_j/(H_i/kappa) = %.4f   1+(loglog r-1)/log r = %.4f"
                         % (kappa, r, S / (H / kappa), 1 + (math.log(L) - 1) / L))
            ti += 1
        S += math.log(H)
        r += math.floor(kappa * H)
txt = "\n".join(lines) + "\n"
sys.stdout.write(txt)
open(sys.argv[1] if len(sys.argv) > 1 else "data/clock.txt", "w").write(txt)
