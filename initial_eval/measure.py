import numpy as np
from common import load, crops, mask, chi, sat, LIGHTS

a = load()
for name, (cx, cy) in LIGHTS.items():
    X, Y = crops(a, cx, cy)
    # 0.7 is a sanity check that the numbers don't hinge on the 0.5 cutoff
    for frac in (0.5, 0.7):
        m = mask(X, frac)
        x, y = X[m], Y[m]
        d = np.abs(chi(y) - chi(x)).sum(-1).mean()
        print(f"{name:30s} frac={frac} |S|={m.sum():3d} peak={X.max(-1).max():.2f} "
              f"D={d:.4f} chiX={chi(x).mean(0).round(3)} chiY={chi(y).mean(0).round(3)} "
              f"S {sat(x).mean():.3f}->{sat(y).mean():.3f} "
              f"any>=.95 {(x >= .95).any(-1).mean():.2f}->{(y >= .95).any(-1).mean():.2f} "
              f"all>=.95 {(x >= .95).all(-1).mean():.2f}->{(y >= .95).all(-1).mean():.2f}")
