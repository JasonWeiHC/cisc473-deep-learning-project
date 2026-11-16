import numpy as np
from common import load

g = load().mean(2) * 255
ref = np.gradient(g[60:580, 30:970])[1]

# the panels have totally different brightness, so match gradients instead of pixel values
best = (-1, 0, 0)
for dy in range(-4, 5):
    for dx in range(990, 1004):
        tmp = np.gradient(g[60 + dy:580 + dy, 30 + dx:970 + dx])[1]
        c = np.corrcoef(ref.ravel(), tmp.ravel())[0, 1]
        if c > best[0]:
            best = (c, dx, dy)

print(f'best correlation {best[0]:.3f} at dx={best[1]}, dy={best[2]}')
