import numpy as np
T2 = 2 * np.pi
grid = np.linspace(0, T2, 1440, endpoint=False)

def kde_reference(th, conc=60.0, frac=0.05):
    f = np.exp(conc * (np.cos(grid[:, None] - th[None, :]) - 1)).sum(1)
    mins = np.where((f <= np.roll(f, 1)) & (f < np.roll(f, -1)))[0]
    if len(mins) == 0:
        return 1, [float(grid[np.argmax(f)])]
    peaks = []
    for a, b in zip(mins, np.r_[mins[1:], mins[0]]):
        lo, hi = grid[a], grid[b]
        width = (hi - lo) % T2 if b != a else T2
        inside = ((th - lo) % T2) < width
        if inside.mean() >= frac:
            seg = (np.arange(a, a + ((b - a) % len(grid) or len(grid)))) % len(grid)
            peaks.append(float(grid[seg[np.argmax(f[seg])]]))
    return max(len(peaks), 1), sorted(peaks)

