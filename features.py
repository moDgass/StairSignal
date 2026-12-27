"""Deterministic features from one 128 x 6 sensor window at a time."""
import numpy as np

HZ = 50
LENGTH = 128


def extract(windows):
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (LENGTH, 6) or not np.isfinite(x).all():
        raise ValueError("Expected finite [windows,128,6] input")
    a, gyro = x[:, :, :3], x[:, :, 3:]
    am = np.linalg.norm(a, axis=2)
    gm = np.linalg.norm(gyro, axis=2)
    # Local gravity direction is estimated within the completed window.
    gravity = a.mean(axis=1)
    unit = gravity / np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), 1e-8)
    vertical = np.einsum("ijk,ik->ij", a, unit)
    horizontal = np.sqrt(np.maximum(0, am**2 - vertical**2))
    channels = np.concatenate([x, np.stack([am, gm, vertical, horizontal], axis=2)], axis=2)
    center = channels - channels.mean(axis=1, keepdims=True)
    spread = center.std(axis=1)
    z = center / np.maximum(spread[:, None, :], 1e-8)
    deriv = np.diff(channels, axis=1)
    q05, q50, q95 = np.quantile(channels, [.05,.5,.95], axis=1)
    blocks = [
        # Baseline uses only these four orientation-independent quantities.
        np.column_stack([am.mean(axis=1), am.std(axis=1), gm.mean(axis=1), gm.std(axis=1)]),
        channels.mean(axis=1), spread, q05, q50, q95, np.mean(abs(deriv),axis=1),
        deriv.std(axis=1), np.mean(z**3,axis=1), np.mean(z**4,axis=1),
    ]
    power = abs(np.fft.rfft(center * np.hanning(LENGTH)[None,:,None], axis=1))**2
    power[:,0] = 0
    power /= np.maximum(power.sum(axis=1, keepdims=True), 1e-12)
    freq = np.fft.rfftfreq(LENGTH, 1 / HZ)
    blocks += [freq[power.argmax(axis=1)], (power * freq[None,:,None]).sum(axis=1)]
    for start, end in ((0,1.4),(1.4,2.6),(2.6,5),(5,10),(10,26)):
        blocks.append(power[:,(freq >= start) & (freq < end),:].sum(axis=1))
    for lag in (10, 15, 20, 25, 30, 40, 50):
        blocks.append((z[:,lag:,:] * z[:,:-lag,:]).mean(axis=1))
    cross = np.einsum("ijk,ijl->ikl", z, z) / LENGTH
    i,j = np.triu_indices(z.shape[2], 1)
    blocks.append(cross[:,i,j])
    return np.column_stack(blocks)


def batch(windows):
    return np.vstack([extract(windows[i:i+128]) for i in range(0,len(windows),128)])
