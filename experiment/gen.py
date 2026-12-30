"""Synthetic two-view world: one hidden sheet (a,b), seen as a rolled scroll (X) and as a pointer dial (Y).

World 'curved':  X = scroll(a,b) + X-private junk + noise     (p = 12 sensors)
                 Y = dial(a,b) + Y-private junk + noise        (q = 8 sensors)
World 'linear':  X = A s + junk + noise ; Y = B s + junk + noise  (sanity control, same dims/noise)
The shared truth is s = (a, b) in [-1,1]^2. Each view also has 2 private latents (u for X, v for Y)
that the OTHER view knows nothing about.
"""
import safety  # noqa: F401  (caps threads before numpy loads)
import numpy as np

P_DIM, Q_DIM = 12, 8


def _orth(rng, rows, cols):
    q, _ = np.linalg.qr(rng.standard_normal((rows, cols)))
    return q[:, :cols]


def scroll(a, b):
    """View X, the rolled scroll. Sheet coordinate a is rolled up 1.5 turns into a spiral; b scales the radius of the
    roll (so neighbouring turns overlap in the x-y plane) and a third axis carries a's height so the map is one-to-one."""
    t = 1.5 * np.pi * (1 + a)
    r = (1 + 0.5 * b) * t
    return np.stack([r * np.cos(t) / 6, r * np.sin(t) / 6, 3 * a / 6 * 1.0], 1)


def dial(a, b):
    """View Y, the dial. b is read off as an angle (just under one turn), a as the radius of the pointer."""
    phi = 0.95 * np.pi * b
    r = 1 + 0.6 * a
    return np.stack([r * np.cos(phi), r * np.sin(phi)], 1)


def _priv(u):
    return np.stack([u[:, 0], u[:, 1], u[:, 0] * u[:, 1], np.sin(2 * u[:, 0])], 1)


def make_world(world, n, seed, noise=0.15, priv=0.8):
    """Returns dict X, Y, s(=a,b), u (X-private), v (Y-private), and the clean cores. Rotations depend on `seed_world`."""
    rng = np.random.default_rng(seed)
    # the rotations / mixing are a property of the *world* (seed // 1000), points are drawn with `seed`
    wrng = np.random.default_rng(10_000 + seed // 1000)
    Rx, Ry = _orth(wrng, P_DIM, 3), _orth(wrng, Q_DIM, 2)
    Ux, Uy = _orth(wrng, P_DIM, 4), _orth(wrng, Q_DIM, 4)
    Ax, Ay = wrng.standard_normal((P_DIM, 2)), wrng.standard_normal((Q_DIM, 2))
    a, b = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    s = np.stack([a, b], 1)
    u, v = rng.standard_normal((n, 2)), rng.standard_normal((n, 2))
    if world == "curved":
        cx, cy = scroll(a, b), dial(a, b)
        X = cx @ Rx.T
        Y = cy @ Ry.T
    elif world == "linear":
        cx, cy = s, s
        X = s @ Ax.T
        Y = s @ Ay.T
    else:
        raise ValueError(world)
    # equalise core scale so that private junk has a controlled relative size
    X = X / X.std() * 1.0
    Y = Y / Y.std() * 1.0
    X = X + priv * (_priv(u) @ Ux.T) / np.sqrt(4) + noise * rng.standard_normal((n, P_DIM))
    Y = Y + priv * (_priv(v) @ Uy.T) / np.sqrt(4) + noise * rng.standard_normal((n, Q_DIM))
    return dict(X=X, Y=Y, s=s, u=u, v=v, cx=cx, cy=cy)


def standardise(train, *others):
    m, sd = train.mean(0), train.std(0) + 1e-8
    return [(train - m) / sd] + [(o - m) / sd for o in others]
