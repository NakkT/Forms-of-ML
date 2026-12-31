"""Runs the trained networks: plain Python, the same math PyTorch does in networks/.

The page runs these in the browser (app.py), and build.py uses them for the shaded maps.
"""

import math

SHADES = 60  # the shaded maps are 60 by 60


def linear(W, b, x):
    result = []
    for row, s in zip(W, b):
        for weight, value in zip(row, x):
            s += weight * value
        result.append(s)
    return result


def tanh(x):
    return [math.tanh(v) for v in x]


def relu(x):
    return [max(0, v) for v in x]


def leaky(x):
    return [v if v > 0 else 0.2 * v for v in x]


def sig(v):
    return 1 / (1 + math.exp(-v))


def add(a, b):
    return [v + w for v, w in zip(a, b)]


def top(a):
    return a.index(max(a))


def softmax(x):
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def feedforward(P, x):
    a = tanh(linear(P[0], P[1], x))
    b = tanh(linear(P[2], P[3], a))
    return [x, a, b, [sig(linear(P[4], P[5], b)[0])]]


def convolutional(P, img):  # img: 64 values, 0 to 1
    maps = []
    for f, weights in enumerate(P[0]):
        k = weights[0]
        out = []
        for c in range(36):
            s = P[1][f]
            for i in range(9):
                s += k[i // 3][i % 3] * img[(c // 6 + i // 3) * 8 + c % 6 + i % 3]
            out.append(s)
        maps.append(out)
    pools = [[max(0, *[m[(c // 3) * 12 + (c % 3) * 2 + o] for o in (0, 1, 6, 7)]) for c in range(9)] for m in maps]
    return maps, pools, softmax(linear(P[2], P[3], [v for p in pools for v in p]))


def recurrent(W, ids, wipe_at=-1):
    """For each letter: (memory, chances of the next letter)."""
    h = [0] * 24
    steps = []
    for t, letter in enumerate(ids):
        if t == wipe_at:
            h = [0] * 24
        x = [1 if i == letter else 0 for i in range(27)]
        h = tanh(add(linear(W["read.weight"], W["read.bias"], x), linear(W["remember.weight"], W["remember.bias"], h)))
        steps.append((h, softmax(linear(W["predict.weight"], W["predict.bias"], h))))
    return steps


def encode(P, x):
    return linear(P[2], P[3], tanh(linear(P[0], P[1], x)))


def decode(P, c):
    return [sig(v) for v in linear(P[6], P[7], tanh(linear(P[4], P[5], c)))]


def generate(P, z):
    return linear(P[4], P[5], tanh(linear(P[2], P[3], tanh(linear(P[0], P[1], z)))))


def detect(P, x):
    return sig(linear(P[10], P[11], leaky(linear(P[8], P[9], leaky(linear(P[6], P[7], x)))))[0])


def transformer(W, ids):
    """(embedded words, attention weights, chances of each answer)."""
    def layer(name, x):
        return linear(W[name + ".weight"], W[name + ".bias"], x)

    x = [add(W["word.weight"][word], W["place.weight"][i]) for i, word in enumerate(ids)]
    queries = [layer("attend.query", r) for r in x]
    keys = [layer("attend.key", r) for r in x]
    values = [layer("attend.value", r) for r in x]
    weights = [softmax([sum([a * b for a, b in zip(q, k)]) / 4 for k in keys]) for q in queries]
    y = [[number + sum([w * values[j][d] for j, w in enumerate(weights[i])]) for d, number in enumerate(r)]
         for i, r in enumerate(x)]
    z = [add(r, layer("think.2", relu(layer("think.0", r)))) for r in y]
    return x, weights, softmax(layer("answer", z[-1]))


def shading(chance):
    """The chance at every spot of a shaded map, one byte each. chance(u, v) takes places from 0 to 1."""
    return bytes([int(chance((i % SHADES + 0.5) / SHADES, (i // SHADES + 0.5) / SHADES) * 255 + 0.5)
                  for i in range(SHADES * SHADES)])


def feedforward_shading(P):
    return shading(lambda u, v: feedforward(P, [u * 2 - 1, 1 - v * 2])[3][0])


def detective_shading(P):
    return shading(lambda u, v: detect(P, [(u * 400 - 200) / 125, (200 - v * 400) / 125]))
