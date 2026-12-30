"""Fibonacci Levin-Wen model on two hexagons sharing an edge, eight outer legs.

For every labelling x of the legs compare the traces of the plaquette projectors on H(x) with
    sum_b dim Hom(x, F b) * dim Hom_Z(b, I(1)^(2-|T|)),
where b runs over the four simple objects of the centre and I(1) = 1x1 + txt.
Usage: python check_fib.py
"""
import itertools
import math

PHI = (1 + math.sqrt(5)) / 2
DIM = (1.0, PHI)          # labels 0 = 1, 1 = tau
D2 = 1 + PHI ** 2
FACES = ((0, 1, 2), (0, 4, 5), (1, 3, 5), (2, 3, 4))


def ok(a, b, c):
    return a + b + c != 1


def tet(edges):
    """Tetrahedral 6j symbol of the Fibonacci category, faces as in FACES."""
    if any(not ok(*(edges[i] for i in f)) for f in FACES):
        return 0.0
    for z in range(6):
        if edges[z] == 0:
            pairs = [[edges[i] for i in f if i != z] for f in FACES if z in f]
            return 1.0 / math.sqrt(DIM[pairs[0][0]] * DIM[pairs[1][0]])
    return -1.0 / PHI ** 2


# internal edges: m, a1..a5 (first hexagon), b1..b5 (second); legs x0..x3 (first), x4..x7 (second)
NAMES = ["m", "a1", "a2", "a3", "a4", "a5", "b1", "b2", "b3", "b4", "b5"]
E = {n: i for i, n in enumerate(NAMES)}
# a plaquette is a cycle of edges i_0..i_5; vertex k lies between i_{k-1} and i_k and carries a third edge
PLAQ_A = (["m", "a1", "a2", "a3", "a4", "a5"], [("e", "b5"), ("e", "b1"), ("x", 0), ("x", 1), ("x", 2), ("x", 3)])
PLAQ_B = (["m", "b1", "b2", "b3", "b4", "b5"], [("e", "a5"), ("e", "a1"), ("x", 4), ("x", 5), ("x", 6), ("x", 7)])
# order of the legs list: vertex k of the cycle (k = 0 is the vertex before m, k = 1 the vertex after m)
VERTICES = [("m", ("e", "a5"), ("e", "b5")), ("m", ("e", "a1"), ("e", "b1"))]
VERTICES += [("a%d" % k, ("e", "a%d" % (k + 1)), ("x", k - 1)) for k in range(1, 5)]
VERTICES += [("b%d" % k, ("e", "b%d" % (k + 1)), ("x", k + 3)) for k in range(1, 5)]


def val(ref, state, x):
    return state[E[ref[1]]] if ref[0] == "e" else x[ref[1]]


def basis(x):
    out = []
    for state in itertools.product((0, 1), repeat=len(NAMES)):
        if all(ok(state[E[v[0]]], val(v[1], state, x), val(v[2], state, x)) for v in VERTICES):
            out.append(state)
    return out


TABLE = {}
for key in itertools.product((0, 1), repeat=6):   # (e, i_prev, i, s, j, j_prev)
    e, ip, i, s, j, jp = key
    v = math.sqrt(DIM[i] * DIM[j]) * tet((e, ip, i, s, j, jp))
    if v:
        TABLE[key] = v


def plaquette(plaq, x, states, index):
    """Matrix of B_p = sum_s d_s / D^2 B_p^s as a list of sparse columns."""
    cycle, third = plaq
    ids = [E[n] for n in cycle]
    cols = []
    for state in states:
        col = {}
        i = [state[k] for k in ids]
        e = [val(third[k], state, x) for k in range(6)]
        for s in (0, 1):
            # build j_0 .. j_5 one edge at a time, dropping zero factors early
            partial = [((j0,), DIM[s] / D2) for j0 in (0, 1)]
            for k in range(1, 6):
                grown = []
                for j, amp in partial:
                    for jk in (0, 1):
                        f = TABLE.get((e[k], i[k - 1], i[k], s, jk, j[-1]))
                        if f:
                            grown.append((j + (jk,), amp * f))
                partial = grown
            for j, amp in partial:
                f = TABLE.get((e[0], i[5], i[0], s, j[0], j[5]))
                if not f:
                    continue
                new = list(state)
                for k, pos in enumerate(ids):
                    new[pos] = j[k]
                row = index[tuple(new)]
                col[row] = col.get(row, 0.0) + amp * f
        cols.append(col)
    return cols


def apply(a, vec):
    out = {}
    for c, v in vec.items():
        for r, w in a[c].items():
            out[r] = out.get(r, 0.0) + v * w
    return out


def mult_x(x):
    """(dim Hom(x, 1), dim Hom(x, tau))."""
    one, tau = 1, 0
    for label in x:
        if label:
            one, tau = tau, one + tau
    return one, tau


def formula(x, filled):
    one, tau = mult_x(x)
    hom_fb = {"11": one, "t1": tau, "1t": tau, "tt": one + tau}
    power = {0: {"11": 1}, 1: {"11": 1, "tt": 1}, 2: {"11": 2, "t1": 1, "1t": 1, "tt": 3}}[2 - filled]
    return sum(hom_fb[b] * n for b, n in power.items())


def main():
    worst_trace = worst_proj = worst_herm = worst_comm = 0.0
    total_dim = 0
    for x in itertools.product((0, 1), repeat=8):
        states = basis(x)
        total_dim += len(states)
        if not states:
            assert formula(x, 0) == 0
            continue
        index = {s: n for n, s in enumerate(states)}
        a = plaquette(PLAQ_A, x, states, index)
        b = plaquette(PLAQ_B, x, states, index)
        n = len(states)
        tr = {
            0: float(n),
            "A": sum(a[c].get(c, 0.0) for c in range(n)),
            "B": sum(b[c].get(c, 0.0) for c in range(n)),
        }
        tr["AB"] = sum(apply(a, b[c]).get(c, 0.0) for c in range(n))
        for key, filled in ((0, 0), ("A", 1), ("B", 1), ("AB", 2)):
            worst_trace = max(worst_trace, abs(tr[key] - formula(x, filled)))
        for c in range(n):
            for m in (a, b):
                sq = apply(m, m[c])
                worst_proj = max([worst_proj] + [abs(sq.get(r, 0.0) - m[c].get(r, 0.0)) for r in set(sq) | set(m[c])])
                worst_herm = max([worst_herm] + [abs(w - m[r].get(c, 0.0)) for r, w in m[c].items()])
            ab, ba = apply(a, b[c]), apply(b, a[c])
            worst_comm = max([worst_comm] + [abs(ab.get(r, 0.0) - ba.get(r, 0.0)) for r in set(ab) | set(ba)])
    print("boundary labellings: 256, total dimension %d" % total_dim)
    print("max |B_p^2 - B_p|  %.2e" % worst_proj)
    print("max |B_p - B_p^*|  %.2e" % worst_herm)
    print("max |[B_A, B_B]|   %.2e" % worst_comm)
    print("max |trace - sector formula| over x and T  %.2e" % worst_trace)


main()
