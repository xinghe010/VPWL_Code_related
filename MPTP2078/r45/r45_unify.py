"""Finite first-order terms. The producer and trace interpreter use separate worklists."""
from collections import deque


def decode(node, side, atom=False):
    if node.kind == 0:
        if atom or node.children:
            raise ValueError("Expected a variable leaf")
        name = f"bound:{node.id}" if node.quantifer is not None else f"free:{node.name}"
        return ("v", side + ":" + name)
    if node.kind not in (1, 2, 6) or (not atom and node.kind == 6):
        raise ValueError("Expected a first-order symbol")
    name = "=" if node.kind == 6 else node.name
    return ("f", ("atom:" if atom else "term:") + name,
            tuple(decode(child, side) for child in node.children))


def normal(term, subst):
    if term[0] == "v":
        if term[1] in subst:
            return normal(subst[term[1]], subst)
        return term
    return term[0], term[1], tuple(normal(t, subst) for t in term[2])


def occurs(variable, term):
    return term == variable or (term[0] == "f" and any(occurs(variable, t) for t in term[2]))


def images(subst):
    return [(name, normal(value, subst)) for name, value in sorted(subst.items())]


def unify(left, right):
    pending = deque([(left, right)])
    subst, trace = {}, []
    while pending:
        s, t = pending.popleft()
        s, t = normal(s, subst), normal(t, subst)
        if s == t:
            trace.append(("delete",))
            continue
        if s[0] == "f" and t[0] == "v":
            trace.append(("orient",))
            s, t = t, s
        if s[0] == "v":
            if occurs(s, t):
                return None
            subst[s[1]] = t
            trace.append(("bind", s[1], t))
        elif s[1] == t[1] and len(s[2]) == len(t[2]):
            trace.append(("decompose", s[1], len(s[2])))
            pending.extend(zip(s[2], t[2]))
        else:
            return None
    return {"trace": trace, "substitution": images(subst)}


def frozen(value):
    """Handle both JSON arrays and the producer's native tuples."""
    if isinstance(value, (tuple, list)):
        return tuple(frozen(x) for x in value)
    if type(value) not in (int, str):
        raise ValueError("Invalid trace field")
    return value


def replay(left, right, certificate):
    if set(certificate) != {"trace", "substitution"}:
        return False
    work = deque([(left, right)])
    bindings = {}
    oriented = False
    for event in frozen(certificate["trace"]):
        if not work:
            return False
        a, b = work.popleft()
        a, b = normal(a, bindings), normal(b, bindings)
        if event == ("orient",):
            if a[0] != "f" or b[0] != "v":
                return False
            work.appendleft((b, a))
            oriented = True
            continue
        if a == b:
            if event != ("delete",):
                return False
        elif a[0] == "v":
            if event != ("bind", a[1], b) or occurs(a, b):
                return False
            bindings[a[1]] = b
        else:
            if b[0] != "f" or a[1] != b[1] or len(a[2]) != len(b[2]):
                return False
            if event != ("decompose", a[1], len(a[2])):
                return False
            for j in range(len(a[2])):
                work.append((a[2][j], b[2][j]))
        oriented = False
    return (not work and not oriented and frozen(certificate["substitution"]) == tuple(images(bindings))
            and normal(left, bindings) == normal(right, bindings))
