"""R45 reference reconstruction. Graphs use the archived v7.2 node convention."""
from collections import defaultdict
from r45_unify import decode, frozen, replay, unify

REL_NAMES = ("exact_match", "same_predicate", "same_functor", "unifiable",
             "complementary_literal", "same_scope", "equality_lhs", "equality_rhs")
STRICT_IDS = (3, 4, 6, 7)
WEIGHTS = (1.0, 0.8, 0.7, 1.0, 1.25, 0.25, 1.0, 1.0)


def is_term(node):
    # Binder declarations and Boolean formulas are not term occurrences.
    return (node.kind in (0, 1, 2) and not node.is_literal_root
            and node.name not in ("$true", "$false")
            and any(parent.kind in (2, 6) for parent in node.parents))


def is_atom(node):
    return node.kind in (2, 6) and node.is_literal_root


def sign(node):
    return -node.polarity if node.name == "!=" else node.polarity


def paths(graph):
    def descend(node, prefix):
        yield node, prefix
        for k, child in enumerate(node.children):
            if node.kind == 3 and child.kind == 0 and child.quantifer is not None:
                continue
            yield from descend(child, prefix + (k,))
    for root in graph:
        if not root.parents:
            yield from descend(root, ())


def resolve(graph, path):
    roots = [n for n in graph if not n.parents]
    if len(roots) != 1:
        raise ValueError("A path requires one source root")
    node = roots[0]
    for slot in path:
        if type(slot) is not int or slot < 0:
            raise ValueError("Invalid argument position")
        child = node.children[slot]
        if node.kind == 3 and child.kind == 0 and child.quantifer is not None:
            raise ValueError("A binder declaration is not a term occurrence")
        node = child
    return node


def verify_relation(left, right, i, j, relation, metadata, certificate):
    """Reconstruct operands from the source graphs and replay without calling unify."""
    try:
        if type(i) is not int or type(j) is not int or min(i, j) < 0:
            return False
        a, b = left[i], right[j]
        if a.id != i or b.id != j or not isinstance(metadata, dict):
            return False
        for key, graph, node in (("source_path", left, a), ("premise_path", right, b)):
            if key in metadata and resolve(graph, metadata[key]) is not node:
                return False
        if relation in (3, 4):
            atom = is_atom(a) and is_atom(b)
            if not atom and not (is_term(a) and is_term(b)):
                return False
            if relation == 3 and metadata["domain"] != ("atom" if atom else "term"):
                return False
            if relation == 4:
                if not atom or sign(a) * sign(b) != -1:
                    return False
                if metadata.get("polarity_Q", sign(a)) != sign(a) or metadata.get("polarity_C", sign(b)) != sign(b):
                    return False
            return replay(decode(a, "Q", atom), decode(b, "C", atom), certificate)
        if relation not in (6, 7):
            return False
        source = metadata["equality_formula"]
        if source == "Q":
            eq, target, graph, other = a, b, right, "C"
        elif source == "C":
            eq, target, graph, other = b, a, left, "Q"
        else:
            return False
        if not (is_atom(eq) and eq.kind == 6 and eq.name in ("=", "!=") and
                len(eq.children) == 2 and sign(eq) == 1 and is_term(target) and target.kind != 0):
            return False
        side = relation - 6
        target_key = "source_path" if other == "Q" else "premise_path"
        if target_key in metadata and frozen(metadata[target_key]) != frozen(metadata["target_path"]):
            return False
        if (metadata["selected_side"] != ("lhs", "rhs")[side] or
                metadata["equality_root"] != eq.id or metadata["target_root"] != target.id or
                metadata["target_formula"] != other or metadata["equality_polarity"] != 1 or
                metadata.get("equality_symbol", eq.name) != eq.name or
                resolve(graph, metadata["target_path"]) is not target or
                frozen(metadata["remaining_term"]) != decode(eq.children[1-side], source)):
            return False
        return replay(decode(eq.children[side], source), decode(target, other), certificate)
    except (KeyError, ValueError, IndexError, TypeError, AttributeError, RecursionError):
        return False


def verify_record(left, right, record):
    """Require both endpoint paths on newly emitted certificates."""
    try:
        metadata = record["metadata"]
        if "source_path" not in metadata or "premise_path" not in metadata:
            return False
        return verify_relation(left, right, record["source_node"], record["target_node"],
                               REL_NAMES.index(record["relation"]), metadata, record["certificate"])
    except (KeyError, TypeError, ValueError):
        return False


def candidates(left_terms, right_terms):
    index = defaultdict(list)
    for row in right_terms:
        term = row[1]
        index[None if term[0] == "v" else (term[1], len(term[2]))].append(row)
    for node, term in left_terms:
        if term[0] == "v":
            matches = right_terms
        else:
            matches = index[None] + index[(term[1], len(term[2]))]
        for target, other in matches:
            yield node, term, target, other


def exhaustive(left_terms, right_terms):
    for a, s in left_terms:
        for b, t in right_terms:
            yield a, s, b, t


def groups(left, right):
    def collect(graph):
        entries = defaultdict(list)
        for node in graph:
            entries[0, node.name].append(node.id)
            if node.kind == 2:
                entries[1 if node.is_literal_root else 2, node.name, len(node.children)].append(node.id)
            entries[5, getattr(node, "scope_depth", 0)].append(node.id)
        return entries
    q, p = collect(left), collect(right)
    return [(k[0], q[k], p[k]) for k in q if k in p]


def compile_pair(left, right, keep_records=False, *, enumerate_all=False):
    propose = exhaustive if enumerate_all else candidates
    records, edges = [], []
    occurrences = [list(paths(g)) for g in (left, right)]
    primary = []
    for items in occurrences:
        first = {}
        for node, path in items:
            first.setdefault(node.id, path)
        primary.append(first)

    def emit(a, b, relation, metadata, certificate):
        metadata.update(source_path=primary[0][a.id], premise_path=primary[1][b.id])
        if "target_path" in metadata:
            path_key = "source_path" if metadata["target_formula"] == "Q" else "premise_path"
            metadata[path_key] = metadata["target_path"]
        record = dict(relation=REL_NAMES[relation], source_node=a.id, target_node=b.id,
                      metadata=metadata, certificate=certificate)
        if not verify_record(left, right, record):
            raise ValueError("Compiler generated an invalid witness")
        edges.append((a.id, b.id, relation, WEIGHTS[relation]))
        if keep_records:
            records.append(record)

    for atom, eligible in [(False, is_term), (True, is_atom)]:
        q = [(n, decode(n, "Q", atom)) for n in left if eligible(n)]
        p = [(n, decode(n, "C", atom)) for n in right if eligible(n)]
        for a, s, b, t in propose(q, p):
            cert = unify(s, t)
            if cert is not None:
                emit(a, b, 3, dict(domain="atom" if atom else "term"), cert)
                if atom and sign(a) * sign(b) == -1:
                    emit(a, b, 4, dict(polarity_Q=sign(a), polarity_C=sign(b)), cert)

    for graph, source, other, positions in [(left, "Q", "C", occurrences[1]),
                                             (right, "C", "Q", occurrences[0])]:
        eqs = [n for n in graph if n.kind == 6 and is_atom(n) and sign(n) == 1]
        if not eqs:
            continue
        targets = [((n, path), decode(n, other)) for n, path in positions if is_term(n) and n.kind != 0]
        for side in (0, 1):
            selected = [(n, decode(n.children[side], source)) for n in eqs]
            for eq, s, (node, path), t in propose(selected, targets):
                cert = unify(s, t)
                if cert is None:
                    continue
                meta = dict(equality_formula=source, equality_root=eq.id, equality_symbol=eq.name,
                            equality_polarity=1, selected_side=("lhs", "rhs")[side],
                            remaining_term=decode(eq.children[1-side], source),
                            target_formula=other, target_root=node.id, target_path=path)
                a, b = (eq, node) if source == "Q" else (node, eq)
                emit(a, b, 6 + side, meta, cert)
    return dict(records=records, edges=edges, groups=groups(left, right))
