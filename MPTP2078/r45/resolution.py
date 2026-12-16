"""One certified resolution step on two explicitly supplied, universally closed clauses."""
from r45_unify import decode, frozen, normal
from r45_compiler import is_atom, sign, verify_record


def literals(graph):
    roots = [n for n in graph if not n.parents]
    if len(roots) != 1:
        raise ValueError("Expected one clause")
    node, path = roots[0], ()
    while node.name == "!":
        path += (len(node.children) - 1,)
        node = node.children[-1]

    def visit(current, position):
        if current.name == "|":
            for slot, child in enumerate(current.children):
                yield from visit(child, position + (slot,))
            return
        polarity = 1
        if current.name == "~":
            current = current.children[0]
            position += (0,)
            polarity = -1
        if not is_atom(current) or current.polarity != polarity:
            raise ValueError("Expected a disjunction of unambiguous signed atoms")
        yield position, current

    return dict(visit(node, path))


def resolvent(query, premise, record):
    """Return (sign, normalized atom) pairs. An empty list denotes the empty clause."""
    if record["relation"] != "complementary_literal" or not verify_record(query, premise, record):
        raise ValueError("Expected a replay-verified complementary record")
    substitution = dict(frozen(record["certificate"]["substitution"]))
    result = []
    for side, graph, field in (("Q", query, "source_path"), ("C", premise, "premise_path")):
        pivot = tuple(record["metadata"][field])
        clause = literals(graph)
        if pivot not in clause:
            raise ValueError("Pivot does not identify a literal of this clause")
        for path, node in clause.items():
            if path != pivot:
                result.append((sign(node), normal(decode(node, side, atom=True), substitution)))
    return result
