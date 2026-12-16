import re
from collections import defaultdict

import torch

from .graph import (
    NODE_KIND_EQUAL,
    NODE_KIND_FUNCTOR,
    NODE_KIND_VARIABLE,
)


class Term:
    __slots__ = ()


class Var(Term):
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __eq__(self, other):
        return isinstance(other, Var) and self.name == other.name

    def __hash__(self):
        return hash(("V", self.name))


class Const(Term):
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __eq__(self, other):
        return isinstance(other, Const) and self.name == other.name

    def __hash__(self):
        return hash(("C", self.name))


class Func(Term):
    __slots__ = ("name", "args")

    def __init__(self, name, args):
        self.name = name
        self.args = tuple(args)

    def __eq__(self, other):
        return isinstance(other, Func) and self.name == other.name and self.args == other.args

    def __hash__(self):
        return hash(("F", self.name, self.args))


VAR_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

REL_EXACT = 0
REL_SAME_PRED = 1
REL_SAME_FUNC = 2
REL_UNIFIABLE = 3
REL_COMPLEMENT = 4
REL_SAME_SCOPE = 5
REL_NAMES = (
    "exact_match",
    "same_predicate",
    "same_functor",
    "unifiable",
    "complementary_literal",
    "same_scope",
)


def _tokenize(text):
    return re.findall(r"[A-Za-z_$][A-Za-z0-9_]*|[().,]", text)


def _parse_term(tokens, pos):
    token = tokens[pos]
    if VAR_RE.match(token):
        return Var(token), pos + 1
    if pos + 1 < len(tokens) and tokens[pos + 1] == "(":
        name = token
        pos += 2
        args = []
        while pos < len(tokens) and tokens[pos] != ")":
            if tokens[pos] == ",":
                pos += 1
                continue
            arg, pos = _parse_term(tokens, pos)
            args.append(arg)
        pos = pos + 1 if pos < len(tokens) else pos
        return Func(name, args), pos
    return Const(token), pos + 1


def _occurs(variable, term, substitution):
    if isinstance(term, Var):
        if term.name == variable.name:
            return True
        if term.name in substitution:
            return _occurs(variable, substitution[term.name], substitution)
        return False
    if isinstance(term, Func):
        return any(_occurs(variable, arg, substitution) for arg in term.args)
    return False


def _unify(t1, t2, substitution=None):
    if substitution is None:
        substitution = {}
    if isinstance(t1, Var) and t1.name in substitution:
        return _unify(substitution[t1.name], t2, substitution)
    if isinstance(t2, Var) and t2.name in substitution:
        return _unify(t1, substitution[t2.name], substitution)
    if t1 == t2:
        return substitution
    if isinstance(t1, Var):
        if _occurs(t1, t2, substitution):
            return None
        substitution = dict(substitution)
        substitution[t1.name] = t2
        return substitution
    if isinstance(t2, Var):
        if _occurs(t2, t1, substitution):
            return None
        substitution = dict(substitution)
        substitution[t2.name] = t1
        return substitution
    if isinstance(t1, Func) and isinstance(t2, Func):
        if t1.name != t2.name or len(t1.args) != len(t2.args):
            return None
        for left, right in zip(t1.args, t2.args):
            substitution = _unify(left, right, substitution)
            if substitution is None:
                return None
        return substitution
    return None


def node_to_term(node):
    if node.kind == NODE_KIND_VARIABLE:
        return Var(node.name)
    if node.kind in (NODE_KIND_FUNCTOR, NODE_KIND_EQUAL) and node.children:
        return Func(node.name, [node_to_term(child) for child in node.children])
    return Const(node.name)


def build_cross_graph_edges(conj_graph, prem_graph):
    src, dst, rel, weight = [], [], [], []

    conj_literal_nodes = [node for node in conj_graph if node.is_literal_root]
    prem_literal_nodes = [node for node in prem_graph if node.is_literal_root]

    def add_edge(i, j, relation_type, value):
        src.append(i)
        dst.append(j)
        rel.append(relation_type)
        weight.append(float(value))

    conj_terms = {node.id: node_to_term(node) for node in conj_graph}
    prem_terms = {node.id: node_to_term(node) for node in prem_graph}

    for cnode in conj_graph:
        for pnode in prem_graph:
            if cnode.name == pnode.name:
                add_edge(cnode.id, pnode.id, REL_EXACT, 1.0)
            if cnode.kind == NODE_KIND_FUNCTOR and pnode.kind == NODE_KIND_FUNCTOR:
                if cnode.is_literal_root and pnode.is_literal_root and cnode.name == pnode.name:
                    add_edge(cnode.id, pnode.id, REL_SAME_PRED, 0.8)
                if (not cnode.is_literal_root) and (not pnode.is_literal_root) and cnode.name == pnode.name:
                    add_edge(cnode.id, pnode.id, REL_SAME_FUNC, 0.7)
            if cnode.scope_depth == pnode.scope_depth:
                add_edge(cnode.id, pnode.id, REL_SAME_SCOPE, 0.25)
            if _unify(conj_terms[cnode.id], prem_terms[pnode.id]) is not None:
                add_edge(cnode.id, pnode.id, REL_UNIFIABLE, 1.0)

    for cnode in conj_literal_nodes:
        for pnode in prem_literal_nodes:
            if cnode.name == pnode.name and cnode.polarity + pnode.polarity == 0:
                if _unify(conj_terms[cnode.id], prem_terms[pnode.id]) is not None:
                    add_edge(cnode.id, pnode.id, REL_COMPLEMENT, 1.25)

    if not src:
        src, dst, rel, weight = [0], [0], [REL_SAME_SCOPE], [0.0]

    return (
        torch.tensor([src, dst], dtype=torch.long),
        torch.tensor(rel, dtype=torch.long),
        torch.tensor(weight, dtype=torch.float),
    )
