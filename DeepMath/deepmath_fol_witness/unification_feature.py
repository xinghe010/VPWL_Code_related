"""Typed cross-formula relation payloads for the public LPWL core.

Strict relations are checked pairwise with symbolic algorithms. Similarity
relations are equality joins over deterministic node keys and can therefore be
executed without materialising their biclique edges.

The complete serialized substitution trace and independent replayer described
in the manuscript are not distributed in this anonymous partial appendix.
"""

import re
from collections import defaultdict

import torch

from .graph import (
    NODE_KIND_CONSTANT,
    NODE_KIND_CONNECTIVE,
    NODE_KIND_EQUAL,
    NODE_KIND_FUNCTOR,
    NODE_KIND_NEGATIVE,
    NODE_KIND_QUANTIFIER,
    NODE_KIND_VARIABLE,
)
from .method_contract import (
    REL_COMPLEMENT,
    REL_EQUALITY_REWRITE,
    REL_EXACT,
    REL_NAMES,
    REL_SAME_FUNC,
    REL_SAME_PRED,
    REL_SAME_SCOPE,
    REL_UNIFIABLE,
    RELATION_WEIGHTS,
    SIM_RELATIONS,
    SIM_RELATION_SET,
    STRICT_RELATIONS,
    STRICT_RELATION_SET,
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
        return (
            isinstance(other, Func)
            and self.name == other.name
            and self.args == other.args
        )

    def __hash__(self):
        return hash(("F", self.name, self.args))


VAR_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

TERM_NODE_KINDS = frozenset({
    NODE_KIND_VARIABLE,
    NODE_KIND_CONSTANT,
    NODE_KIND_FUNCTOR,
    NODE_KIND_EQUAL,
})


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
    """Robinson unification with consistent bindings and occurs-check."""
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
        result = dict(substitution)
        result[t1.name] = t2
        return result
    if isinstance(t2, Var):
        if _occurs(t2, t1, substitution):
            return None
        result = dict(substitution)
        result[t2.name] = t1
        return result
    if isinstance(t1, Func) and isinstance(t2, Func):
        if t1.name != t2.name or len(t1.args) != len(t2.args):
            return None
        result = substitution
        for left, right in zip(t1.args, t2.args):
            result = _unify(left, right, result)
            if result is None:
                return None
        return result
    return None


def node_to_term(node, variable_namespace=""):
    if node.kind == NODE_KIND_VARIABLE:
        # A graph variable node is shared by all co-referent occurrences. Its
        # node id therefore provides a stable identity within one formula.
        name = f"{variable_namespace}{node.id}" if variable_namespace else node.name
        return Var(name)
    if node.kind in (NODE_KIND_FUNCTOR, NODE_KIND_EQUAL) and node.children:
        return Func(
            node.name,
            [node_to_term(child, variable_namespace) for child in node.children],
        )
    return Const(node.name)


def _eligible_term_node(node):
    return node.kind in TERM_NODE_KINDS


def _standardized_terms(conj_graph, prem_graph, standardize_apart):
    if standardize_apart:
        conj_namespace, prem_namespace = "q:", "p:"
    else:
        conj_namespace = prem_namespace = ""
    conj_terms = {
        node.id: node_to_term(node, conj_namespace)
        for node in conj_graph
        if _eligible_term_node(node)
    }
    prem_terms = {
        node.id: node_to_term(node, prem_namespace)
        for node in prem_graph
        if _eligible_term_node(node)
    }
    return conj_terms, prem_terms


def _term_signature(term):
    if isinstance(term, Const):
        return "const", term.name, 0
    if isinstance(term, Func):
        return "func", term.name, len(term.args)
    return None


def _node_groups(graph, predicate, key_fn):
    groups = defaultdict(list)
    for node in graph:
        if predicate(node):
            groups[key_fn(node)].append(node.id)
    return groups


def _shared_group_pairs(left_groups, right_groups):
    for key in sorted(left_groups.keys() & right_groups.keys(), key=str):
        yield key, left_groups[key], right_groups[key]


def _normalized_symbol(node):
    return "VAR" if node.kind == NODE_KIND_VARIABLE else node.name


def _local_role(node):
    if node.is_literal_root:
        return "literal"
    if node.kind == NODE_KIND_VARIABLE:
        return "variable"
    if node.kind == NODE_KIND_FUNCTOR:
        return "term_functor"
    if node.kind == NODE_KIND_EQUAL:
        return "equality"
    if node.kind == NODE_KIND_QUANTIFIER:
        return "quantifier"
    if node.kind == NODE_KIND_CONNECTIVE:
        return "connective"
    if node.kind == NODE_KIND_NEGATIVE:
        return "negation"
    return "constant"


def _exact_key(node):
    return (
        node.kind,
        _normalized_symbol(node),
        len(node.children),
        node.polarity if node.is_literal_root else 0,
        _local_role(node),
    )


def _scope_key(node):
    # This is a structural compatibility cue, not a quantifier theorem.
    return (node.scope_depth, node.kind, int(node.is_literal_root))


def _similarity_groups(conj_graph, prem_graph):
    literal_heads = lambda node: node.is_literal_root and node.kind in {
        NODE_KIND_FUNCTOR,
        NODE_KIND_EQUAL,
    }
    inner_functors = lambda node: (
        node.kind == NODE_KIND_FUNCTOR and not node.is_literal_root
    )
    all_nodes = lambda node: True
    specs = (
        (all_nodes, _exact_key, REL_EXACT),
        (
            literal_heads,
            lambda node: (node.name, len(node.children)),
            REL_SAME_PRED,
        ),
        (
            inner_functors,
            lambda node: (node.name, len(node.children)),
            REL_SAME_FUNC,
        ),
        (all_nodes, _scope_key, REL_SAME_SCOPE),
    )
    for predicate, key_fn, relation in specs:
        left = _node_groups(conj_graph, predicate, key_fn)
        right = _node_groups(prem_graph, predicate, key_fn)
        yield left, right, relation, RELATION_WEIGHTS[relation]


def _indexed_unifiable_pairs(conj_graph, prem_graph, conj_terms, prem_terms):
    conj_nodes = [node for node in conj_graph if node.id in conj_terms]
    prem_nodes = [node for node in prem_graph if node.id in prem_terms]
    conj_variables = [node for node in conj_nodes if isinstance(conj_terms[node.id], Var)]
    prem_variables = [node for node in prem_nodes if isinstance(prem_terms[node.id], Var)]
    conj_nonvariables = [node for node in conj_nodes if node not in conj_variables]
    prem_nonvariables = [node for node in prem_nodes if node not in prem_variables]

    # Standardization apart makes a variable from one formula fresh with
    # respect to every term in the other formula, so these pairs cannot fail
    # the occurs-check.
    for cnode in conj_variables:
        for pnode in prem_nodes:
            yield cnode.id, pnode.id
    for cnode in conj_nonvariables:
        for pnode in prem_variables:
            yield cnode.id, pnode.id

    conj_buckets = defaultdict(list)
    prem_buckets = defaultdict(list)
    for node in conj_nonvariables:
        signature = _term_signature(conj_terms[node.id])
        if signature is not None:
            conj_buckets[signature].append(node)
    for node in prem_nonvariables:
        signature = _term_signature(prem_terms[node.id])
        if signature is not None:
            prem_buckets[signature].append(node)
    for signature in sorted(conj_buckets.keys() & prem_buckets.keys(), key=str):
        for cnode in conj_buckets[signature]:
            for pnode in prem_buckets[signature]:
                if _unify(conj_terms[cnode.id], prem_terms[pnode.id]) is not None:
                    yield cnode.id, pnode.id


def _indexed_complementary_pairs(conj_graph, prem_graph, conj_terms, prem_terms):
    premise_literals = defaultdict(list)
    for node in prem_graph:
        if node.is_literal_root and node.polarity in {-1, 1} and node.id in prem_terms:
            premise_literals[(node.name, len(node.children), node.polarity)].append(node)
    for node in conj_graph:
        if not node.is_literal_root or node.polarity not in {-1, 1}:
            continue
        if node.id not in conj_terms:
            continue
        key = (node.name, len(node.children), -node.polarity)
        for other in premise_literals[key]:
            if _unify(conj_terms[node.id], prem_terms[other.id]) is not None:
                yield node.id, other.id


def _rewrite_target_buckets(graph, terms):
    buckets = defaultdict(list)
    for node in graph:
        if node.id not in terms or node.is_literal_root:
            continue
        term = terms[node.id]
        if isinstance(term, Var):
            continue
        signature = _term_signature(term)
        if signature is not None:
            buckets[signature].append(node)
    return buckets


def _equality_sides(graph, terms):
    for node in graph:
        if (
            node.kind == NODE_KIND_EQUAL
            and node.is_literal_root
            and node.polarity == 1
            and len(node.children) == 2
        ):
            for child in node.children:
                term = terms.get(child.id)
                if term is not None and not isinstance(term, Var):
                    yield child, term


def _indexed_equality_rewrite_pairs(conj_graph, prem_graph, conj_terms, prem_terms):
    """Yield candidate equality-side/target pairs in both directions."""
    premise_targets = _rewrite_target_buckets(prem_graph, prem_terms)
    for equality_side, side_term in _equality_sides(conj_graph, conj_terms):
        for target in premise_targets.get(_term_signature(side_term), ()):
            if _unify(side_term, prem_terms[target.id]) is not None:
                yield equality_side.id, target.id

    conjecture_targets = _rewrite_target_buckets(conj_graph, conj_terms)
    for equality_side, side_term in _equality_sides(prem_graph, prem_terms):
        for target in conjecture_targets.get(_term_signature(side_term), ()):
            if _unify(conj_terms[target.id], side_term) is not None:
                yield target.id, equality_side.id


def _empty_edges():
    return (
        torch.empty((2, 0), dtype=torch.long),
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.float),
    )


def build_strict_edges(conj_graph, prem_graph, standardize_apart=True):
    conj_terms, prem_terms = _standardized_terms(
        conj_graph, prem_graph, standardize_apart
    )
    rows = []
    rows.extend(
        (left, right, REL_UNIFIABLE, RELATION_WEIGHTS[REL_UNIFIABLE])
        for left, right in _indexed_unifiable_pairs(
            conj_graph, prem_graph, conj_terms, prem_terms
        )
    )
    rows.extend(
        (left, right, REL_COMPLEMENT, RELATION_WEIGHTS[REL_COMPLEMENT])
        for left, right in _indexed_complementary_pairs(
            conj_graph, prem_graph, conj_terms, prem_terms
        )
    )
    rows.extend(
        (left, right, REL_EQUALITY_REWRITE, RELATION_WEIGHTS[REL_EQUALITY_REWRITE])
        for left, right in _indexed_equality_rewrite_pairs(
            conj_graph, prem_graph, conj_terms, prem_terms
        )
    )
    if not rows:
        return _empty_edges()
    src, dst, rel, weight = zip(*rows)
    return (
        torch.tensor([src, dst], dtype=torch.long),
        torch.tensor(rel, dtype=torch.long),
        torch.tensor(weight, dtype=torch.float),
    )


def build_indexed_cross_graph_edges(conj_graph, prem_graph, standardize_apart=True):
    """Materialise all strict and similarity edges for the exact reference."""
    edge_index, edge_type, edge_weight = build_strict_edges(
        conj_graph, prem_graph, standardize_apart=standardize_apart
    )
    # Unit tests use a list-backed torch stub; production uses real tensors.
    # Keeping the conversion local preserves one reference implementation for
    # both environments without changing the constructed relation multiset.
    as_list = lambda value: value.tolist() if hasattr(value, "tolist") else list(value)
    src = as_list(edge_index[0])
    dst = as_list(edge_index[1])
    rel = as_list(edge_type)
    weight = as_list(edge_weight)
    for left_groups, right_groups, relation, value in _similarity_groups(
        conj_graph, prem_graph
    ):
        for _, left_nodes, right_nodes in _shared_group_pairs(left_groups, right_groups):
            for left in left_nodes:
                for right in right_nodes:
                    src.append(left)
                    dst.append(right)
                    rel.append(relation)
                    weight.append(value)
    if not src:
        return _empty_edges()
    return (
        torch.tensor([src, dst], dtype=torch.long),
        torch.tensor(rel, dtype=torch.long),
        torch.tensor(weight, dtype=torch.float),
    )


def build_exact_join_witness(conj_graph, prem_graph, standardize_apart=True):
    """Keep strict edges explicit and encode every similarity biclique as a slot."""
    join_node_s, join_slot_s = [], []
    join_node_t, join_slot_t = [], []
    join_rel, join_weight = [], []
    for left_groups, right_groups, relation, value in _similarity_groups(
        conj_graph, prem_graph
    ):
        for _, left_nodes, right_nodes in _shared_group_pairs(left_groups, right_groups):
            slot = len(join_rel)
            join_node_s.extend(left_nodes)
            join_slot_s.extend([slot] * len(left_nodes))
            join_node_t.extend(right_nodes)
            join_slot_t.extend([slot] * len(right_nodes))
            join_rel.append(relation)
            join_weight.append(value)

    strict_index, strict_type, strict_weight = build_strict_edges(
        conj_graph, prem_graph, standardize_apart=standardize_apart
    )
    return {
        "join_node_s": torch.tensor(join_node_s, dtype=torch.long),
        "join_slot_s": torch.tensor(join_slot_s, dtype=torch.long),
        "join_node_t": torch.tensor(join_node_t, dtype=torch.long),
        "join_slot_t": torch.tensor(join_slot_t, dtype=torch.long),
        "join_rel": torch.tensor(join_rel, dtype=torch.long),
        "join_weight": torch.tensor(join_weight, dtype=torch.float),
        "strict_edge_index": strict_index,
        "strict_edge_type": strict_type,
        "strict_edge_weight": strict_weight,
        # Compatibility aliases used by older audit/export utilities.
        "residual_edge_index": strict_index,
        "residual_edge_type": strict_type,
        "residual_edge_weight": strict_weight,
    }


# Backward-compatible name for historical callers. The final code always uses
# the indexed implementation above rather than the old Cartesian builder.
build_cross_graph_edges = build_indexed_cross_graph_edges
