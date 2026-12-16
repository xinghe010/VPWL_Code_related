import torch

from .graph import NODE_KIND_BINDER, NODE_KIND_IDENTIFIER, NODE_KIND_OPERATOR


REL_EXACT = 0
REL_SAME_HEAD = 1
REL_SAME_NAMESPACE = 2
REL_LOCAL_HYP_BRIDGE = 3
REL_BINDER_COMPAT = 4
REL_SAME_SCOPE = 5

REL_NAMES = (
    "exact_match",
    "same_head_symbol",
    "same_namespace",
    "local_hyp_bridge",
    "binder_compatible",
    "same_scope",
)


def _node_groups(graph, predicate, key_fn):
    groups = {}
    for node in graph:
        if not predicate(node):
            continue
        groups.setdefault(key_fn(node), []).append(node.id)
    return groups


def _append_shared_factors(
    state_groups,
    premise_groups,
    relation_type,
    value,
    factor_node_s,
    factor_slot_s,
    factor_node_t,
    factor_slot_t,
    factor_rel,
    factor_weight,
):
    common_keys = sorted(state_groups.keys() & premise_groups.keys(), key=str)
    for key in common_keys:
        slot = len(factor_rel)
        state_nodes = state_groups[key]
        premise_nodes = premise_groups[key]
        factor_node_s.extend(state_nodes)
        factor_slot_s.extend([slot] * len(state_nodes))
        factor_node_t.extend(premise_nodes)
        factor_slot_t.extend([slot] * len(premise_nodes))
        factor_rel.append(relation_type)
        factor_weight.append(float(value))


def build_cross_graph_factors(state_graph, premise_graph):
    """Factor symbolic bicliques without materializing their Cartesian edges.

    Each slot represents one shared symbolic key. Node-to-slot memberships are
    linear in graph size, while an explicit relation can contain a quadratic
    number of node pairs.
    """
    factor_node_s, factor_slot_s = [], []
    factor_node_t, factor_slot_t = [], []
    factor_rel, factor_weight = [], []

    def add(state_groups, premise_groups, relation_type, value):
        _append_shared_factors(
            state_groups,
            premise_groups,
            relation_type,
            value,
            factor_node_s,
            factor_slot_s,
            factor_node_t,
            factor_slot_t,
            factor_rel,
            factor_weight,
        )

    all_nodes = lambda node: True
    identifiers = lambda node: node.kind == NODE_KIND_IDENTIFIER
    binders = lambda node: node.kind == NODE_KIND_BINDER

    add(
        _node_groups(state_graph, all_nodes, lambda node: node.name),
        _node_groups(premise_graph, all_nodes, lambda node: node.name),
        REL_EXACT,
        1.0,
    )
    add(
        _node_groups(state_graph, all_nodes, lambda node: node.scope_depth),
        _node_groups(premise_graph, all_nodes, lambda node: node.scope_depth),
        REL_SAME_SCOPE,
        0.2,
    )
    add(
        _node_groups(state_graph, binders, lambda node: 0),
        _node_groups(premise_graph, binders, lambda node: 0),
        REL_BINDER_COMPAT,
        0.75,
    )
    add(
        _node_groups(state_graph, identifiers, lambda node: namespace_root(node.name)),
        _node_groups(premise_graph, identifiers, lambda node: namespace_root(node.name)),
        REL_SAME_NAMESPACE,
        0.45,
    )

    hyp_identifiers = {node.name for node in hyp_nodes(state_graph)}
    state_identifiers = [node.id for node in state_graph if identifiers(node)]
    bridged_premises = [
        node.id
        for node in premise_graph
        if identifiers(node) and node.name in hyp_identifiers
    ]
    if state_identifiers and bridged_premises:
        add(
            {"local_hyp": state_identifiers},
            {"local_hyp": bridged_premises},
            REL_LOCAL_HYP_BRIDGE,
            0.9,
        )

    state_head_ids = {node.id for node in goal_head_nodes(state_graph)}
    premise_head_ids = {node.id for node in premise_head_nodes(premise_graph)}
    head_predicate_s = lambda node: node.id in state_head_ids
    head_predicate_t = lambda node: node.id in premise_head_ids
    # 0.7 namespace component plus a 0.4 exact-name bonus recovers the
    # original 1.1 exact-head weight without enumerating individual pairs.
    add(
        _node_groups(state_graph, head_predicate_s, lambda node: namespace_root(node.name)),
        _node_groups(premise_graph, head_predicate_t, lambda node: namespace_root(node.name)),
        REL_SAME_HEAD,
        0.7,
    )
    add(
        _node_groups(state_graph, head_predicate_s, lambda node: node.name),
        _node_groups(premise_graph, head_predicate_t, lambda node: node.name),
        REL_SAME_HEAD,
        0.4,
    )

    if not factor_rel:
        factor_node_s = [0]
        factor_slot_s = [0]
        factor_node_t = [0]
        factor_slot_t = [0]
        factor_rel = [REL_SAME_SCOPE]
        factor_weight = [0.0]

    return (
        torch.tensor(factor_node_s, dtype=torch.long),
        torch.tensor(factor_slot_s, dtype=torch.long),
        torch.tensor(factor_node_t, dtype=torch.long),
        torch.tensor(factor_slot_t, dtype=torch.long),
        torch.tensor(factor_rel, dtype=torch.long),
        torch.tensor(factor_weight, dtype=torch.float),
    )


def namespace_root(name: str) -> str:
    if "." in name:
        return name.split(".")[0]
    return name


def goal_head_nodes(graph):
    return [node for node in graph if node.section == "goal" and node.is_literal_root]


def hyp_nodes(graph):
    return [node for node in graph if node.section == "hyp" and node.kind == NODE_KIND_IDENTIFIER]


def premise_head_nodes(graph):
    return [node for node in graph if node.section == "premise" and node.is_literal_root]


def build_cross_graph_edges(state_graph, premise_graph):
    src, dst, rel, weight = [], [], [], []

    goal_heads = goal_head_nodes(state_graph)
    premise_heads = premise_head_nodes(premise_graph)
    hyp_identifiers = {node.name for node in hyp_nodes(state_graph)}

    def add_edge(i, j, relation_type, value):
        src.append(i)
        dst.append(j)
        rel.append(relation_type)
        weight.append(float(value))

    for snode in state_graph:
        for pnode in premise_graph:
            if snode.name == pnode.name:
                add_edge(snode.id, pnode.id, REL_EXACT, 1.0)
            if snode.scope_depth == pnode.scope_depth:
                add_edge(snode.id, pnode.id, REL_SAME_SCOPE, 0.2)
            if snode.kind == NODE_KIND_BINDER and pnode.kind == NODE_KIND_BINDER:
                add_edge(snode.id, pnode.id, REL_BINDER_COMPAT, 0.75)
            if snode.kind == NODE_KIND_IDENTIFIER and pnode.kind == NODE_KIND_IDENTIFIER:
                if namespace_root(snode.name) == namespace_root(pnode.name):
                    add_edge(snode.id, pnode.id, REL_SAME_NAMESPACE, 0.45)
                if pnode.name in hyp_identifiers:
                    add_edge(snode.id, pnode.id, REL_LOCAL_HYP_BRIDGE, 0.9)

    for gnode in goal_heads:
        for pnode in premise_heads:
            if gnode.name == pnode.name:
                add_edge(gnode.id, pnode.id, REL_SAME_HEAD, 1.1)
            elif namespace_root(gnode.name) == namespace_root(pnode.name):
                add_edge(gnode.id, pnode.id, REL_SAME_HEAD, 0.7)

    if not src:
        src, dst, rel, weight = [0], [0], [REL_SAME_SCOPE], [0.0]

    return (
        torch.tensor([src, dst], dtype=torch.long),
        torch.tensor(rel, dtype=torch.long),
        torch.tensor(weight, dtype=torch.float),
    )
