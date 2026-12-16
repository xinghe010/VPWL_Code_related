"""v7_2 graph: DAG over FOL formulas with edge types and literal / scope metadata."""
import re

NEGATIVE_CONNECTIVE = {"~"}
BINARY_CONNECTIVE = {"=>", "<=>"}
ASSOC_CONNECTIVE = {"|", "&"}
QUANTIFIER = {"!", "?"}
EQUAL = {"=", "!="}
BOOL = {"$true", "$false"}
VARIABLE_PATTERN = re.compile(r"[A-Z][A-Z0-9_]*")
FUNCTOR_PATTERN = re.compile(r"[a-z0-9][a-z0-9_]*")

EDGE_TYPE_QUANTIFIER = 0
EDGE_TYPE_BINARY = 1
EDGE_TYPE_ASSOC = 2
EDGE_TYPE_NEG = 3
EDGE_TYPE_EQUAL = 4
EDGE_TYPE_FUNCTOR = 5
EDGE_TYPE_OTHER = 6
N_EDGE_TYPES = 7

NODE_KIND_VARIABLE = 0
NODE_KIND_CONSTANT = 1
NODE_KIND_FUNCTOR = 2
NODE_KIND_QUANTIFIER = 3
NODE_KIND_CONNECTIVE = 4
NODE_KIND_NEGATIVE = 5
NODE_KIND_EQUAL = 6


def parent_edge_type(name):
    if not isinstance(name, str):
        return EDGE_TYPE_OTHER
    if name in QUANTIFIER:
        return EDGE_TYPE_QUANTIFIER
    if name in BINARY_CONNECTIVE:
        return EDGE_TYPE_BINARY
    if name in ASSOC_CONNECTIVE:
        return EDGE_TYPE_ASSOC
    if name in NEGATIVE_CONNECTIVE:
        return EDGE_TYPE_NEG
    if name in EQUAL:
        return EDGE_TYPE_EQUAL
    if FUNCTOR_PATTERN.match(name) and name not in BOOL:
        return EDGE_TYPE_FUNCTOR
    return EDGE_TYPE_OTHER


def node_kind_from_name(name, parent=None):
    if name in QUANTIFIER:
        return NODE_KIND_QUANTIFIER
    if name in NEGATIVE_CONNECTIVE:
        return NODE_KIND_NEGATIVE
    if name in BINARY_CONNECTIVE or name in ASSOC_CONNECTIVE:
        return NODE_KIND_CONNECTIVE
    if name in EQUAL:
        return NODE_KIND_EQUAL
    if VARIABLE_PATTERN.match(name):
        return NODE_KIND_VARIABLE
    if FUNCTOR_PATTERN.match(name) and name not in BOOL:
        return NODE_KIND_FUNCTOR
    return NODE_KIND_CONSTANT


class Node:
    id = 0

    def __init__(self, name):
        self.id = Node.id
        self.name = name
        self.children = []
        self.parents = []
        self.quantifer = None
        self.quantified_variable = []
        self.scoped = []
        self.kind = node_kind_from_name(name)
        self.polarity = 1
        self.is_literal_root = False
        self.scope_depth = 0
        Node.id += 1

    @classmethod
    def rest_id(cls):
        cls.id = 0


class Graph:
    def __init__(self, formula, rename=False):
        self.graph = []
        self.id2subterm = {}
        self.convert(formula, rename)

    def __iter__(self):
        return self.graph.__iter__()

    def __getitem__(self, idx):
        return self.graph[idx]

    def __len__(self):
        return len(self.graph)

    def _add(self, name, parent):
        node = Node(name)
        if parent is not None:
            node.parents.append(parent)
            for scoped in parent.scoped:
                if scoped not in node.scoped:
                    node.scoped.append(scoped)
            if parent.name in QUANTIFIER:
                node.scoped.append(parent)
        self.graph.append(node)
        return node

    def create_quantifer_node(self, name, parent):
        return self._add(name, parent)

    def create_functor_node(self, name, parent):
        return self._add(name, parent)

    def create_connective_node(self, name, parent):
        return self._add(name, parent)

    def create_negative_node(self, name, parent):
        return self._add(name, parent)

    def create_variable_node(self, name, parent):
        assert parent is not None
        if parent.name in QUANTIFIER:
            variable = Node(name)
            variable.quantifer = parent
            variable.scoped.extend(parent.scoped)
            variable.scoped.append(parent)
            variable.kind = NODE_KIND_VARIABLE
            parent.quantified_variable.append(variable)
            self.graph.append(variable)
        else:
            variable = None
            # Lexical scoping resolves a shadowed name at the nearest binder.
            for node in reversed(parent.scoped):
                for child in node.children:
                    if child.name == name:
                        variable = child
                        break
                if variable is not None:
                    break
            if variable is None:
                variable = Node(name)
                variable.kind = NODE_KIND_VARIABLE
                self.graph.append(variable)
        variable.parents.append(parent)
        return variable

    def create_constant_node(self, name, parent):
        same = [node for node in self.graph if node.name == name and not node.children]
        if len(same) == 1:
            constant = same[0]
        else:
            constant = Node(name)
            constant.kind = node_kind_from_name(name)
            self.graph.append(constant)
        if parent is not None:
            constant.parents.append(parent)
            for scoped in parent.scoped:
                if scoped not in constant.scoped:
                    constant.scoped.append(scoped)
        return constant

    def merge_sub(self, formula, parent):
        for key in self.id2subterm:
            if self.id2subterm[key][0] == formula:
                previous = self.id2subterm[key][1]
                previous.parents.append(parent)
                return previous

    def check_variable(self, node):
        if VARIABLE_PATTERN.match(node.name):
            return True
        if not node.children:
            return False
        return any(self.check_variable(child) for child in node.children)

    def check_merge(self, formula, parent):
        for key in self.id2subterm:
            if self.id2subterm[key][0] == formula:
                previous = self.id2subterm[key][1]
                if not self.check_variable(previous):
                    return True
                if parent is not None and set(previous.scoped).issubset(set(parent.scoped)):
                    return True
                return False
        return False

    def formula_to_dense_graph(self, formula, parent=None):
        if isinstance(formula, str):
            if VARIABLE_PATTERN.match(formula):
                return self.create_variable_node(formula, parent)
            if FUNCTOR_PATTERN.match(formula) or formula in BOOL:
                return self.create_constant_node(formula, parent)

        if isinstance(formula[0], str) and formula[0] in QUANTIFIER and len(formula) == 3:
            if self.check_merge(formula, parent):
                return self.merge_sub(formula, parent)
            quantifier = self.create_quantifer_node(formula[0], parent)
            self.id2subterm[quantifier.id] = (formula, quantifier)
            for variable_name in formula[1]:
                variable_node = self.create_variable_node(variable_name, quantifier)
                quantifier.children.append(variable_node)
            sub = self.formula_to_dense_graph(formula[2], quantifier)
            quantifier.children.append(sub)
            return quantifier

        if isinstance(formula[0], str) and formula[0] in NEGATIVE_CONNECTIVE and len(formula) == 2:
            if self.check_merge(formula, parent):
                return self.merge_sub(formula, parent)
            negative = self.create_negative_node(formula[0], parent)
            self.id2subterm[negative.id] = (formula, negative)
            sub = self.formula_to_dense_graph(formula[1], negative)
            negative.children.append(sub)
            return negative

        if (isinstance(formula[1], str)
                and formula[1] in (BINARY_CONNECTIVE | ASSOC_CONNECTIVE | EQUAL)
                and len(formula) == 3):
            if self.check_merge(formula, parent):
                return self.merge_sub(formula, parent)
            connective = self.create_connective_node(formula[1], parent)
            self.id2subterm[connective.id] = (formula, connective)
            left = self.formula_to_dense_graph(formula[0], connective)
            right = self.formula_to_dense_graph(formula[2], connective)
            connective.children.extend([left, right])
            return connective

        if isinstance(formula[0], str) and FUNCTOR_PATTERN.match(formula[0]) and len(formula) == 2:
            if self.check_merge(formula, parent):
                return self.merge_sub(formula, parent)
            functor = self.create_functor_node(formula[0], parent)
            self.id2subterm[functor.id] = (formula, functor)
            for argument in formula[1]:
                argument_node = self.formula_to_dense_graph(argument, functor)
                functor.children.append(argument_node)
            return functor

    def _assign_scope_and_literal_flags(self):
        for node in self.graph:
            node.scope_depth = len(node.scoped)
            if node.kind in (NODE_KIND_FUNCTOR, NODE_KIND_EQUAL):
                parent_kinds = [parent.kind for parent in node.parents]
                node.is_literal_root = not any(kind in (NODE_KIND_FUNCTOR, NODE_KIND_EQUAL) for kind in parent_kinds)
            else:
                node.is_literal_root = False

    def _assign_polarity(self):
        roots = [node for node in self.graph if not node.parents]
        visited = set()

        def dfs(node, polarity):
            state = (node.id, polarity)
            if state in visited:
                return
            visited.add(state)
            if hasattr(node, "_polarities"):
                node._polarities.add(polarity)
            else:
                node._polarities = {polarity}
            for child_idx, child in enumerate(node.children):
                child_polarity = polarity
                if node.kind == NODE_KIND_NEGATIVE:
                    child_polarity = -polarity
                elif node.name == "=>" and child_idx == 0:
                    child_polarity = -polarity
                elif node.name == "<=>":
                    child_polarity = 0
                dfs(child, child_polarity)

        for root in roots:
            dfs(root, 1)
        for node in self.graph:
            pols = getattr(node, "_polarities", {1})
            if pols == {1}:
                node.polarity = 1
            elif pols == {-1}:
                node.polarity = -1
            else:
                node.polarity = 0
            if hasattr(node, "_polarities"):
                delattr(node, "_polarities")

    def convert(self, formula, rename):
        Node.rest_id()
        self.formula_to_dense_graph(formula)
        if rename:
            for node in self.graph:
                if VARIABLE_PATTERN.match(node.name):
                    node.name = "VAR"
        self._assign_scope_and_literal_flags()
        self._assign_polarity()
        return self.graph
