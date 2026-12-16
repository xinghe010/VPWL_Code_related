import re


EDGE_TYPE_BINDER = 0
EDGE_TYPE_OPERATOR = 1
EDGE_TYPE_GROUP = 2
EDGE_TYPE_ANCHOR = 3
EDGE_TYPE_IDENTIFIER = 4
EDGE_TYPE_OTHER = 5
N_EDGE_TYPES = 6

NODE_KIND_IDENTIFIER = 0
NODE_KIND_BINDER = 1
NODE_KIND_OPERATOR = 2
NODE_KIND_GROUP = 3
NODE_KIND_ANCHOR = 4
NODE_KIND_OTHER = 5

BINDER_TOKENS = {"\u2200", "\u2203", "fun", "\u03bb", "\u03a0", "\u03a3"}
OPERATOR_TOKENS = {"\u22a2", ":", ":=", "\u2192", "\u2194", "\u2227", "\u2228", "\u00ac", "=", "\u2260", "=>", "<=", ">=", "<", ">", "+", "-", "*", "/"}
GROUP_START = {"(": ")", "[": "]", "{": "}"}
GROUP_END = {")", "]", "}"}
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*|\u2115|\u2124|\u211a|\u211d")


def parent_edge_type(name):
    if name in BINDER_TOKENS:
        return EDGE_TYPE_BINDER
    if name in OPERATOR_TOKENS:
        return EDGE_TYPE_OPERATOR
    if name in GROUP_START or name in GROUP_END:
        return EDGE_TYPE_GROUP
    if name in {"STATE", "GOAL", "HYP", "PREMISE"}:
        return EDGE_TYPE_ANCHOR
    if IDENT_RE.fullmatch(name):
        return EDGE_TYPE_IDENTIFIER
    return EDGE_TYPE_OTHER


def node_kind_from_name(name):
    if name in BINDER_TOKENS:
        return NODE_KIND_BINDER
    if name in OPERATOR_TOKENS:
        return NODE_KIND_OPERATOR
    if name in GROUP_START or name in GROUP_END:
        return NODE_KIND_GROUP
    if name in {"STATE", "GOAL", "HYP", "PREMISE"}:
        return NODE_KIND_ANCHOR
    if IDENT_RE.fullmatch(name):
        return NODE_KIND_IDENTIFIER
    return NODE_KIND_OTHER


class Node:
    id = 0

    def __init__(self, name):
        self.id = Node.id
        self.name = name
        self.children = []
        self.parents = []
        self.kind = node_kind_from_name(name)
        self.is_literal_root = False
        self.scope_depth = 0
        self.section = None
        Node.id += 1

    @classmethod
    def reset_id(cls):
        cls.id = 0


TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_'.]*|\u2115|\u2124|\u211a|\u211d|\u2200|\u2203|\u03bb|\u03a0|\u03a3|\u22a2|:=|\u2192|\u2194|\u2227|\u2228|\u00ac|=|\u2260|<=|>=|[()\[\]{}:,]"
)


def tokenize(text):
    return TOKEN_RE.findall(text)


class Graph:
    def __init__(self, text, kind="state", rename=False):
        Node.reset_id()
        self.graph = []
        if kind == "state":
            self._build_state_graph(text)
        else:
            self._build_premise_graph(text)
        self._assign_scope_and_literal_flags()

    def __iter__(self):
        return self.graph.__iter__()

    def __getitem__(self, idx):
        return self.graph[idx]

    def __len__(self):
        return len(self.graph)

    def _add(self, name, parent=None, section=None):
        node = Node(name)
        node.section = section
        if parent is not None:
            node.parents.append(parent)
            parent.children.append(node)
            node.scope_depth = parent.scope_depth + (1 if parent.name in BINDER_TOKENS or parent.name in GROUP_START else 0)
            if section is None:
                node.section = parent.section
        self.graph.append(node)
        return node

    def _parse_expression(self, expr_text, anchor):
        tokens = tokenize(expr_text)
        stack = [anchor]
        for tok in tokens:
            if tok in GROUP_START:
                group = self._add(tok, stack[-1], section=anchor.section)
                stack.append(group)
            elif tok in GROUP_END:
                self._add(tok, stack[-1], section=anchor.section)
                if len(stack) > 1:
                    stack.pop()
            else:
                self._add(tok, stack[-1], section=anchor.section)

    def _build_state_graph(self, text):
        state_root = self._add("STATE", section="state")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in lines:
            if "\u22a2" in line:
                _, goal = line.split("\u22a2", 1)
                goal_anchor = self._add("GOAL", state_root, section="goal")
                self._parse_expression(goal, goal_anchor)
            elif ":" in line:
                _, expr = line.split(":", 1)
                hyp_anchor = self._add("HYP", state_root, section="hyp")
                self._parse_expression(expr, hyp_anchor)
            else:
                misc_anchor = self._add("HYP", state_root, section="hyp")
                self._parse_expression(line, misc_anchor)

    def _build_premise_graph(self, text):
        premise_root = self._add("PREMISE", section="premise")
        header = text
        for marker in (" := ", ":= ", " by ", "\nby", "where"):
            pos = header.find(marker)
            if pos >= 0:
                header = header[:pos]
                break
        lines = [line.strip() for line in header.splitlines() if line.strip()]
        for line in lines:
            self._parse_expression(line, premise_root)

    def _assign_scope_and_literal_flags(self):
        for node in self.graph:
            if node.section in {"goal", "hyp", "premise"} and node.parents:
                parent = node.parents[0]
                node.is_literal_root = parent.name in {"GOAL", "HYP", "PREMISE"} and node.kind in {
                    NODE_KIND_IDENTIFIER,
                    NODE_KIND_OPERATOR,
                    NODE_KIND_BINDER,
                }
            else:
                node.is_literal_root = False
