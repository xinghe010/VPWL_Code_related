import re
import hashlib
from dataclasses import dataclass
from pathlib import Path


FORMULA_KINDS = {"fof"}
PREMISE_ROLES = {
    "axiom",
    "hypothesis",
    "lemma",
    "assumption",
    "definition",
    "plain",
}
CONJECTURE_ROLES = {"conjecture", "theorem"}


@dataclass(frozen=True)
class MPTPProblem:
    problem_name: str
    path: str
    conjecture_name: str
    conjecture_formula: str
    axioms: dict


def _strip_comments(text):
    output = []
    quote = None
    escaped = False
    line_comment = False
    block_comment = False
    index = 0
    while index < len(text):
        char = text[index]
        nxt = text[index + 1] if index + 1 < len(text) else ""
        if line_comment:
            if char == "\n":
                line_comment = False
                output.append(char)
            index += 1
            continue
        if block_comment:
            if char == "*" and nxt == "/":
                block_comment = False
                index += 2
            else:
                index += 1
            continue
        if quote:
            output.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            output.append(char)
            index += 1
            continue
        if char == "%":
            line_comment = True
            index += 1
            continue
        if char == "/" and nxt == "*":
            block_comment = True
            index += 2
            continue
        output.append(char)
        index += 1
    return "".join(output)


def split_tptp_statements(text):
    text = _strip_comments(text)
    statements = []
    buffer = []
    quote = None
    escaped = False
    depth = 0
    for char in text:
        buffer.append(char)
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced closing parenthesis in TPTP input")
        elif char == "." and depth == 0:
            statement = "".join(buffer).strip()
            if statement:
                statements.append(" ".join(statement.split()))
            buffer = []
    if "".join(buffer).strip():
        raise ValueError("unterminated TPTP statement")
    if depth != 0 or quote:
        raise ValueError("unbalanced TPTP input")
    return statements


def _split_top_level_arguments(text):
    parts = []
    buffer = []
    quote = None
    escaped = False
    depth = 0
    for char in text:
        if quote:
            buffer.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
            buffer.append(char)
        elif char == "(":
            depth += 1
            buffer.append(char)
        elif char == ")":
            depth -= 1
            buffer.append(char)
        elif char == "," and depth == 0:
            parts.append("".join(buffer).strip())
            buffer = []
        else:
            buffer.append(char)
    parts.append("".join(buffer).strip())
    return parts


def parse_annotated_formula(statement):
    match = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\s*\((.*)\)\s*\.$", statement)
    if not match:
        return None
    kind = match.group(1).lower()
    if kind not in FORMULA_KINDS:
        return None
    arguments = _split_top_level_arguments(match.group(2))
    if len(arguments) < 3:
        raise ValueError(f"malformed {kind} statement")
    name = arguments[0]
    if len(name) >= 2 and name[0] == name[-1] == "'":
        name = name[1:-1]
    return kind, name, arguments[1].lower(), statement


def find_problem_file(problem_name, chainy_dir):
    chainy_dir = Path(chainy_dir)
    direct = chainy_dir / f"{problem_name}.p"
    if direct.is_file():
        return direct
    match = re.match(r"t\d+_(.+)", problem_name)
    if match:
        candidate = chainy_dir / f"{match.group(1)}__{problem_name}.p"
        if candidate.is_file():
            return candidate
    matches = list(chainy_dir.glob(f"*__{problem_name}.p"))
    if len(matches) == 1:
        return matches[0]
    return None


def problem_corpus_sha256(problem_names, chainy_dir):
    digest = hashlib.sha256()
    for problem_name in problem_names:
        path = find_problem_file(problem_name, chainy_dir)
        if path is None:
            raise FileNotFoundError(f"problem file not found for {problem_name}")
        digest.update(problem_name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            while True:
                block = handle.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def parse_problem(problem_name, chainy_dir):
    path = find_problem_file(problem_name, chainy_dir)
    if path is None:
        raise FileNotFoundError(f"problem file not found for {problem_name}")
    statements = split_tptp_statements(path.read_text(encoding="utf-8"))
    conjectures = []
    axioms = {}
    unsupported = []
    for statement in statements:
        if statement.lower().startswith("include("):
            unsupported.append("include")
            continue
        parsed = parse_annotated_formula(statement)
        if parsed is None:
            unsupported.append(statement[:32])
            continue
        _, name, role, formula = parsed
        if role in CONJECTURE_ROLES:
            conjectures.append((name, formula))
        elif role in PREMISE_ROLES:
            if name in axioms and axioms[name] != formula:
                raise ValueError(f"duplicate axiom name with different formula: {name}")
            axioms[name] = formula
    if unsupported:
        raise ValueError(
            f"{problem_name}: unsupported non-FOF/include statements: {unsupported[:3]}"
        )
    if len(conjectures) != 1:
        raise ValueError(
            f"{problem_name}: expected one conjecture, found {len(conjectures)}"
        )
    if not axioms:
        raise ValueError(f"{problem_name}: no candidate axioms")
    conjecture_name, conjecture_formula = conjectures[0]
    return MPTPProblem(
        problem_name=problem_name,
        path=str(path.resolve()),
        conjecture_name=conjecture_name,
        conjecture_formula=conjecture_formula,
        axioms=axioms,
    )


ROLE_RE = re.compile(r",\s*(conjecture|theorem)\s*,", re.IGNORECASE)


def normalize_formula_role(formula):
    return ROLE_RE.sub(", axiom,", formula, count=1)


def write_selected_problem(problem, selected_names, output_path):
    output_path = Path(output_path)
    with output_path.open("w", encoding="utf-8") as handle:
        for name in selected_names:
            handle.write(problem.axioms[name] + "\n")
        handle.write(problem.conjecture_formula + "\n")
