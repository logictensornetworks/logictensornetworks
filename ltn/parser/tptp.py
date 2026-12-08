"""Reads TPTP FOF, CNF and a monomorphic TFF subset. The grammar is in tptp.lark.

`parse` reads text, and `parse_file` reads a file together with the files it includes.
"""

from __future__ import annotations

import dataclasses
import fractions
import os
import pathlib
import re
import sys

try:
    import lark
except ImportError as error:
    raise ImportError(
        "ltn.parser.tptp needs lark. Install it with: pip install ltn[parser]"
    ) from error

from ltn.parser.tree import (
    AXIOM_ROLES,
    CONJECTURE_ROLES,
    Atom,
    BinOp,
    Chain,
    Distinct,
    Fn,
    Not,
    Problem,
    Quant,
    Refused,
    Signature,
    Statement,
    Truth,
    TypeDecl,
    Var,
    free_vars,
)

# The grammar lists `unknown` as a role, but calls it an error situation.
UNSUPPORTED_ROLES = ("interpretation", "logic", "unknown")

_NONASSOC_CONNECTIVES = {
    "=>": lambda left, right: BinOp("=>", left, right),
    "<=": lambda left, right: BinOp("=>", right, left),
    "<=>": lambda left, right: BinOp("<=>", left, right),
    "<~>": lambda left, right: Not(BinOp("<=>", left, right)),
    "~|": lambda left, right: Not(Chain("|", (left, right))),
    "~&": lambda left, right: Not(Chain("&", (left, right))),
}


@dataclasses.dataclass(frozen=True)
class Include:
    """An include directive. `names` is None to include every statement of the file."""

    file: str
    names: tuple | None
    line: int


@lark.v_args(inline=True)
class _SyntaxTree(lark.Transformer):
    """Builds the syntax tree while tptp.lark is parsed, one method per rule. This is also where
    the rules that a context-free grammar cannot express are applied."""

    def tptp_file(self, *items) -> list:
        return list(items)

    def fof_annotated(self, name, role, formula, *annotations) -> Statement:
        if role == "type":
            raise NotImplementedError("The type role requires a tff declaration.")
        free = free_vars(formula)
        if free:
            raise SyntaxError(
                f"All variables of a fof formula must be quantified: {free} in {name}."
            )
        return Statement(name, role, formula)

    def cnf_annotated(self, name, role, formula, *annotations) -> Statement:
        if role == "type":
            raise NotImplementedError("The type role requires a tff declaration.")
        free = free_vars(formula)
        if free:  # the variables of a clause are implicitly universally quantified
            formula = Quant("!", tuple(free), formula)
        return Statement(name, role, formula)

    def tff_annotated(self, name, role, formula, *annotations) -> Statement:
        if (role == "type") != isinstance(formula, TypeDecl):
            raise SyntaxError("The type role requires a type declaration, and only that role does.")
        if free_vars(formula):
            raise SyntaxError(f"All variables of a tff formula must be quantified in {name}.")
        return Statement(name, role, formula, language="tff")

    def include(self, keyword, file_name, names=None, space=None) -> Include:
        if space is not None:
            raise NotImplementedError(
                f"include(...) with a space name at line {keyword.line} is not supported."
            )
        if file_name.startswith("'"):
            file_name = re.sub(r"\\(['\\])", r"\1", file_name[1:-1])
        return Include(file_name, names, keyword.line)

    def formula_selection(self, *names) -> tuple | None:
        return names or None  # * selects every statement

    def unsupported_language(self, language):
        raise NotImplementedError(
            f"{language}(...) at line {language.line} is not supported; "
            "use fof, cnf or monomorphic tff."
        )

    def unsupported_formula_data(self, language):
        raise NotImplementedError(
            f"{language}(...) at line {language.line} is not supported, "
            "only $fof(...) and $cnf(...)."
        )

    def formula_role(self, word, *subrole) -> str:
        if word not in AXIOM_ROLES + CONJECTURE_ROLES + UNSUPPORTED_ROLES + ("type",):
            raise SyntaxError(f"Expected a formula role at line {word.line}, got {str(word)!r}.")
        if subrole or word in UNSUPPORTED_ROLES:
            raise NotImplementedError(f"Role {word} at line {word.line} is not supported.")
        return str(word)

    def name(self, word) -> str:
        return str(word)

    def plain_word(self, word) -> str:
        if word.type == "SINGLE_QUOTED" and re.fullmatch(r"'[a-z][A-Za-z0-9_]*'", word):
            return word[1:-1]  # 'cat' and cat are the same word, unlike '123' and 123
        return str(word)

    def fof_binary_pair(self, left, connective, right):
        return _NONASSOC_CONNECTIVES[connective](left, right)

    def fof_or_formula(self, *operands) -> Chain:
        return Chain("|", operands)

    def fof_and_formula(self, *operands) -> Chain:
        return Chain("&", operands)

    def negation(self, formula) -> Not:
        return Not(formula)

    def fof_quantified_formula(self, quantifier, variables, body) -> Quant:
        return Quant(str(quantifier), variables, body)

    def fof_variable_list(self, *variables) -> tuple:
        return tuple(str(variable) for variable in variables)

    def tff_quantified_formula(self, quantifier, variables, body) -> Quant:
        names, sorts = zip(*variables, strict=True)
        return Quant(str(quantifier), tuple(names), body, tuple(sorts))

    def tff_variable_list(self, *variables) -> tuple:
        return variables

    def tff_variable(self, variable, sort="$i") -> tuple[str, str]:
        return str(variable), sort

    def atomic_type(self, word) -> str:
        return {"$iType": "$i", "$oType": "$o"}.get(str(word), str(word))

    def tff_mapping_type(self, arguments, result) -> Signature:
        args = arguments if isinstance(arguments, tuple) else (arguments,)
        return Signature(args, result)

    def tff_xprod_type(self, first, *rest) -> tuple[str, ...]:
        return (first if isinstance(first, tuple) else (first,)) + rest

    def type_declaration(self, name, signature) -> TypeDecl:
        if str(name).startswith("$"):
            raise NotImplementedError(
                f"Declaring defined or system symbol {name} is not supported."
            )
        if isinstance(signature, str):
            signature = Signature((), signature)
        return TypeDecl(name, signature)

    def tff_distinct(self, *args) -> Distinct:
        return Distinct(args)

    def unsupported_txf_functor(self, word):
        raise NotImplementedError(f"The extended typed construct {word} is not supported.")

    def unsupported_boolean_argument(self, *parts):
        raise NotImplementedError("Formulas used as terms are not supported.")

    def unsupported_boolean_argument_operator(self, word):
        raise NotImplementedError(f"Formulas used as terms ({word}) are not supported.")

    def unsupported_type_quantifier(self, word):
        raise NotImplementedError(f"Polymorphic quantification {word} is not supported.")

    def unsupported_tuple_start(self):
        raise NotImplementedError("Tuple types are not supported.")

    def unsupported_type_variable(self, word):
        raise NotImplementedError(f"The polymorphic type variable {word} is not supported.")

    def unsupported_type_application(self, *parts):
        raise NotImplementedError("Parameterized types are not supported.")

    def fof_plain_atomic_formula(self, term: Fn) -> Atom:
        return Atom(term.name, term.args)

    def fof_defined_infix_formula(self, left, right) -> Atom:
        return Atom("=", (left, right))

    def fof_infix_unary(self, left, right) -> Not:
        return Not(Atom("=", (left, right)))

    def true_formula(self, word, *args) -> Truth:
        if args:
            raise SyntaxError(f"{word} at line {word.line} takes no arguments.")
        return Truth(True)

    def false_formula(self, word, *args) -> Truth:
        if args:
            raise SyntaxError(f"{word} at line {word.line} takes no arguments.")
        return Truth(False)

    def fof_plain_term(self, functor, *args) -> Fn:
        return Fn(functor, args)

    def defined_term(self, word) -> Fn:
        name = str(word)
        return Fn(name, value=_value(name))

    def variable(self, word) -> Var:
        return Var(str(word))

    def fof_unsupported_term(self, word, *args) -> Refused:
        if word in ("$true", "$false"):
            return Refused(SyntaxError(f"{word} at line {word.line} is a formula, not a term."))
        error = f"Symbols such as {word} at line {word.line} are not supported."
        return Refused(NotImplementedError(error))

    def tff_unsupported_term(self, word, *args) -> Refused:
        if word in ("$true", "$false"):
            return Refused(NotImplementedError("Formulas used as terms are not supported."))
        return self.fof_unsupported_term(word, *args)

    def fof_sequent(self, *parts) -> Refused:
        return Refused(NotImplementedError("Sequents are not supported."))


_parser = lark.Lark.open(
    "tptp.lark",
    rel_to=__file__,
    parser="lalr",
    start=["tptp_file", "fof_logic_formula", "tff_logic_formula"],
    transformer=_SyntaxTree(),
)
_NUMBER = re.compile(_parser.get_terminal("NUMBER").pattern.to_regexp())
_DISTINCT_OBJECT = re.compile(_parser.get_terminal("DISTINCT_OBJECT").pattern.to_regexp())


def _token_name(terminal: str) -> str:
    if terminal == "$END":
        return "the end of the file"
    pattern = _parser.get_terminal(terminal).pattern
    if isinstance(pattern, lark.lexer.PatternStr):
        return repr(pattern.value)
    return terminal.lower().replace("_", " ")


def _read(text: str, start: str):
    try:
        return _parser.parse(text, start=start)
    except lark.UnexpectedInput as error:
        expected = error.accepts if isinstance(error, lark.UnexpectedToken) else error.allowed
        names = ", ".join(sorted(map(_token_name, expected)))
        raise SyntaxError(
            f"Invalid TPTP at line {error.line}, column {error.column}, expected {names}:\n"
            f"{error.get_context(text)}"
        ) from None


def _guarded(action):
    """Runs `action`, refusing formulas that are nested too deeply for Python's recursion limit."""
    try:
        return action()
    except RecursionError:
        raise NotImplementedError(
            f"A formula is nested too deeply for Python's recursion limit "
            f"({sys.getrecursionlimit()})."
        ) from None


def _value(name: str):
    """TPTP interprets numbers and distinct objects as themselves. Numbers are equal if their values
    are, so 1/2 = 0.5, and a number is never equal to a distinct object. Other names return None."""
    if _DISTINCT_OBJECT.fullmatch(name):
        return "distinct object", re.sub(r'\\(["\\])', r"\1", name[1:-1])
    if _NUMBER.fullmatch(name):
        return "number", fractions.Fraction(name)
    return None


def parse(text: str) -> Problem:
    """Reads TPTP text. Raises SyntaxError if it is not valid TPTP, and NotImplementedError if it
    is valid TPTP that the reader doesn't support. That includes `include`, which needs
    `parse_file`."""
    items = _guarded(lambda: _read(text, "tptp_file"))
    for item in items:
        if isinstance(item, Include):
            raise NotImplementedError(
                f"include(...) at line {item.line} needs the file it names: "
                f"read the problem with tptp.parse_file."
            )
    return _guarded(lambda: _problem(items))


def parse_file(path, root=None) -> Problem:
    """Reads a TPTP file, with the statements of each included file in place of its include. An
    include is looked up next to the file that has it, then in `root`, which defaults to the
    environment variable TPTP. Problems in the TPTP library include axiom files by names such as
    'Axioms/SET001+0.ax', so `root` is the folder of the library. Raises FileNotFoundError if an
    included file isn't found, and otherwise the errors of `parse`, with the name of the file."""
    if root is None:
        root = os.environ.get("TPTP")
    statements = _guarded(lambda: _statements(pathlib.Path(path).resolve(), root, {}, ()))
    return _guarded(lambda: _problem(statements))


class _TFFProblem(Problem):
    """TPTP defaults and exclusions, applied before the shared monomorphic type checks."""

    def _check_sort(self, sort: str) -> None:
        if sort in ("$int", "$rat", "$real"):
            raise NotImplementedError(f"The numeric type {sort} is not supported.")
        super()._check_sort(sort)

    def _prepare_formula(self, formula: object, signatures: dict[str, Signature]) -> object:
        def prepare(f):
            if isinstance(f, (Fn, Atom)):
                name = f.name if isinstance(f, Fn) else f.pred
                if isinstance(f, Fn) and not f.args:
                    value = f.value if f.value is not None else _value(name)
                    if value is not None:
                        if isinstance(value, tuple) and value[0] == "number":
                            raise NotImplementedError("Numeric literals in TFF are not supported.")
                        # Interpreted objects have TPTP's individual type, even in supplied ASTs.
                        literal_type = Signature((), "$i")
                        if signatures.setdefault(name, literal_type) != literal_type:
                            raise SyntaxError(f"The literal {name} must have type $i.")
                if not (isinstance(f, Atom) and f.pred == "="):
                    result = "$i" if isinstance(f, Fn) else "$o"
                    signatures.setdefault(name, Signature(("$i",) * len(f.args), result))
                return dataclasses.replace(f, args=tuple(prepare(arg) for arg in f.args))
            if isinstance(f, Distinct):
                return Distinct(tuple(prepare(arg) for arg in f.args))
            if isinstance(f, Quant):
                return Quant(f.kind, f.vars, prepare(f.body), f.sorts or ("$i",) * len(f.vars))
            if isinstance(f, Not):
                return Not(prepare(f.arg))
            if isinstance(f, BinOp):
                return BinOp(f.op, prepare(f.left), prepare(f.right))
            if isinstance(f, Chain):
                return Chain(f.op, tuple(prepare(arg) for arg in f.args))
            return f

        return prepare(formula)


def _problem(statements: list[Statement]) -> Problem:
    if any(statement.language == "tff" for statement in statements):
        problem = _TFFProblem(statements, parse_formula, interpret_constant=_value, typed=True)

        def typed_query(text: str):
            formula = _guarded(lambda: _read(text, "tff_logic_formula"))
            formula = _guarded(lambda: problem.prepare_formula(formula))
            return _guarded(lambda: _interpret_query_equalities(formula))

        problem.parse_formula = typed_query
        return problem
    return Problem(statements, parse_formula, interpret_constant=_value)


def _statements(path: pathlib.Path, root, cache: dict, including: tuple) -> list[Statement]:
    if path in including:
        chain = " includes ".join(map(str, (*including, path)))
        raise SyntaxError(f"A file includes itself: {chain}.")
    if path not in cache:
        try:
            cache[path] = _read(path.read_text(encoding="utf-8"), "tptp_file")
        except (SyntaxError, NotImplementedError) as error:
            raise type(error)(f"In {path}: {error}") from None
    statements = []
    for item in cache[path]:
        if isinstance(item, Statement):
            statements.append(dataclasses.replace(item, source=str(path)))
            continue
        included = _statements(_find(item, path, root), root, cache, (*including, path))
        if item.names is not None:
            missing = sorted(set(item.names) - {statement.name for statement in included})
            if missing:
                raise SyntaxError(
                    f"In {path}: the include at line {item.line} selects {', '.join(missing)}, "
                    f"which {item.file} doesn't have."
                )
            included = [statement for statement in included if statement.name in item.names]
        statements += included
    return statements


def _find(include: Include, path: pathlib.Path, root) -> pathlib.Path:
    places = [path.parent] + ([pathlib.Path(root)] if root else [])
    for place in places:
        candidate = place / include.file
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"In {path}: the file of include('{include.file}') at line {include.line} is in none "
        f"of {', '.join(map(str, places))}. For a problem of the TPTP library, pass root= or "
        "set the environment variable TPTP to the folder of the library."
    )


def _interpret_query_equalities(formula: object) -> object:
    """Compare literal values without adding query constants to the problem or its domain."""
    if isinstance(formula, Atom) and formula.pred == "=":
        values = [
            _value(arg.name) if isinstance(arg, Fn) and not arg.args else None
            for arg in formula.args
        ]
        if None not in values:
            return Truth(values[0] == values[1])
    elif isinstance(formula, Not):
        return Not(_interpret_query_equalities(formula.arg))
    elif isinstance(formula, BinOp):
        return BinOp(
            formula.op,
            _interpret_query_equalities(formula.left),
            _interpret_query_equalities(formula.right),
        )
    elif isinstance(formula, Chain):
        return Chain(formula.op, tuple(_interpret_query_equalities(arg) for arg in formula.args))
    elif isinstance(formula, Quant):
        return Quant(
            formula.kind, formula.vars, _interpret_query_equalities(formula.body), formula.sorts
        )
    return formula


def parse_formula(text: str):
    """Reads a closed fof query, interpreting equalities between literal values."""
    formula = _guarded(lambda: _read(text, "fof_logic_formula"))
    if _guarded(lambda: free_vars(formula)):
        raise SyntaxError(f"All variables must be quantified: {free_vars(formula)}.")
    return _guarded(lambda: _interpret_query_equalities(formula))
