"""Reads a simple first-order syntax: one formula per line, variables ranging over named domains.

    # Every person who smokes gets cancer.
    forall x: Person. smokes(x) -> cancer(x)
    forall x: Sample. exists y: Label. matches(x, y)

See README.md in this folder for the syntax and how to ground it.
"""

from __future__ import annotations

from collections.abc import Iterator

try:
    import lark
except ImportError as error:
    raise ImportError(
        "ltn.parser.fol needs lark. Install it with: pip install ltn[parser]"
    ) from error

from ltn.parser.tree import (
    Atom,
    BinOp,
    Chain,
    Not,
    Problem,
    Quant,
    Signature,
    Statement,
    Var,
    free_vars,
)

_GRAMMAR = r"""
?formula: iff
quantified: _quantifier binding ("," binding)* "." formula
!_quantifier: "forall" | "exists"
binding: NAME ("," NAME)* ":" NAME

?iff: implies | implies "<->" implies extra_iff? -> iff
!extra_iff: "<->" /[^\n]+/?
?implies: disjunction | disjunction "->" implies -> implies
?disjunction: conjunction | conjunction (_OR conjunction)+ -> disjunction
?conjunction: unary | unary (_AND unary)+ -> conjunction
?unary: "not" unary -> negation | atom | "(" formula ")" | quantified
atom: NAME ("(" NAME ("," NAME)* ")")?

_OR: /or(?![A-Za-z0-9_])/
_AND: /and(?![A-Za-z0-9_])/
NAME: /[A-Za-z_][A-Za-z0-9_]*/
%ignore /[ \t]+/
"""


class _ToTree(lark.Transformer):
    def quantified(self, children):
        kind, *bindings, body = children
        pairs = [pair for binding in bindings for pair in binding]
        names, domains = zip(*pairs, strict=True)
        return Quant("!" if kind == "forall" else "?", names, body, domains)

    def binding(self, names):
        *variables, domain = names
        return [(str(variable), str(domain)) for variable in variables]

    def iff(self, children):
        return BinOp("<=>", *children)

    def extra_iff(self, children):
        # Consume the invalid tail in the current scope so a quantifier cannot
        # end early. Report the second operator even if more errors follow.
        raise lark.exceptions.UnexpectedToken(children[0], {"$END"})

    def implies(self, children):
        return BinOp("=>", *children)

    def disjunction(self, children):
        return Chain("|", tuple(children))

    def conjunction(self, children):
        return Chain("&", tuple(children))

    def negation(self, children):
        return Not(children[0])

    def atom(self, children):
        predicate, *args = children
        return Atom(str(predicate), tuple(Var(str(arg)) for arg in args))


_parser = lark.Lark(_GRAMMAR, start="formula", parser="lalr", transformer=_ToTree())


def parse_formula(text: str) -> object:
    """Reads one formula."""
    try:
        return _parser.parse(text)
    except lark.exceptions.UnexpectedInput as error:
        raise SyntaxError(
            f"Unexpected input at column {error.column}:\n{error.get_context(text)}"
        ) from None


def parse(text: str) -> Problem:
    """Reads one formula per line as an axiom. Blank lines and text after `#` are ignored."""
    statements = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.split("#", 1)[0]
        if line.strip():
            try:
                formula = parse_formula(line)
            except SyntaxError as error:
                raise SyntaxError(f"In line {number}: {error}") from None
            source = f"line {number}"
            statements.append(Statement(source, "axiom", formula, "fol", source))
    return _FOLProblem(statements, parse_formula, typed=True)


class _FOLProblem(Problem):
    """Domains come from the quantifiers. They only select individuals, as in native LTN, so a
    predicate can be applied to variables of any domain."""

    def __post_init__(self) -> None:
        for statement in self.statements:
            for quantifier in _quantifiers(statement.formula):
                self.types.update(quantifier.sorts)
        super().__post_init__()

    def _validate_formula(self, formula: object, signatures: dict[str, Signature]) -> None:
        if unbound := free_vars(formula):
            raise SyntaxError(f"Variable {unbound[0]} is not bound by a quantifier.")
        for quantifier in _quantifiers(formula):
            if len(set(quantifier.vars)) != len(quantifier.vars):
                raise SyntaxError("A quantifier cannot bind the same variable more than once.")
            for domain in quantifier.sorts:
                if domain not in self.types:
                    raise SyntaxError(f"Unknown domain {domain}.")


def _quantifiers(f: object) -> Iterator[Quant]:
    if isinstance(f, Quant):
        yield f
        yield from _quantifiers(f.body)
    elif isinstance(f, Not):
        yield from _quantifiers(f.arg)
    elif isinstance(f, BinOp):
        yield from _quantifiers(f.left)
        yield from _quantifiers(f.right)
    elif isinstance(f, Chain):
        for arg in f.args:
            yield from _quantifiers(arg)
