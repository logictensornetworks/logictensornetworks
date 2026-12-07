"""The syntax tree, which every syntax reads text into, and `Grounding` turns into LTN objects."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

AXIOM_ROLES = (
    "axiom",
    "hypothesis",
    "definition",
    "assumption",
    "lemma",
    "theorem",
    "corollary",
    "plain",
)
CONJECTURE_ROLES = ("conjecture", "negated_conjecture")


@dataclasses.dataclass(frozen=True)
class Var:
    name: str


@dataclasses.dataclass(frozen=True)
class Fn:
    """A constant is a function without arguments; `value` holds a literal's interpreted value."""

    name: str
    args: tuple = ()
    value: object | None = None


@dataclasses.dataclass(frozen=True)
class Atom:
    """Predicate atom. Equality is the predicate "="."""

    pred: str
    args: tuple = ()


@dataclasses.dataclass(frozen=True)
class Truth:
    value: bool


@dataclasses.dataclass(frozen=True)
class Not:
    arg: object


@dataclasses.dataclass(frozen=True)
class BinOp:
    op: str  # "=>" or "<=>"
    left: object
    right: object


@dataclasses.dataclass(frozen=True)
class Chain:
    """Two or more operands of & or |, which group to the left."""

    op: str  # "&" or "|"
    args: tuple


@dataclasses.dataclass(frozen=True)
class Quant:
    kind: str  # "!" (forall) or "?" (exists)
    vars: tuple
    body: object
    sorts: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Signature:
    """The argument and result sorts of a monomorphic symbol."""

    args: tuple[str, ...]
    result: str


@dataclasses.dataclass(frozen=True)
class TypeDecl:
    """A symbol signature, or an atomic sort declaration with result `$tType`."""

    name: str
    signature: Signature


@dataclasses.dataclass(frozen=True)
class Distinct:
    """Pairwise inequality, retained until every argument has been type checked."""

    args: tuple


@dataclasses.dataclass(frozen=True)
class Refused:
    """A recognized formula construct whose use is rejected. Its error is raised only when
    the enclosing formula is checked, so it can occur in a discarded annotation. Unsupported
    languages can still fail during parsing, before such a node can be built."""

    error: Exception


@dataclasses.dataclass(frozen=True)
class Statement:
    name: str
    role: str
    formula: object
    language: str | None = None
    source: str | None = dataclasses.field(default=None, compare=False, repr=False)


def free_vars(f, bound=frozenset()) -> list[str]:
    if isinstance(f, Refused):
        raise f.error
    if isinstance(f, Var):
        return [] if f.name in bound else [f.name]
    if isinstance(f, (Fn, Atom, Chain, Distinct)):
        return list(dict.fromkeys(v for a in f.args for v in free_vars(a, bound)))
    if isinstance(f, Not):
        return free_vars(f.arg, bound)
    if isinstance(f, BinOp):
        return list(dict.fromkeys(free_vars(f.left, bound) + free_vars(f.right, bound)))
    if isinstance(f, Quant):
        return free_vars(f.body, bound | set(f.vars))
    return []


def expand_distinct(f: object) -> object:
    """Express pairwise inequality with the ordinary logical nodes after validation."""
    if isinstance(f, Distinct):
        pairs = tuple(
            Not(Atom("=", (left, right)))
            for index, left in enumerate(f.args)
            for right in f.args[index + 1 :]
        )
        if not pairs:
            return Truth(True)
        return pairs[0] if len(pairs) == 1 else Chain("&", pairs)
    if isinstance(f, Not):
        return Not(expand_distinct(f.arg))
    if isinstance(f, BinOp):
        return BinOp(f.op, expand_distinct(f.left), expand_distinct(f.right))
    if isinstance(f, Chain):
        return Chain(f.op, tuple(expand_distinct(arg) for arg in f.args))
    if isinstance(f, Quant):
        return Quant(f.kind, f.vars, expand_distinct(f.body), f.sorts)
    return f


@dataclasses.dataclass
class Problem:
    """The statements of a problem, its symbols with their arities, and how to read a query.

    `values` holds the constants that a syntax interprets as themselves, such as TPTP's numbers and
    distinct objects. Within each sort, equal values denote the same individual and different
    values denote different individuals. Collected from `Fn.value`, or supplied by the syntax.
    `interpret_constant`, if supplied, recognizes values of manually added grounding names;
    it returns None for uninterpreted names.

    Typed statements populate `types` and `signatures` in declaration/use order. Typed formulas
    need explicit symbol signatures and variable sorts. A reader may specialize `_prepare_formula`
    to supply its language's defaults before validation. `prepare_formula` applies the same defaults
    to queries without changing the problem's signature.

    The common tree uses `$i`, `$o` and `$tType` as its individual, truth and type-declaration
    markers. Other sort names and literal values have no built-in meaning to it; a statement's
    `language` is metadata, not a choice of validation rules."""

    statements: list[Statement]
    parse_formula: Callable[[str], object]
    predicates: dict[str, int] = dataclasses.field(default_factory=dict)
    functions: dict[str, int] = dataclasses.field(default_factory=dict)
    values: dict[str, object] = dataclasses.field(default_factory=dict)
    interpret_constant: Callable[[str], object | None] | None = None
    typed: bool = dataclasses.field(default=False, kw_only=True)
    types: set[str] = dataclasses.field(default_factory=lambda: {"$i"}, init=False)
    signatures: dict[str, Signature] = dataclasses.field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.typed = self.typed or any(isinstance(s.formula, TypeDecl) for s in self.statements)
        statements = []
        for statement in self.statements:
            try:
                formula = statement.formula
                if isinstance(formula, TypeDecl):
                    self._declare(formula)
                else:
                    if self.typed:
                        formula = self._prepare_formula(formula, self.signatures)
                        self._validate_formula(formula, self.signatures)
                    self._collect(formula)
                    if self.typed:
                        formula = expand_distinct(formula)
                statements.append(dataclasses.replace(statement, formula=formula))
            except (SyntaxError, NotImplementedError) as error:
                if statement.source is not None:
                    raise type(error)(f"In {statement.source}: {error}") from None
                raise
        self.statements = statements

    def _declare(self, declaration: TypeDecl) -> None:
        name, signature = declaration.name, declaration.signature
        if signature.result == "$tType":
            if signature.args:
                raise NotImplementedError("Parameterized types are not supported.")
            if name in self.signatures:
                raise SyntaxError(f"{name} was already used as a term or predicate.")
            self.types.add(name)
            return
        if name in self.types:
            raise SyntaxError(f"{name} was already declared as a type.")
        for sort in signature.args:
            self._check_sort(sort)
        if signature.result != "$o":
            self._check_sort(signature.result)
        previous = self.signatures.setdefault(name, signature)
        if previous != signature:
            raise SyntaxError(
                f"Conflicting type declaration for {name}: {previous} and {signature}."
            )
        table = self.predicates if signature.result == "$o" else self.functions
        table[name] = len(signature.args)

    def _check_sort(self, sort: str) -> None:
        if sort in ("$o", "$tType"):
            raise NotImplementedError(f"Variables and arguments of type {sort} are not supported.")
        if sort not in self.types:
            raise SyntaxError(f"The type {sort} has not been declared.")

    def validate_formula(self, formula: object) -> None:
        """Check a typed query against this problem without extending its signature."""
        self.prepare_formula(formula)

    def prepare_formula(self, formula: object) -> object:
        """Apply the reader's defaults, validate and expand a query without changing the problem."""
        if self.typed:
            signatures = dict(self.signatures)
            formula = self._prepare_formula(formula, signatures)
            self._validate_formula(formula, signatures)
            return expand_distinct(formula)
        return formula

    def _prepare_formula(self, formula: object, signatures: dict[str, Signature]) -> object:
        """Readers may complete a formula and its working signature before type checking."""
        return formula

    def _validate_formula(self, formula, signatures: dict[str, Signature]) -> None:
        def infer(f, environment: dict[str, str]) -> str:
            if isinstance(f, Refused):
                raise f.error
            if isinstance(f, Var):
                if f.name not in environment:
                    raise SyntaxError(f"Free variable {f.name} is not bound.")
                return environment[f.name]
            if isinstance(f, Distinct) or (isinstance(f, Atom) and f.pred == "="):
                if not f.args or (isinstance(f, Atom) and len(f.args) != 2):
                    raise SyntaxError("Equality needs two terms; distinct needs at least one.")
                sorts = [infer(arg, environment) for arg in f.args]
                if len(set(sorts)) != 1 or "$o" in sorts:
                    raise SyntaxError(
                        f"Equality/distinct arguments need one individual type: {sorts}."
                    )
                return "$o"
            if isinstance(f, (Fn, Atom)):
                name = f.name if isinstance(f, Fn) else f.pred
                if name in self.types:
                    raise SyntaxError(f"The type {name} cannot be used as a term or predicate.")
                if name not in signatures:
                    raise SyntaxError(f"The symbol {name} has no type signature.")
                signature = signatures[name]
                if (signature.result == "$o") != isinstance(f, Atom):
                    raise SyntaxError(f"{name} is used as the wrong kind of symbol.")
                if len(signature.args) != len(f.args):
                    raise SyntaxError(f"{name} expects {len(signature.args)} arguments.")
                actual = tuple(infer(arg, environment) for arg in f.args)
                if actual != signature.args:
                    raise SyntaxError(
                        f"{name} expects argument types {signature.args}, got {actual}."
                    )
                return signature.result
            if isinstance(f, Truth):
                return "$o"
            if isinstance(f, Quant):
                sorts = f.sorts
                if len(sorts) != len(f.vars) or len(set(f.vars)) != len(f.vars):
                    raise SyntaxError(
                        "Quantified variables must be distinct and have one type each."
                    )
                for sort in sorts:
                    self._check_sort(sort)
                result = infer(f.body, {**environment, **dict(zip(f.vars, sorts, strict=True))})
                if result != "$o":
                    raise SyntaxError("A quantifier body must be a formula.")
                return "$o"
            if isinstance(f, (Not, BinOp, Chain)):
                args = (
                    (f.arg,)
                    if isinstance(f, Not)
                    else ((f.left, f.right) if isinstance(f, BinOp) else f.args)
                )
                if any(infer(arg, environment) != "$o" for arg in args):
                    raise SyntaxError("Logical connectives require formulas.")
                return "$o"
            raise TypeError(f"Unknown node {f!r}.")

        if infer(formula, {}) != "$o":
            raise SyntaxError("Expected a formula of type $o.")

    def _collect(self, f) -> None:
        if isinstance(f, Refused):
            raise f.error
        if isinstance(f, (Atom, Fn)):
            table = self.predicates if isinstance(f, Atom) else self.functions
            name = f.pred if isinstance(f, Atom) else f.name
            if name != "=" and table.setdefault(name, len(f.args)) != len(f.args):
                raise NotImplementedError(f"Symbol {name} is used with different arities.")
            if isinstance(f, Fn) and not f.args and f.value is not None:
                self.values[name] = f.value
            for arg in f.args:
                self._collect(arg)
        elif isinstance(f, Not):
            self._collect(f.arg)
        elif isinstance(f, (Chain, Distinct)):
            for arg in f.args:
                self._collect(arg)
        elif isinstance(f, BinOp):
            self._collect(f.left)
            self._collect(f.right)
        elif isinstance(f, Quant):
            self._collect(f.body)

    def with_role(self, *roles: str) -> list[Statement]:
        return [s for s in self.statements if s.role in roles]
