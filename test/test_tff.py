"""Monomorphic TFF syntax, typing, scoped queries and include behavior."""

import fractions
import pathlib
import tempfile
import unittest

import pytest

pytest.importorskip("lark")
from ltn.parser import tptp
from ltn.parser.tree import Atom, Chain, Distinct, Fn, Not, Truth, Var, free_vars

TYPES = """
tff(person_type, type, person: $tType).
tff(item_type, type, item: $tType).
tff(alice_type, type, alice: person).
tff(book_type, type, book: item).
tff(owns_type, type, owns: (person * item) > $o).
tff(friend_type, type, friend: person > person).
"""


class TestTFFTypes(unittest.TestCase):
    def test_declarations_and_quantified_domains_are_retained(self) -> None:
        problem = tptp.parse(
            TYPES + "tff(rule, axiom, ! [X: person] : ? [Y: item] : owns(friend(X),Y))."
        )
        self.assertTrue(problem.typed)
        self.assertEqual(problem.types, {"$i", "person", "item"})
        self.assertEqual(problem.functions, {"alice": 0, "book": 0, "friend": 1})
        self.assertEqual(problem.predicates, {"owns": 2})
        self.assertEqual(problem.signatures["owns"].args, ("person", "item"))
        self.assertEqual(problem.signatures["owns"].result, "$o")
        self.assertEqual(problem.signatures["friend"].result, "person")
        formula = problem.with_role("axiom")[0].formula
        self.assertEqual(formula.vars, ("X",))
        self.assertEqual(formula.sorts, ("person",))
        self.assertEqual(formula.body.sorts, ("item",))
        self.assertEqual(free_vars(formula), [])
        self.assertEqual(len(problem.with_role("type")), 6)

    def test_default_types_preserve_ordinary_first_order_formulas(self) -> None:
        problem = tptp.parse("tff(rule, axiom, ! [X,Y: $i] : (p(f(X)) & X = Y)).")
        self.assertTrue(problem.typed)
        self.assertEqual(problem.types, {"$i"})
        self.assertEqual(problem.signatures["p"].args, ("$i",))
        self.assertEqual(problem.signatures["p"].result, "$o")
        self.assertEqual(problem.signatures["f"].args, ("$i",))
        self.assertEqual(problem.signatures["f"].result, "$i")
        self.assertEqual(problem.with_role("axiom")[0].formula.sorts, ("$i", "$i"))

    def test_parenthesized_signatures_and_quoted_names(self) -> None:
        problem = tptp.parse("""
            tff(type_decl, type, ('sample type': $tType)).
            tff(a_decl, type, (a: 'sample type')).
            tff(p_decl, type, ('p': ('sample type' > $o))).
            tff(rule, axiom, ! [X: 'sample type'] : p(X)).
        """)
        self.assertEqual(problem.signatures["p"].args, ("'sample type'",))
        self.assertEqual(problem.signatures["a"].result, "'sample type'")

    def test_same_declaration_can_be_repeated(self) -> None:
        problem = tptp.parse(TYPES + TYPES + "tff(fact, axiom, owns(alice,book)).")
        self.assertEqual(problem.functions, {"alice": 0, "book": 0, "friend": 1})
        self.assertEqual(len(problem.with_role("type")), 12)

    def test_builtin_type_aliases(self) -> None:
        problem = tptp.parse("""
            tff(p_type, type, p: $iType > $oType).
            tff(rule, axiom, ! [X: $iType] : p(X)).
        """)
        self.assertEqual(problem.signatures["p"].args, ("$i",))
        self.assertEqual(problem.signatures["p"].result, "$o")

    def test_parenthesized_atomic_and_left_nested_product_types(self) -> None:
        problem = tptp.parse(
            TYPES
            + """
            tff(p_type, type, (p: (((person * (item)) * person) > ($o)))).
            tff(rule, axiom, ! [X: (person)] : p(X,book,alice)).
        """
        )
        self.assertEqual(problem.signatures["p"].args, ("person", "item", "person"))
        self.assertEqual(problem.with_role("axiom")[0].formula.sorts, ("person",))

    def test_declaration_matching_an_earlier_default_is_valid(self) -> None:
        problem = tptp.parse("""
            tff(fact, axiom, p(a)).
            tff(p_type, type, p: $i > $o).
            tff(a_type, type, a: $i).
        """)
        self.assertEqual(problem.signatures["p"].args, ("$i",))

    def test_nested_shadowing_is_checked_in_its_lexical_scope(self) -> None:
        problem = tptp.parse(
            TYPES
            + """
            tff(rule, axiom,
                ! [X: person] : ((? [X: item] : owns(alice,X)) & owns(X,book))).
        """
        )
        self.assertEqual(free_vars(problem.with_role("axiom")[0].formula), [])
        problem.parse_formula("! [X: item] : ? [X: person] : owns(X,book)")

    def test_distinct_is_lowered_to_pairwise_inequalities(self) -> None:
        problem = tptp.parse(
            TYPES + "tff(d, axiom, $distinct(alice,friend(alice),friend(friend(alice))))."
        )
        formula = problem.with_role("axiom")[0].formula
        a = Fn("alice")
        b = Fn("friend", (a,))
        c = Fn("friend", (b,))
        self.assertEqual(
            formula,
            Chain("&", (Not(Atom("=", (a, b))), Not(Atom("=", (a, c))), Not(Atom("=", (b, c))))),
        )
        self.assertNotIn("$distinct", problem.predicates)

    def test_singleton_distinct_validates_and_collects_its_term(self) -> None:
        problem = tptp.parse("tff(d, axiom, $distinct(f(a))).")
        self.assertEqual(problem.with_role("axiom")[0].formula, Truth(True))
        self.assertEqual(problem.functions, {"f": 1, "a": 0})
        self.assertEqual(problem.signatures["a"].result, "$i")
        with self.assertRaises(SyntaxError):
            tptp.parse(TYPES + "tff(d, axiom, $distinct(friend(book))).")
        with self.assertRaises(NotImplementedError):
            tptp.parse("tff(d, axiom, $distinct(1)).")
        with self.assertRaises(SyntaxError):
            tptp.parse("tff(d, axiom, $distinct()).")

    def test_nested_signature_parentheses(self) -> None:
        problem = tptp.parse("tff(p_type, type, p: ((($i > $o)))).")
        self.assertEqual(problem.signatures["p"].args, ("$i",))

    def test_queries_validate_with_declarations_without_changing_problem(self) -> None:
        problem = tptp.parse(TYPES)
        before = (dict(problem.signatures), dict(problem.functions), dict(problem.predicates))
        formula = problem.parse_formula("! [X: person] : owns(X,book)")
        self.assertEqual(formula.sorts, ("person",))
        self.assertEqual(problem.validate_formula(formula), None)
        # A manually supplied grounding may use an undeclared ordinary $i symbol.
        problem.parse_formula("! [X] : extra(X)")
        self.assertEqual((problem.signatures, problem.functions, problem.predicates), before)
        with self.assertRaises(SyntaxError):
            problem.parse_formula("owns(book,alice)")
        with self.assertRaises(SyntaxError):
            problem.parse_formula("! [X: missing] : X = X")
        self.assertEqual((problem.signatures, problem.functions, problem.predicates), before)

    def test_supplied_ast_queries_are_type_checked(self) -> None:
        problem = tptp.parse(TYPES)
        with self.assertRaises(SyntaxError):
            problem.validate_formula(Atom("owns", (Fn("book"), Fn("alice"))))
        with self.assertRaises(SyntaxError):
            problem.validate_formula(Atom("owns", (Var("X"), Fn("book"))))

    def test_numeric_ast_queries_reject_values_and_name_aliases(self) -> None:
        problem = tptp.parse("tff(p_type, type, p: $i > $o).")
        terms = (
            Fn("numeric_value", value=("number", fractions.Fraction(1, 2))),
            Fn("1"),
            Fn("0.5"),
            Fn("2/4"),
        )
        for term in terms:
            for formula in (Atom("p", (term,)), Atom("=", (term, term)), Distinct((term,))):
                with (
                    self.subTest(formula=formula),
                    self.assertRaisesRegex(NotImplementedError, "Numeric literals"),
                ):
                    problem.validate_formula(formula)

    def test_numeric_queries_are_rejected_before_simplification(self) -> None:
        problem = tptp.parse("tff(p_type, type, p: $i > $o).")
        for query in ("p(1)", "1 = 1.0", "1/2 = 0.5", "$distinct(1)"):
            with (
                self.subTest(query=query),
                self.assertRaisesRegex(NotImplementedError, "Numeric literals"),
            ):
                problem.parse_formula(query)
        # Quoted numeric names and distinct objects are still individual terms.
        problem.validate_formula(Atom("p", (Fn("'1'"),)))
        self.assertEqual(problem.parse_formula('"one" = "one"'), Truth(True))
        self.assertEqual(problem.parse_formula('$distinct("one")'), Truth(True))

    def test_query_defaults_are_consistent_and_do_not_persist(self) -> None:
        problem = tptp.parse(TYPES)
        before = (
            set(problem.types),
            dict(problem.signatures),
            dict(problem.functions),
            dict(problem.predicates),
            dict(problem.values),
        )
        for query in ("! [X] : fresh(X)", "fresh(a)", "fresh(a,b)"):
            with self.subTest(query=query):
                problem.parse_formula(query)
        for query in ("(fresh(a) & fresh(a,b))", "fresh(alice)", "(fresh(a) & a = alice)"):
            with self.subTest(query=query), self.assertRaises(SyntaxError):
                problem.parse_formula(query)
        with self.assertRaises(NotImplementedError):
            problem.parse_formula("(fresh(a) & 1 = 1)")
        self.assertEqual(
            (
                problem.types,
                problem.signatures,
                problem.functions,
                problem.predicates,
                problem.values,
            ),
            before,
        )

    def test_fof_and_cnf_keep_their_existing_query_syntax(self) -> None:
        for text in ("fof(a, axiom, p(a)).", "cnf(a, axiom, p(X))."):
            with self.subTest(text=text):
                problem = tptp.parse(text)
                self.assertFalse(problem.typed)
                with self.assertRaises(SyntaxError):
                    problem.parse_formula("! [X: $i] : p(X)")
        self.assertEqual(tptp.parse_formula("1 = 1.0").value, True)
        with self.assertRaises(NotImplementedError):
            tptp.parse("fof(a, axiom, $distinct(a,b)).")


class TestTFFErrors(unittest.TestCase):
    def test_invalid_types_and_uses_raise_syntax_errors(self) -> None:
        invalid = [
            "tff(a, type, alice: unknown).",
            "tff(a, axiom, ! [X: unknown] : X = X).",
            "tff(a, type, owns: person > $o).",  # conflicts with existing signature
            "tff(a, axiom, owns(book,alice)).",
            "tff(a, axiom, owns(alice)).",
            "tff(a, axiom, friend(book) = alice).",
            "tff(a, axiom, alice = book).",
            "tff(a, axiom, $distinct(alice,book)).",
            "tff(a, axiom, ! [X: person] : undeclared(X)).",  # defaults to $i
            "tff(a, axiom, owns(X,book)).",
            "tff(a, axiom, ! [X: person,X: item] : owns(alice,X)).",
            "tff(a, axiom, friend(alice)).",  # function used as predicate
            "tff(a, axiom, owns(owns(alice,book),book)).",  # predicate used as term
        ]
        for statement in invalid:
            with self.subTest(statement=statement), self.assertRaises(SyntaxError):
                tptp.parse(TYPES + statement)

    def test_type_declarations_cannot_reinterpret_previous_uses(self) -> None:
        with self.assertRaises(SyntaxError):
            tptp.parse("""
                tff(person_type, type, person: $tType).
                tff(fact, axiom, p(a)).
                tff(a_type, type, a: person).
            """)
        with self.assertRaises(SyntaxError):
            tptp.parse("""
                tff(a_type, type, a: person).
                tff(person_type, type, person: $tType).
            """)

    def test_excluded_typed_constructs_raise_not_implemented(self) -> None:
        unsupported = [
            "tff(a, type, n: $int).",
            "tff(a, type, q: $rat).",
            "tff(a, type, x: $real).",
            "tff(a, axiom, p(1)).",
            "tff(a, axiom, 1 = 1.0).",
            "tff(a, axiom, $less(1,2)).",
            "tff(a, type, list: $tType > $tType).",
            "tff(a, type, id: !>[A: $tType] : (A > A)).",
            "tff(a, axiom, ! [A: $tType] : $true).",
            "tff(a, type, p: $o > $o).",
            "tff(a, axiom, ! [B: $o] : B).",
            "tff(a, axiom, p($ite($true,a,b))).",
            "tff(a, axiom, p($let(f: $i > $i, f(X):=X, f(a)))).",
            "tff(a, axiom, p((q & r))).",
            "tff(a, axiom, p(q & r)).",
            "tff(a, axiom, p(a=b)).",
            "tff(a, axiom, p(~q)).",
            "tff(a, axiom, p(! [X] : q(X))).",
            "tff(a, axiom, p($true)).",
            "tff(a, type, $less: ($int * $int) > $o).",
            "tff(a, axiom, [a,b] = [a,b]).",
            "thf(a, axiom, $true).",
        ]
        for statement in unsupported:
            with self.subTest(statement=statement), self.assertRaises(NotImplementedError):
                tptp.parse(statement)

    def test_type_role_is_only_allowed_for_type_declarations(self) -> None:
        for statement in ("tff(a, type, p(a)).", "tff(a, axiom, p: $i > $o)."):
            with self.subTest(statement=statement), self.assertRaises(SyntaxError):
                tptp.parse(statement)
        with self.assertRaises(NotImplementedError):
            tptp.parse("fof(a, type, p(a)).")


class TestTFFFiles(unittest.TestCase):
    def test_included_declarations_and_selections_keep_their_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = pathlib.Path(directory)
            (folder / "types.ax").write_text(TYPES, encoding="utf-8")
            (folder / "main.p").write_text(
                "include('types.ax',[person_type,item_type,alice_type,book_type,owns_type]).\n"
                "tff(fact, axiom, owns(alice,book)).\n",
                encoding="utf-8",
            )
            problem = tptp.parse_file(folder / "main.p")
            self.assertTrue(problem.typed)
            self.assertNotIn("friend", problem.functions)
            self.assertEqual(problem.signatures["owns"].args, ("person", "item"))
            self.assertEqual(len(problem.with_role("type")), 5)
            (folder / "main.p").write_text("include('types.ax',[alice_type]).\n", encoding="utf-8")
            with self.assertRaises(SyntaxError):
                tptp.parse_file(folder / "main.p")

    def test_type_error_in_include_names_the_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = pathlib.Path(directory)
            (folder / "bad.ax").write_text("tff(a, type, a: missing).", encoding="utf-8")
            (folder / "main.p").write_text("include('bad.ax').", encoding="utf-8")
            with self.assertRaisesRegex(SyntaxError, "bad.ax"):
                tptp.parse_file(folder / "main.p")

    def test_mixed_files_reject_numeric_literals_in_either_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = pathlib.Path(directory)
            typed = "tff(typed, axiom, $true).\n"
            included = "include('numeric.ax').\n"
            for language in ("fof", "cnf"):
                (folder / "numeric.ax").write_text(
                    f"{language}(literal, axiom, 1 = 1.0).", encoding="utf-8"
                )
                self.assertFalse(tptp.parse_file(folder / "numeric.ax").typed)
                for text in (typed + included, included + typed):
                    (folder / "main.p").write_text(text, encoding="utf-8")
                    with (
                        self.subTest(language=language, text=text),
                        self.assertRaisesRegex(NotImplementedError, "numeric.ax: Numeric literals"),
                    ):
                        tptp.parse_file(folder / "main.p")

    def test_included_defaults_cannot_be_retyped_by_later_declarations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = pathlib.Path(directory)
            (folder / "uses.ax").write_text("fof(fact, axiom, p(a)).", encoding="utf-8")
            (folder / "types.ax").write_text(
                "tff(person_type, type, person: $tType).\n"
                "tff(p_type, type, p: person > $o).\n"
                "tff(a_type, type, a: person).\n",
                encoding="utf-8",
            )
            (folder / "main.p").write_text(
                "include('types.ax').\ninclude('uses.ax').\n", encoding="utf-8"
            )
            problem = tptp.parse_file(folder / "main.p")
            self.assertEqual(problem.signatures["p"].args, ("person",))
            (folder / "main.p").write_text(
                "include('uses.ax').\ninclude('types.ax').\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(SyntaxError, "types.ax: Conflicting type declaration"):
                tptp.parse_file(folder / "main.p")

    def test_mixed_default_typed_and_untyped_statements(self) -> None:
        problem = tptp.parse("""
            tff(p_type, type, p: $i > $o).
            fof(fact, axiom, p(a)).
            cnf(clause, axiom, ~p(X) | q(X)).
            tff(rule, axiom, ! [X] : (q(X) => p(X))).
        """)
        self.assertTrue(problem.typed)
        self.assertEqual(problem.predicates, {"p": 1, "q": 1})
        self.assertEqual(problem.signatures["q"].args, ("$i",))
        self.assertEqual(len(problem.with_role("axiom")), 3)
