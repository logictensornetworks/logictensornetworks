"""The simple FOL syntax reads into the shared tree and evaluates like native LTN."""

import pathlib
import unittest

import pytest
import tensorflow as tf

import ltn

pytest.importorskip("lark")
from ltn.parser import Grounding, fol
from ltn.parser.tree import Atom, BinOp, Chain, Not, Quant, Var

p, q, r = (Atom(name) for name in "pqr")


class TestSyntax(unittest.TestCase):
    def test_precedence_and_quantifier_scope(self) -> None:
        cases = {
            "p and q or r": Chain("|", (Chain("&", (p, q)), r)),
            "not p and q": Chain("&", (Not(p), q)),
            "p -> q -> r": BinOp("=>", p, BinOp("=>", q, r)),
            "p <-> q -> r": BinOp("<=>", p, BinOp("=>", q, r)),
            "(p or q) and r": Chain("&", (Chain("|", (p, q)), r)),
            "p and forall x: D. s(x) or q": Chain(
                "&", (p, Quant("!", ("x",), Chain("|", (Atom("s", (Var("x"),)), q)), ("D",)))
            ),
            "exists x, y: A, z: B. s(x, y, z)": Quant(
                "?",
                ("x", "y", "z"),
                Atom("s", (Var("x"), Var("y"), Var("z"))),
                ("A", "A", "B"),
            ),
            "forall_x and android": Chain("&", (Atom("forall_x"), Atom("android"))),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(fol.parse_formula(text), expected)

    def test_equivalence_cannot_chain_inside_a_quantifier(self) -> None:
        for text in (
            "p <-> q <-> r",
            "forall x: A. p(x) <-> q(x) <-> r",
            "not exists x: A. p(x) <-> q <-> r",
            "p -> forall x: A. exists y: B. q(x) <-> r(y) <-> s",
        ):
            column = text.rindex("<->") + 1
            with self.subTest(text=text):
                with self.assertRaisesRegex(SyntaxError, f"Unexpected input at column {column}:"):
                    fol.parse_formula(text)
                with self.assertRaisesRegex(SyntaxError, f"In line 2: .*column {column}:"):
                    fol.parse("s\n" + text)

    def test_chained_equivalence_is_reported_before_errors_in_the_tail(self) -> None:
        for text in (
            "p <-> q <-> (",
            "p <-> q <-> )",
            "p <-> q <-> @",
            "p <-> q <-> r\n",
            "p <-> q <->\r\n@",
            "p <-> q <-> r and (t <-> a <-> b)",
        ):
            with self.subTest(text=text), self.assertRaisesRegex(SyntaxError, "at column 9:"):
                fol.parse_formula(text)

    def test_equivalence_scope_with_parentheses(self) -> None:
        def forall(body):
            return Quant("!", ("x",), body, ("A",))

        cases = {
            "forall x: A. (p <-> q) <-> r": forall(BinOp("<=>", BinOp("<=>", p, q), r)),
            "forall x: A. p <-> (q <-> r)": forall(BinOp("<=>", p, BinOp("<=>", q, r))),
            "(forall x: A. p <-> q) <-> r": BinOp("<=>", forall(BinOp("<=>", p, q)), r),
            "p <-> forall x: A. q <-> r": BinOp("<=>", p, forall(BinOp("<=>", q, r))),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(fol.parse_formula(text), expected)

    def test_one_axiom_per_line_with_comments(self) -> None:
        problem = fol.parse("""
            # People
            forall x: Person. smokes(x) -> cancer(x)  # a cause

            forall x, y: Person. friends(x, y) -> friends(y, x)
        """)
        self.assertEqual([s.name for s in problem.statements], ["line 3", "line 5"])
        self.assertEqual([s.role for s in problem.statements], ["axiom", "axiom"])
        self.assertEqual(problem.predicates, {"smokes": 1, "cancer": 1, "friends": 2})

    def test_errors_name_the_line(self) -> None:
        cases = {
            "p\nforall x: Person. smokes(xx)": "In line 2: Variable xx is not bound",
            "p\nforall x: Person smokes(x)": "In line 2: Unexpected input at column 18",
            "p <-> q <-> r": "In line 1: Unexpected input",
        }
        for text, message in cases.items():
            with self.subTest(text=text), self.assertRaisesRegex(SyntaxError, message):
                fol.parse(text)
        with self.assertRaisesRegex(NotImplementedError, "In line 2: .* different arities"):
            fol.parse("forall x: A. s(x)\nforall x: A. s(x, x)")

    def test_keyword_prefix_names_and_adjacent_parentheses(self) -> None:
        cases = {
            "android or orphan": Chain("|", (Atom("android"), Atom("orphan"))),
            "notable and forall_x": Chain("&", (Atom("notable"), Atom("forall_x"))),
            "p and(q or r)": Chain("&", (p, Chain("|", (q, r)))),
            "(p)or(q)": Chain("|", (p, q)),
            "not(p)": Not(p),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(fol.parse(text).statements[0].formula, expected)

    def test_missing_connectives_do_not_split_names(self) -> None:
        for text in (
            "p anderson",
            "p orphan",
            "forall x: D. p(x) android(x)",
            "forall x: D. p(x) orphan(x)",
        ):
            with self.subTest(text=text), self.assertRaisesRegex(SyntaxError, "In line 2:"):
                fol.parse("r\n" + text)

    def test_quantifier_bindings_reject_repeated_names(self) -> None:
        for text in (
            "forall x, x: A. p(x)",
            "forall x: A, x: B. p(x)",
            "exists x, y: A, x: B. p(x, y)",
            "forall z: A. exists x: A, x: B. p(z, x)",
        ):
            with self.subTest(text=text), self.assertRaisesRegex(SyntaxError, "In line 2:"):
                fol.parse("r\n" + text)


class TestLabelledSubsets(unittest.TestCase):
    def test_a_predicate_applies_to_every_domain(self) -> None:
        """Labelled subsets of the data are domains of their own, as in native LTN."""
        problem = fol.parse("""
            forall x: Positive. a(x)
            forall x: Negative. not a(x)
        """)
        positives, negatives = [[0.2, 1.0], [0.4, 0.9]], [[0.8, -0.3]]
        a = ltn.Predicate.Lambda(lambda x: tf.sigmoid(tf.reduce_sum(x, axis=1)))
        grounding = Grounding(
            problem,
            domains={
                "Positive": [ltn.Constant(v, False) for v in positives],
                "Negative": [ltn.Constant(v, False) for v in negatives],
            },
        )
        grounding.predicates["a"] = a
        forall = grounding.quantifiers["!"]
        native = [
            forall(x := ltn.Variable("x", positives), a(x)),
            forall(x := ltn.Variable("x", negatives), grounding.Not(a(x))),
        ]
        for statement, expected in zip(problem.statements, native, strict=True):
            textual = grounding.evaluate(statement.formula)
            tf.debugging.assert_near(textual.tensor, expected.tensor, atol=1e-6)


class TestGrounding(unittest.TestCase):
    def setUp(self) -> None:
        self.problem = fol.parse("forall x: Sample. exists y: Target. matches(x, y)")
        self.samples = [ltn.Constant([-1.0, 0.0], True), ltn.Constant([1.0, 1.0], True)]
        self.targets = [ltn.Constant([value], False) for value in (0.0, 0.5, 1.5)]
        self.grounding = Grounding(
            self.problem, domains={"Sample": self.samples, "Target": self.targets}
        )
        self.matches = ltn.Predicate.Lambda(
            lambda args: tf.exp(-tf.square(tf.reduce_sum(args[0], axis=1) - args[1][:, 0]))
        )
        self.grounding.predicates["matches"] = self.matches

    def native(self) -> ltn.core.Formula:
        x = ltn.Variable("x", tf.stack([c.tensor for c in self.samples]))
        y = ltn.Variable("y", tf.stack([c.tensor for c in self.targets]))
        forall, exists = self.grounding.quantifiers["!"], self.grounding.quantifiers["?"]
        return forall(x, exists(y, self.matches([x, y])))

    def test_domains_come_from_quantifiers(self) -> None:
        textual = self.grounding.evaluate(self.problem.statements[0].formula)
        tf.debugging.assert_near(textual.tensor, self.native().tensor, atol=1e-6)
        self.assertEqual(textual.free_vars, [])

    def test_text_queries_use_the_same_domains(self) -> None:
        query = self.grounding.evaluate("exists y: Target. forall x: Sample. matches(x, y)")
        x = ltn.Variable("x", tf.stack([c.tensor for c in self.samples]))
        y = ltn.Variable("y", tf.stack([c.tensor for c in self.targets]))
        forall, exists = self.grounding.quantifiers["!"], self.grounding.quantifiers["?"]
        tf.debugging.assert_near(
            query.tensor, exists(y, forall(x, self.matches([x, y]))).tensor, atol=1e-6
        )
        with self.assertRaisesRegex(SyntaxError, "Unknown domain Label"):
            self.grounding.evaluate("forall x: Label. matches(x, x)")

    def test_text_queries_reject_repeated_bindings(self) -> None:
        for query in (
            "forall x, x: Sample. exists y: Target. matches(x, y)",
            "forall x: Sample, x: Target. matches(x, x)",
            "forall x: Sample. exists y: Sample, y: Target. matches(x, y)",
        ):
            for formula in (query, fol.parse_formula(query)):
                with (
                    self.subTest(query=query, text=isinstance(formula, str)),
                    self.assertRaisesRegex(SyntaxError, "same variable more than once"),
                ):
                    self.grounding.evaluate(formula)

    def test_nested_shadowing_preserves_the_outer_binding(self) -> None:
        text = (
            "forall x: Sample. (exists x: Target. matches(x, x)) "
            "and exists y: Target. matches(x, y)"
        )
        problem = fol.parse(text)
        x = ltn.Variable("x", tf.stack([c.tensor for c in self.samples]))
        y = ltn.Variable("y", tf.stack([c.tensor for c in self.targets]))
        forall, exists = self.grounding.quantifiers["!"], self.grounding.quantifiers["?"]
        native = forall(
            x,
            self.grounding.connectives["&"](
                exists(y, self.matches([y, y])), exists(y, self.matches([x, y]))
            ),
        )
        for query in (text, problem.statements[0].formula):
            with self.subTest(query=query):
                actual = self.grounding.evaluate(query)
                tf.debugging.assert_near(actual.tensor, native.tensor, atol=1e-6)
                self.assertEqual(actual.free_vars, [])

    def test_text_queries_do_not_split_predicate_names(self) -> None:
        grounding = Grounding(fol.parse("p and roid and phan"))
        for query in ("p android", "p orphan"):
            with self.subTest(query=query), self.assertRaises(SyntaxError):
                grounding.evaluate(query)

    def test_training_learns_the_domain_individuals(self) -> None:
        before = float(self.grounding.sat())
        self.grounding.train(50)
        self.assertGreater(float(self.grounding.sat()), before)


def test_readme_example_runs(capsys) -> None:
    """Runs the example of the Simple FOL section of ltn/parser/README.md as it is written there,
    and checks the values its comments show."""
    readme = pathlib.Path(__file__).parent.parent / "ltn" / "parser" / "README.md"
    section = readme.read_text(encoding="utf-8").split("\n## Simple FOL\n")[1]
    example = section.split("```python\n")[1].split("```")[0]
    exec(example, {})
    assert capsys.readouterr().out.split() == ["0.4501", "0.8529", "0.8462"]


if __name__ == "__main__":
    unittest.main()
