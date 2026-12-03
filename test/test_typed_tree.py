"""Explicitly typed trees work without a TPTP reader or its language policies."""

import unittest

import tensorflow as tf

import ltn
from ltn.parser import Grounding
from ltn.parser.tree import Atom, Fn, Problem, Quant, Signature, Statement, TypeDecl, Var


def declaration(name: str, args: tuple[str, ...], result: str) -> Statement:
    """Declare a sort or symbol directly in the common tree."""
    return Statement(name + "_type", "type", TypeDecl(name, Signature(args, result)))


def explicit_problem(*formulas: object) -> Problem:
    """A typed tree whose reader, if called, accepts a constant name as a query."""
    return Problem(
        [
            declaration("sample", (), "$tType"),
            declaration("a", (), "sample"),
            declaration("p", ("sample",), "$o"),
            *(Statement(f"fact{i}", "axiom", formula) for i, formula in enumerate(formulas)),
        ],
        lambda name: Atom("p", (Fn(name),)),
    )


class TestTypedTree(unittest.TestCase):
    def literal_problem(self, literals: list[tuple[str, str, int]]) -> Problem:
        """Declare opaque literal identities in two domains with different feature shapes."""
        return Problem(
            [
                declaration("left", (), "$tType"),
                declaration("right", (), "$tType"),
                *(declaration(name, (), sort) for name, sort, _ in literals),
                *(
                    Statement(
                        name,
                        "conjecture",
                        Atom("=", (Fn(name, value=("opaque", value)), Fn(name))),
                    )
                    for name, _, value in literals
                ),
            ],
            lambda name: Atom("=", (Fn(name), Fn(name))),
        )

    def test_literal_identity_is_scoped_to_its_sort(self) -> None:
        problem = self.literal_problem([("a", "left", 1), ("alias", "left", 1), ("b", "right", 1)])
        grounding = Grounding(problem)
        self.assertIs(grounding.constants["a"], grounding.constants["alias"])
        self.assertIsNot(grounding.constants["a"], grounding.constants["b"])
        self.assertEqual(grounding.domains, {"left": ["a"], "right": ["b"]})
        grounding.constants["a"] = grounding.constants["alias"] = ltn.Constant([0.2, 0.4], True)
        grounding.constants["b"] = ltn.Constant([0.8], True)
        self.assertEqual(len(grounding.trainable_variables), 2)
        self.assertEqual(float(grounding.sat()), 1.0)
        grounding.constants["alias"] = ltn.Constant([0.2, 0.4], True)
        with self.assertRaisesRegex(ValueError, "same interpreted value"):
            grounding.sat()

    def test_implicit_distinctness_compares_only_within_each_sort(self) -> None:
        problem = self.literal_problem(
            [
                ("a", "left", 1),
                ("b", "left", 2),
                ("e", "left", 5),
                ("c", "right", 3),
                ("d", "right", 4),
            ]
        )
        grounding = Grounding(problem)
        for name, tensor in zip(
            ("a", "b", "e", "c", "d"),
            ([0.2, 0.4], [0.7, -0.2], [0.9, 0.8], [0.5], [1.2]),
            strict=True,
        ):
            grounding.constants[name] = ltn.Constant(tensor, True)
        with tf.GradientTape(persistent=True) as tape:
            actual = grounding.sat(tape=tape)
            inequalities = [
                grounding.Not(
                    grounding.predicates["="]([grounding.constants[a], grounding.constants[b]])
                ).tensor
                for a, b in (
                    ("a", "b"),
                    ("a", "e"),
                    ("b", "a"),
                    ("b", "e"),
                    ("e", "a"),
                    ("e", "b"),
                    ("c", "d"),
                    ("d", "c"),
                )
            ]
            distinct = ltn.core.Formula(
                grounding.quantifiers["!"].aggreg_op(tf.stack(inequalities), axis=0), []
            )
            expected = grounding.aggregator([distinct])
        tf.debugging.assert_near(actual, expected.tensor)
        for parameter in grounding.trainable_variables:
            gradient = tape.gradient(actual, parameter)
            self.assertIsNotNone(gradient)
            tf.debugging.assert_near(gradient, tape.gradient(expected.tensor, parameter))

    def test_language_metadata_does_not_select_typing_policy(self) -> None:
        formula = Atom("p", (Fn("one", value=("number", 1)),))
        problem = Problem([Statement("fact", "axiom", formula, language="tff")], lambda _: formula)
        self.assertFalse(problem.typed)
        self.assertEqual(problem.values["one"], ("number", 1))

    def test_typed_symbols_require_explicit_signatures(self) -> None:
        for formula in (Atom("unknown"), Atom("unknown", (Fn("other"),))):
            with self.subTest(formula=formula), self.assertRaisesRegex(SyntaxError, "unknown"):
                explicit_problem(formula)
            with self.subTest(query=formula), self.assertRaisesRegex(SyntaxError, "unknown"):
                explicit_problem().validate_formula(formula)

    def test_typed_binders_require_explicit_sorts(self) -> None:
        declarations = [declaration("p", ("$i",), "$o")]
        formula = Quant("!", ("X",), Atom("p", (Var("X"),)))
        with self.assertRaisesRegex(SyntaxError, "type|sort"):
            Problem(declarations + [Statement("rule", "axiom", formula)], lambda _: formula)

    def test_literal_values_do_not_override_declared_types(self) -> None:
        for value in (7, ("number", 1), ("distinct object", "one")):
            with self.subTest(value=value):
                formula = Atom("p", (Fn("a", value=value),))
                problem = explicit_problem(formula)
                problem.validate_formula(formula)
                self.assertEqual(problem.values, {"a": value})
                self.assertEqual(problem.signatures["a"], Signature((), "sample"))

    def test_numeric_type_names_are_opaque_to_the_common_tree(self) -> None:
        for sort in ("$int", "$rat", "$real"):
            with self.subTest(sort=sort):
                formula = Quant("!", ("X",), Atom("p", (Var("X"),)), (sort,))
                problem = Problem(
                    [
                        declaration(sort, (), "$tType"),
                        declaration("p", (sort,), "$o"),
                        Statement("rule", "axiom", formula),
                    ],
                    lambda _: formula,
                )
                self.assertEqual(problem.signatures["p"].args, (sort,))

    def test_explicit_types_still_check_scope_and_arguments(self) -> None:
        for formula in (
            Atom("p", (Var("X"),)),
            Quant("!", ("X",), Atom("p", (Var("X"),)), ("$i",)),
            Atom("p", (Fn("a"), Fn("a"))),
        ):
            with self.subTest(formula=formula), self.assertRaises(SyntaxError):
                explicit_problem(formula)

    def test_direct_typed_tree_preserves_native_values_and_gradients(self) -> None:
        formula = Quant("!", ("X",), Atom("p", (Var("X"),)), ("sample",))
        problem = explicit_problem(Atom("p", (Fn("a", value=("number", 1)),)), formula)
        grounding = Grounding(problem, embedding_size=1)
        a = ltn.Constant([0.4], trainable=True)
        grounding.constants["a"] = a
        grounding.predicates["p"] = ltn.Predicate.Lambda(lambda x: tf.sigmoid(x[:, 0]))
        with tf.GradientTape(persistent=True) as tape:
            actual = grounding.evaluate(formula, tape=tape)
            x = ltn.Variable.from_constants("X", [a], tape=tape)
            expected = grounding.quantifiers["!"](x, grounding.predicates["p"](x))
        tf.debugging.assert_near(actual.tensor, expected.tensor)
        actual_gradient = tape.gradient(actual.tensor, a.tensor)
        self.assertIsNotNone(actual_gradient)
        tf.debugging.assert_positive(tf.reduce_sum(tf.abs(actual_gradient)))
        tf.debugging.assert_near(actual_gradient, tape.gradient(expected.tensor, a.tensor))
        tf.debugging.assert_near(
            grounding.evaluate("a").tensor, grounding.predicates["p"](a).tensor
        )
