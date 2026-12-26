"""Source variable names do not interfere with internal LTN tensor-axis labels."""

import unittest

import pytest
import tensorflow as tf

import ltn

pytest.importorskip("lark")
from ltn.parser import Grounding, fol
from ltn.parser.tree import Atom, Problem, Quant, Signature, Statement, TypeDecl, Var


class TestSourceVariableLabels(unittest.TestCase):
    def grounding(self, source: str | Problem) -> Grounding:
        problem = fol.parse(source) if isinstance(source, str) else source
        values = {"Left": [0.2, 0.7], "Right": [-0.4, 0.1, 0.5]}
        grounding = Grounding(
            problem,
            embedding_size=1,
            domains={
                name: [ltn.Constant([value], trainable=True) for value in values[name]]
                for name in problem.types - {"$i"}
            },
        )
        if "good" in problem.predicates:
            grounding.predicates["good"] = ltn.Predicate.Lambda(lambda x: tf.sigmoid(x[:, 0]))
        if "pair" in problem.predicates:
            grounding.predicates["pair"] = ltn.Predicate.Lambda(
                lambda args: tf.sigmoid(args[0][:, 0] + 2.0 * args[1][:, 0])
            )
        return grounding

    def assert_matches_native(self, grounding, formula, native) -> None:
        params = grounding.trainable_variables
        self.assertTrue(params)
        with tf.GradientTape(persistent=True) as tape:
            actual = grounding.evaluate(formula, tape=tape)
            expected = native(tape)
        self.assertEqual(actual.free_vars, [])
        tf.debugging.assert_near(actual.tensor, expected.tensor, atol=1e-6)
        actual_grads = tape.gradient(actual.tensor, params)
        expected_grads = tape.gradient(expected.tensor, params)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            self.assertIsNotNone(actual_grad)
            self.assertIsNotNone(expected_grad)
            tf.debugging.assert_all_finite(actual_grad, "The source label broke its gradient.")
            tf.debugging.assert_near(actual_grad, expected_grad, atol=1e-6)

    def test_reserved_prefixes_in_statements_and_queries(self) -> None:
        for name in ("diagnosis", "_flatValue"):
            with self.subTest(name=name):
                source = f"forall {name}: Left. good({name})"
                grounding = self.grounding(source)

                def native(tape):
                    x = ltn.Variable.from_constants("x", grounding.domains["Left"], tape=tape)
                    return grounding.quantifiers["!"](x, grounding.predicates["good"](x))

                for formula in (source, grounding.problem.statements[0].formula):
                    with self.subTest(query=isinstance(formula, str)):
                        self.assert_matches_native(grounding, formula, native)

    def test_sanitized_names_remain_independent_in_one_quantifier(self) -> None:
        for left, right in (("diagnosis", "_diagnosis"), ("_flatValue", "__flatValue")):
            with self.subTest(left=left, right=right):
                source = f"forall {left}: Left, {right}: Right. pair({left}, {right})"
                grounding = self.grounding(source)

                def native(tape):
                    x = ltn.Variable.from_constants("x", grounding.domains["Left"], tape=tape)
                    y = ltn.Variable.from_constants("y", grounding.domains["Right"], tape=tape)
                    return grounding.quantifiers["!"]([x, y], grounding.predicates["pair"]([x, y]))

                self.assert_matches_native(grounding, source, native)

    def test_nested_names_and_shadowing_preserve_outer_bindings(self) -> None:
        source = (
            "forall diagnosis: Left. "
            "(exists _diagnosis: Right. pair(diagnosis, _diagnosis)) and "
            "(exists diagnosis: Right. good(diagnosis))"
        )
        grounding = self.grounding(source)

        def native(tape):
            x = ltn.Variable.from_constants("x", grounding.domains["Left"], tape=tape)
            y = ltn.Variable.from_constants("y", grounding.domains["Right"], tape=tape)
            z = ltn.Variable.from_constants("z", grounding.domains["Right"], tape=tape)
            exists, forall = grounding.quantifiers["?"], grounding.quantifiers["!"]
            return forall(
                x,
                grounding.connectives["&"](
                    exists(y, grounding.predicates["pair"]([x, y])),
                    exists(z, grounding.predicates["good"](z)),
                ),
            )

        self.assert_matches_native(grounding, source, native)

    def test_training_with_reserved_source_label_updates_domain_individuals(self) -> None:
        grounding = self.grounding("forall diagnosis: Left. good(diagnosis)")
        before = float(grounding.sat())
        initial = [individual.tensor.numpy().copy() for individual in grounding.domains["Left"]]
        grounding.train(2, optimizer=tf.keras.optimizers.SGD(0.1))
        self.assertGreater(float(grounding.sat()), before)
        for individual, value in zip(grounding.domains["Left"], initial, strict=True):
            self.assertGreater(float(individual.tensor[0]), float(value[0]))

    def test_shared_typed_tree_accepts_the_same_source_names(self) -> None:
        formula = Quant("!", ("diagnosis",), Atom("good", (Var("diagnosis"),)), ("Left",))
        problem = Problem(
            [
                Statement("domain", "type", TypeDecl("Left", Signature((), "$tType"))),
                Statement("predicate", "type", TypeDecl("good", Signature(("Left",), "$o"))),
                Statement("rule", "axiom", formula),
            ],
            parse_formula=fol.parse_formula,
        )
        grounding = self.grounding(problem)

        def native(tape):
            x = ltn.Variable.from_constants("x", grounding.domains["Left"], tape=tape)
            return grounding.quantifiers["!"](x, grounding.predicates["good"](x))

        self.assert_matches_native(grounding, formula, native)
