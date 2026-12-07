"""Typed domains preserve native LTN values, gradients and training behavior."""

import unittest

import numpy as np
import pytest
import tensorflow as tf

import ltn

pytest.importorskip("lark")
from ltn.parser import Grounding, tptp
from ltn.parser.tree import Atom, Quant, Var

CLASSIFICATION = """
    tff(sample_type, type, sample: $tType).
    tff(label_type, type, label: $tType).
    tff(classified_type, type, classified: (sample * label) > $o).
    tff(rule, axiom, ! [X: sample] : ? [Y: label] : classified(X,Y)).
"""


def classification() -> Grounding:
    """Two trainable vectors and three scalar labels, with a fixed predicate."""
    grounding = Grounding(
        tptp.parse(CLASSIFICATION),
        domains={
            "sample": [ltn.Constant([0.2, 0.4], True), ltn.Constant([0.6, -0.1], True)],
            "label": [ltn.Constant([v], True) for v in (-0.5, 0.3, 1.0)],
        },
    )
    grounding.predicates["classified"] = ltn.Predicate.Lambda(
        lambda args: tf.sigmoid(tf.reduce_sum(args[0], axis=1) - args[1][:, 0])
    )
    return grounding


def native_classification(grounding: Grounding, tape: tf.GradientTape) -> ltn.core.Formula:
    """Build the same quantified formula directly through the native API."""
    x = ltn.Variable.from_constants("X", grounding.domains["sample"], tape=tape)
    y = ltn.Variable.from_constants("Y", grounding.domains["label"], tape=tape)
    return grounding.quantifiers["!"](
        x, grounding.quantifiers["?"](y, grounding.predicates["classified"]([x, y]))
    )


class TestTypedGrounding(unittest.TestCase):
    def test_separate_domains_match_native_values_and_gradients(self) -> None:
        grounding = classification()
        params = [c.tensor for domain in grounding.domains.values() for c in domain]
        with tf.GradientTape(persistent=True) as tape:
            actual = grounding.evaluate(grounding.problem.with_role("axiom")[0].formula, tape=tape)
            expected = native_classification(grounding, tape)
        self.assertEqual(actual.free_vars, [])
        tf.debugging.assert_near(actual.tensor, expected.tensor)
        for actual_grad, expected_grad in zip(
            tape.gradient(actual.tensor, params),
            tape.gradient(expected.tensor, params),
            strict=True,
        ):
            self.assertIsNotNone(actual_grad)
            self.assertGreater(float(tf.reduce_sum(tf.abs(actual_grad))), 0.0)
            np.testing.assert_allclose(actual_grad, expected_grad, rtol=1e-5, atol=1e-7)
        self.assertEqual({id(p) for p in grounding.trainable_variables}, {id(p) for p in params})

    def test_train_updates_domain_constants_like_native_optimizer_step(self) -> None:
        grounding = classification()
        params = grounding.trainable_variables
        with tf.GradientTape() as tape:
            expected_sat = grounding.aggregator([native_classification(grounding, tape)]).tensor
            loss = 1.0 - expected_sat
        gradients = tape.gradient(loss, params)
        expected = [p.numpy() - 0.1 * g.numpy() for p, g in zip(params, gradients, strict=True)]
        actual_sat = grounding.train(1, optimizer=tf.keras.optimizers.SGD(0.1))
        self.assertAlmostEqual(actual_sat, float(expected_sat), places=6)
        for param, value in zip(params, expected, strict=True):
            np.testing.assert_allclose(param.numpy(), value, rtol=1e-5, atol=1e-7)

    def test_refute_uses_typed_domains_and_returns_final_grounding(self) -> None:
        grounding = classification()
        query = "? [X: sample] : ? [Y: label] : classified(X,Y)"
        params = grounding.trainable_variables
        with tf.GradientTape() as tape:
            x = ltn.Variable.from_constants("X", grounding.domains["sample"], tape=tape)
            y = ltn.Variable.from_constants("Y", grounding.domains["label"], tape=tape)
            truth = grounding.quantifiers["?"](
                x, grounding.quantifiers["?"](y, grounding.predicates["classified"]([x, y]))
            ).tensor
            satisfaction = grounding.aggregator([native_classification(grounding, tape)]).tensor
            loss = truth + tf.keras.activations.elu(10.0 * (0.7 - satisfaction), alpha=0.05)
        gradients = tape.gradient(loss, params)
        expected = [p.numpy() - 0.02 * g.numpy() for p, g in zip(params, gradients, strict=True)]
        final_sat, final_truth = grounding.refute(
            query, q=0.7, steps=1, optimizer=tf.keras.optimizers.SGD(0.02)
        )
        for param, value in zip(params, expected, strict=True):
            np.testing.assert_allclose(param.numpy(), value, rtol=1e-5, atol=1e-7)
        self.assertAlmostEqual(final_sat, float(grounding.sat()), places=6)
        self.assertAlmostEqual(final_truth, float(grounding.evaluate(query).tensor), places=6)

    def test_declared_constants_supply_only_their_own_sort(self) -> None:
        problem = tptp.parse("""
            tff(s, type, sample: $tType).
            tff(l, type, label: $tType).
            tff(a_t, type, a: sample).
            tff(b_t, type, b: label).
            tff(c_t, type, c: $i).
            tff(p_t, type, p: sample > $o).
            tff(rule, axiom, ! [X: sample] : p(X)).
        """)
        grounding = Grounding(problem, embedding_size=1)
        grounding.constants["a"] = ltn.Constant([0.2], False)
        grounding.constants["b"] = ltn.Constant([0.8], False)
        grounding.constants["c"] = ltn.Constant([0.9], False)
        grounding.predicates["p"] = ltn.Predicate.Lambda(lambda x: x[:, 0])
        self.assertEqual(grounding.individuals(sort="sample"), [grounding.constants["a"]])
        self.assertEqual(grounding.individuals(sort="label"), [grounding.constants["b"]])
        self.assertEqual(grounding.individuals(), [grounding.constants["c"]])
        x = ltn.Variable("X", [[0.2]])
        expected = grounding.quantifiers["!"](x, grounding.predicates["p"](x)).tensor
        tf.debugging.assert_near(
            grounding.evaluate(problem.with_role("axiom")[0].formula).tensor, expected
        )

    def test_nested_shadowing_keeps_outer_and_inner_domains_independent(self) -> None:
        grounding = Grounding(
            tptp.parse("""
                tff(s, type, sample: $tType).
                tff(l, type, label: $tType).
                tff(p_t, type, p: sample > $o).
                tff(q_t, type, q: label > $o).
                tff(rule, axiom,
                    ! [X: sample] : (p(X) & ? [X: label] : q(X))).
            """),
            domains={
                "sample": [ltn.Constant([v], False) for v in (0.2, 0.7)],
                "label": [ltn.Constant([v], False) for v in (0.1, 0.4, 0.8)],
            },
        )
        grounding.predicates["p"] = ltn.Predicate.Lambda(lambda x: x[:, 0])
        grounding.predicates["q"] = ltn.Predicate.Lambda(lambda x: x[:, 0])
        x = ltn.Variable("Outer", [[0.2], [0.7]])
        y = ltn.Variable("Inner", [[0.1], [0.4], [0.8]])
        expected = grounding.quantifiers["!"](
            x,
            grounding.connectives["&"](
                grounding.predicates["p"](x),
                grounding.quantifiers["?"](y, grounding.predicates["q"](y)),
            ),
        )
        actual = grounding.evaluate(grounding.problem.with_role("axiom")[0].formula)
        tf.debugging.assert_near(actual.tensor, expected.tensor)

    def test_pair_projection_matches_diag_values_and_gradients(self) -> None:
        problem = tptp.parse("""
            tff(pair_t, type, pair: $tType).
            tff(item_t, type, item: $tType).
            tff(first_t, type, first: pair > item).
            tff(second_t, type, second: pair > item).
            tff(similar_t, type, similar: (item * item) > $o).
            tff(paired, axiom, ! [XY: pair] : similar(first(XY),second(XY))).
        """)
        pairs = [ltn.Constant([[a], [b]], True) for a, b in ((0.1, 0.3), (0.7, 0.2))]
        grounding = Grounding(problem, domains={"pair": pairs})
        grounding.functions["first"] = ltn.Function.Lambda(lambda t: t[:, 0])
        grounding.functions["second"] = ltn.Function.Lambda(lambda t: t[:, 1])
        similar = ltn.Predicate.Lambda(
            lambda args: tf.exp(-tf.reduce_sum(tf.square(args[0] - args[1]), axis=1))
        )
        grounding.predicates["similar"] = similar
        with tf.GradientTape(persistent=True) as tape:
            actual = grounding.evaluate(problem.with_role("axiom")[0].formula, tape=tape)
            values = tf.stack([c.tensor for c in pairs])
            x, y = ltn.Variable("X", values[:, 0]), ltn.Variable("Y", values[:, 1])
            expected = grounding.quantifiers["!"](ltn.diag(x, y), similar([x, y]))
        tf.debugging.assert_near(actual.tensor, expected.tensor)
        for grad, reference in zip(
            tape.gradient(actual.tensor, [p.tensor for p in pairs]),
            tape.gradient(expected.tensor, [p.tensor for p in pairs]),
            strict=True,
        ):
            self.assertIsNotNone(grad)
            np.testing.assert_allclose(grad, reference, rtol=1e-5, atol=1e-7)

    def test_empty_sort_is_required_only_when_used(self) -> None:
        grounding = Grounding(
            tptp.parse("""
            tff(s, type, sample: $tType).
            tff(p_t, type, p: sample > $o).
        """)
        )
        self.assertEqual(float(grounding.sat()), 1.0)
        self.assertEqual(float(grounding.evaluate("! [X: sample] : $true").tensor), 1.0)
        with self.assertRaisesRegex(ValueError, "sample"):
            grounding.evaluate("! [X: sample] : p(X)")

    def test_invalid_domain_configuration_is_rejected(self) -> None:
        problem = tptp.parse("""
            tff(s, type, sample: $tType).
            tff(l, type, label: $tType).
            tff(b_t, type, b: label).
            tff(p_t, type, p: sample > $o).
        """)
        with self.assertRaisesRegex(ValueError, "unknown_sort"):
            Grounding(problem, domains={"unknown_sort": []})
        grounding = Grounding(problem, domains={"sample": ["b"]})
        with self.assertRaisesRegex(ValueError, "sample|label"):
            grounding.evaluate("! [X: sample] : p(X)")
        grounding.domains["sample"] = [ltn.Variable("Open", [[1.0]])]
        with self.assertRaisesRegex(ValueError, "individual|free|closed"):
            grounding.evaluate("! [X: sample] : p(X)")

    def test_raw_ast_is_type_checked_before_evaluation(self) -> None:
        grounding = classification()
        invalid = Quant("!", ("X",), Atom("classified", (Var("X"), Var("X"))), ("sample",))
        with self.assertRaisesRegex((ValueError, SyntaxError), "label|type|sort"):
            grounding.evaluate(invalid)

    def test_retained_graph_reads_domain_constant_assignments(self) -> None:
        grounding = classification()
        optimizer = tf.keras.optimizers.SGD(0.0)
        before = grounding.train(1, optimizer=optimizer, reuse_graph=True)
        grounding.domains["sample"][0].tensor.assign([1.3, 2.1])
        expected = float(grounding.sat())
        after = grounding.train(1, reuse_graph=True)
        self.assertGreater(after, before)
        self.assertAlmostEqual(after, expected, places=6)

    def test_type_declarations_do_not_reset_retained_training(self) -> None:
        grounding, reference = classification(), classification()
        grounding.train(3, reuse_graph=True)
        grounding.train(3, reuse_graph=True, statements=grounding.problem.statements)
        reference.train(6, reuse_graph=True)
        for actual, expected in zip(
            grounding.trainable_variables, reference.trainable_variables, strict=True
        ):
            np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-6, atol=1e-8)

    def test_untyped_named_individuals_cannot_enter_custom_sorts(self) -> None:
        grounding = Grounding(tptp.parse("tff(s, type, sample: $tType)."), extra_individuals=1)
        grounding.domains["sample"] = ["_individual0"]
        with self.assertRaisesRegex(ValueError, "sample|\\$i"):
            grounding.individuals(sort="sample")

    def test_repeated_domain_rows_keep_weight_but_not_duplicate_parameters(self) -> None:
        grounding = classification()
        repeated = grounding.domains["sample"][0]
        grounding.domains["sample"].append(repeated)
        with tf.GradientTape() as tape:
            actual = grounding.evaluate(grounding.problem.with_role("axiom")[0].formula, tape=tape)
            expected = native_classification(grounding, tape)
        tf.debugging.assert_near(actual.tensor, expected.tensor)
        self.assertEqual(sum(p is repeated.tensor for p in grounding.trainable_variables), 1)

    def test_distinct_uses_configured_fuzzy_connectives(self) -> None:
        problem = tptp.parse("""
            tff(s, type, sample: $tType).
            tff(a_t, type, a: sample).
            tff(b_t, type, b: sample).
            tff(c_t, type, c: sample).
            tff(distinct, axiom, $distinct(a,b,c)).
        """)
        grounding = Grounding(problem, embedding_size=1)
        for name, value in zip(("a", "b", "c"), (0.1, 0.5, 0.9), strict=True):
            grounding.constants[name] = ltn.Constant([value], False)
        a, b, c = (grounding.constants[name] for name in ("a", "b", "c"))
        neq = lambda x, y: grounding.Not(grounding.predicates["="]([x, y]))
        expected = grounding.connectives["&"](
            grounding.connectives["&"](neq(a, b), neq(a, c)), neq(b, c)
        )
        actual = grounding.evaluate(problem.with_role("axiom")[0].formula)
        tf.debugging.assert_near(actual.tensor, expected.tensor)


class TestTypedHerbrandDomains(unittest.TestCase):
    def test_empty_argument_domain_does_not_evaluate_other_arguments(self) -> None:
        for arguments in ("empty * side", "side * empty"):
            with self.subTest(arguments=arguments):
                problem = tptp.parse(f"""
                    tff(e, type, empty: $tType).
                    tff(s, type, side: $tType).
                    tff(t, type, target: $tType).
                    tff(b_t, type, b: side).
                    tff(c_t, type, c: target).
                    tff(f_t, type, f: ({arguments}) > target).
                    tff(g_t, type, g: side > side).
                """)
                grounding = Grounding(problem, herbrand_depth=2)

                def unused(values: tf.Tensor) -> tf.Tensor:
                    raise AssertionError("An empty product does not need generated side terms")

                grounding.functions["g"] = ltn.Function.Lambda(unused)
                self.assertEqual(grounding.individuals(sort="target"), [grounding.constants["c"]])

    def test_functions_receive_only_their_argument_sorts(self) -> None:
        problem = tptp.parse("""
            tff(s, type, sample: $tType).
            tff(l, type, label: $tType).
            tff(a_t, type, a: sample).
            tff(b_t, type, b: label).
            tff(f_t, type, f: sample > label).
            tff(g_t, type, g: label > sample).
            tff(p_t, type, p: label > $o).
            tff(q_t, type, q: sample > $o).
            tff(rule, axiom, (! [Y: label] : p(Y)) & (! [X: sample] : q(X))).
        """)
        grounding = Grounding(problem, embedding_size=1, herbrand_depth=1)
        grounding.constants["a"] = ltn.Constant([0.2, 0.4], True)
        grounding.constants["b"] = ltn.Constant([0.3], True)
        grounding.functions["f"] = ltn.Function.Lambda(
            lambda x: tf.reduce_sum(x, axis=1, keepdims=True)
        )
        grounding.functions["g"] = ltn.Function.Lambda(lambda x: tf.concat([x, 2.0 * x], axis=1))
        grounding.predicates["p"] = ltn.Predicate.Lambda(lambda x: tf.sigmoid(x[:, 0]))
        grounding.predicates["q"] = ltn.Predicate.Lambda(
            lambda x: tf.sigmoid(tf.reduce_sum(x, axis=1))
        )
        labels = grounding.individuals(sort="label")
        samples = grounding.individuals(sort="sample")
        np.testing.assert_allclose(tf.stack([x.tensor for x in labels]), [[0.3], [0.6]])
        np.testing.assert_allclose(tf.stack([x.tensor for x in samples]), [[0.2, 0.4], [0.3, 0.6]])
        with tf.GradientTape(persistent=True) as tape:
            actual = grounding.evaluate(problem.with_role("axiom")[0].formula, tape=tape)
            a, b = grounding.constants["a"].tensor, grounding.constants["b"].tensor
            x = ltn.Variable("X", tf.stack([a, tf.concat([b, 2.0 * b], axis=0)]))
            y = ltn.Variable("Y", tf.stack([b, tf.reduce_sum(a, keepdims=True)]))
            expected = grounding.connectives["&"](
                grounding.quantifiers["!"](y, grounding.predicates["p"](y)),
                grounding.quantifiers["!"](x, grounding.predicates["q"](x)),
            )
        tf.debugging.assert_near(actual.tensor, expected.tensor)
        params = [grounding.constants[n].tensor for n in ("a", "b")]
        for grad, reference in zip(
            tape.gradient(actual.tensor, params),
            tape.gradient(expected.tensor, params),
            strict=True,
        ):
            self.assertIsNotNone(grad)
            np.testing.assert_allclose(grad, reference, rtol=1e-5, atol=1e-7)

    def test_unneeded_sort_functions_are_not_executed(self) -> None:
        problem = tptp.parse("""
            tff(s, type, sample: $tType).
            tff(l, type, label: $tType).
            tff(a_t, type, a: sample).
            tff(b_t, type, b: label).
            tff(f_t, type, f: label > label).
            tff(p_t, type, p: sample > $o).
            tff(rule, axiom, ! [X: sample] : p(X)).
        """)
        grounding = Grounding(problem, embedding_size=1, herbrand_depth=2)
        grounding.predicates["p"] = ltn.Predicate.Lambda(lambda x: tf.sigmoid(x[:, 0]))

        def unused(values: tf.Tensor) -> tf.Tensor:
            raise AssertionError("An unrelated label domain was constructed")

        grounding.functions["f"] = ltn.Function.Lambda(unused)
        self.assertGreater(float(grounding.sat()), 0.0)
