import unittest

import numpy as np
import tensorflow as tf

import ltn
from ltn import log


def array_allclose(actual, desired, atol=1e-5):
    actual, desired = np.asarray(actual), np.asarray(desired)
    return np.allclose(actual, desired, atol=atol) and actual.shape == desired.shape


class TestLogSemantics(unittest.TestCase):
    """log-LTN computes the log of what LTN computes with the same (product/max) semantics."""

    def setUp(self):
        tf.keras.utils.set_random_seed(0)
        self.x = ltn.Variable("x", np.random.normal(size=(5, 2)))
        self.y = ltn.Variable("y", np.random.normal(size=(4, 2)))
        self.l = ltn.Variable("l", np.arange(3))
        self.C = log.Predicate.FromLogits(tf.keras.layers.Dense(3), activation_function="softmax")
        self.A = log.Predicate.FromLogits(
            tf.keras.layers.Dense(1), activation_function="sigmoid", with_class_indexing=False
        )

    def test_formula_matches_ltn(self):
        # forall x exists y: (C(x, l) and not A(y)) or A(x), with l free
        And = ltn.Wrapper_Connective(ltn.fuzzy_ops.And_Prod(stable=False))
        Or = ltn.Wrapper_Connective(ltn.fuzzy_ops.Or_Max())
        Not = ltn.Wrapper_Connective(ltn.fuzzy_ops.Not_Std())
        Forall = ltn.Wrapper_Quantifier(ltn.fuzzy_ops.Aggreg_Prod(), "forall")
        Exists = ltn.Wrapper_Quantifier(ltn.fuzzy_ops.Aggreg_Max(), "exists")
        x, y, lbl, C, A = self.x, self.y, self.l, self.C, self.A
        phi = Forall(x, Exists(y, Or(And(C([x, lbl]), Not(A(y))), A(x))))

        LogAnd = log.Wrapper_Connective(log.fuzzy_ops.And_Sum())
        LogOr = log.Wrapper_Connective(log.fuzzy_ops.Or_Max())
        LogForall = log.Wrapper_Quantifier(log.fuzzy_ops.Aggreg_Sum(), "forall")
        LogExists = log.Wrapper_Quantifier(log.fuzzy_ops.Aggreg_Max(), "exists")
        log_phi = LogForall(x, LogExists(y, LogOr(LogAnd(C.log([x, lbl]), A.nlog(y)), A.log(x))))

        self.assertIsInstance(log_phi, log.LogFormula)
        self.assertEqual(log_phi.free_vars, ["l"])
        self.assertTrue(array_allclose(log_phi.tensor, tf.math.log(phi.tensor)))
        self.assertTrue(array_allclose(log_phi.sat().tensor, phi.tensor))

    def test_log_and_nlog_of_predicates(self):
        for P, inputs in [(self.C, [self.x, self.l]), (self.A, self.x)]:
            with self.subTest(P=P.model.name):
                truth = P(inputs).tensor
                self.assertEqual(P.log(inputs).free_vars, P(inputs).free_vars)
                self.assertTrue(array_allclose(P.log(inputs).tensor, tf.math.log(truth)))
                self.assertTrue(array_allclose(P.nlog(inputs).tensor, tf.math.log(1 - truth)))

    def test_predicate_without_logits(self):
        """Predicates not built from logits are clipped away from 0 and 1 before the log."""
        P = log.Predicate.Lambda(lambda x: tf.reduce_sum(x, axis=1))
        x = ltn.Variable("x", [[0.0], [0.5], [1.0]])
        eps = ltn.fuzzy_ops.eps
        self.assertTrue(array_allclose(P.log(x).tensor, np.log([eps, 0.5 + eps / 2, 1.0])))
        self.assertTrue(
            array_allclose(P.nlog(x).tensor, np.log([1.0, 0.5 + eps / 2, eps]), atol=1e-3)
        )

    def test_log_and_ltn_formulas_do_not_mix(self):
        LogAnd = log.Wrapper_Connective(log.fuzzy_ops.And_Sum())
        And = ltn.Wrapper_Connective(ltn.fuzzy_ops.And_Prod())
        with self.assertRaises(TypeError):
            LogAnd(self.A.log(self.x), self.A(self.x))
        with self.assertRaises(TypeError):
            And(self.A.log(self.x), self.A(self.x))
        with self.assertRaises(TypeError):
            log.Wrapper_Quantifier(log.fuzzy_ops.Aggreg_Mean(), "forall")(self.x, self.A(self.x))


class TestStableLogNegations(unittest.TestCase):
    """The log-negations of sigmoid and softmax stay finite where log(1 - P) does not."""

    def test_sigmoid(self):
        logits = tf.constant([[0.0], [10.0], [100.0], [1000.0], [10000.0]])
        x = ltn.Variable("x", logits)
        A = log.Predicate.FromLogits(
            lambda logits: logits, activation_function="sigmoid", with_class_indexing=False
        )
        with tf.GradientTape() as tape:
            tape.watch(x.tensor)
            nlog = A.nlog(x).tensor
        grads = tape.gradient(nlog, x.tensor)
        # log(1 - sigmoid(z)) = -log(1 + exp(z)), and its derivative is -sigmoid(z)
        self.assertTrue(array_allclose(nlog, -np.logaddexp(0.0, logits[:, 0])))
        self.assertTrue(array_allclose(grads, -tf.sigmoid(logits)))

    def test_softmax(self):
        logits = tf.constant([[1.0, 2.0, 3.0], [0.0, 0.0, 1000.0]])
        x = ltn.Variable("x", logits)
        labels = ltn.Variable("l", [0, 1, 2])
        C = log.Predicate.FromLogits(lambda logits: logits, activation_function="softmax")
        with tf.GradientTape() as tape:
            tape.watch(x.tensor)
            nlog = C.nlog([x, labels]).tensor
        grads = tape.gradient(nlog, x.tensor)
        expected_first_row = np.log(1 - tf.nn.softmax(logits[0]))
        self.assertTrue(array_allclose(nlog[0], expected_first_row))
        # the third class is certain: its negation is log(2 exp(0)) - 1000, not -inf
        self.assertTrue(array_allclose(nlog[1], [0.0, 0.0, np.log(2.0) - 1000.0], atol=1e-3))
        self.assertTrue(np.all(np.isfinite(grads)))

    def test_softmax_keeps_dtype_in_graph_mode(self) -> None:
        C = log.Predicate.Softmax()
        label = ltn.Constant(0, trainable=False)

        @tf.function(autograph=False)
        def nlog(logits: tf.Tensor) -> tf.Tensor:
            return C.nlog([ltn.core.Term(logits, ["x"]), label]).tensor

        for dtype, tol in ((tf.float16, 2e-3), (tf.float32, 1e-6), (tf.float64, 1e-12)):
            with self.subTest(dtype=dtype.name):
                result = nlog(tf.constant([[2.0, -1.0], [-1.0, 2.0]], dtype=dtype))
                self.assertEqual(result.dtype, dtype)
                # with two classes, log(1 - P(0)) = -log(1 + exp(z_0 - z_1))
                np.testing.assert_allclose(
                    result, -np.logaddexp(0, [3.0, -3.0]), atol=tol, rtol=tol
                )


class TestLogNegation(unittest.TestCase):
    """`Not_Std` negates formulas that are not in negation normal form."""

    def test_negation_keeps_dtype_in_graph_mode(self) -> None:
        negate = tf.function(log.fuzzy_ops.Not_Std(stable=False), autograph=False)
        # Exercise both sides of the -log(2) switch in log1mexp.
        inputs = np.array([-0.125, -2.0])
        expected = np.log(-np.expm1(inputs))
        derivative = -np.exp(inputs) / (-np.expm1(inputs))
        for dtype, tol in ((tf.float16, 2e-3), (tf.float32, 1e-6), (tf.float64, 1e-12)):
            with self.subTest(dtype=dtype.name):
                x = tf.constant(inputs, dtype=dtype)
                with tf.GradientTape() as tape:
                    tape.watch(x)
                    result = negate(x)
                gradient = tape.gradient(result, x)
                self.assertEqual(result.dtype, dtype)
                self.assertEqual(gradient.dtype, dtype)
                np.testing.assert_allclose(result, expected, rtol=tol, atol=tol)
                np.testing.assert_allclose(gradient, derivative, rtol=tol, atol=tol)

    def test_log1mexp(self):
        x64 = np.array([-1e-10, -1e-3, -0.5, -1.0, -50.0, -np.inf])
        x = tf.constant(x64, dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(x)
            y = log.fuzzy_ops.log1mexp(x)
        # float64 reference; naive float32 gives -inf for -1e-10 and 0 for -50
        desired = np.log(-np.expm1(x64))
        self.assertTrue(np.allclose(y, desired, rtol=1e-5))
        self.assertTrue(np.all(np.isfinite(tape.gradient(y, x))))

    def test_stable_at_one(self):
        """A truth degree of 1 (log 0) is scaled by 1 - eps, so its negation stays finite."""
        x = tf.constant([0.0])
        with tf.GradientTape() as tape:
            tape.watch(x)
            y = log.fuzzy_ops.Not_Std()(x)
        self.assertTrue(array_allclose(y, np.log([ltn.fuzzy_ops.eps]), atol=1e-3))
        self.assertTrue(np.all(np.isfinite(tape.gradient(y, x))))
        self.assertEqual(log.fuzzy_ops.Not_Std(stable=False)(x), -np.inf)

    def test_negated_formula_matches_ltn(self):
        x = ltn.Variable("x", np.random.default_rng(0).uniform(size=(6, 1)))
        P = log.Predicate.Lambda(lambda x: x[:, 0])
        LogNot = log.Wrapper_Connective(log.fuzzy_ops.Not_Std(stable=False))
        LogForall = log.Wrapper_Quantifier(log.fuzzy_ops.Aggreg_Sum(), "forall")
        Not = ltn.Wrapper_Connective(ltn.fuzzy_ops.Not_Std())
        Forall = ltn.Wrapper_Quantifier(ltn.fuzzy_ops.Aggreg_Prod(), "forall")
        log_phi = LogNot(LogForall(x, P.log(x)))
        phi = Not(Forall(x, P(x)))
        self.assertIsInstance(log_phi, log.LogFormula)
        # P.log clips truth degrees away from 0 by eps, hence the tolerance
        self.assertTrue(array_allclose(log_phi.sat().tensor, phi.tensor, atol=1e-3))


class TestLogMeanExp(unittest.TestCase):
    def test_bounds(self):
        """max(xs) - log(n)/alpha <= LME(xs) <= max(xs) <= 0, so it stays a log truth degree."""
        xs = tf.math.log(tf.constant(np.random.default_rng(0).uniform(size=(8, 10))))
        for alpha in [0.5, 1.0, 10.0]:
            with self.subTest(alpha=alpha):
                lme = log.fuzzy_ops.Aggreg_LogMeanExp(alpha=alpha)(xs, axis=1)
                max_xs = tf.reduce_max(xs, axis=1)
                self.assertTrue(np.all(lme <= max_xs + 1e-6))
                self.assertTrue(np.all(lme >= max_xs - np.log(10) / alpha - 1e-6))

    def test_or_matches_aggregator(self):
        x, y = tf.math.log([0.2, 0.9]), tf.math.log([0.6, 0.1])
        Or = log.fuzzy_ops.Or_LogMeanExp(alpha=2.0)
        Agg = log.fuzzy_ops.Aggreg_LogMeanExp(alpha=2.0)
        self.assertTrue(array_allclose(Or(x, y), Agg(tf.stack([x, y], axis=1), axis=1)))

    def test_large_inputs(self):
        xs = tf.constant([[-1000.0, -1001.0], [-np.inf, -np.inf]])
        lme = log.fuzzy_ops.log_mean_exp(xs, axis=1)
        self.assertTrue(array_allclose(lme[0], -1000.0 + np.log((1 + np.exp(-1)) / 2)))
        self.assertEqual(lme[1], -np.inf)


class TestLogQuantifiers(unittest.TestCase):
    def setUp(self):
        tf.keras.utils.set_random_seed(0)
        self.x = ltn.Variable("x", np.random.uniform(size=(6, 1)))
        self.y = ltn.Variable("y", np.random.uniform(size=(5, 1)))
        self.P = log.Predicate.Lambda(lambda args: tf.sigmoid(args[0][:, 0] - args[1][:, 0]))
        self.Forall = log.Wrapper_Quantifier(log.fuzzy_ops.Aggreg_Mean(), "forall")
        self.Exists = log.Wrapper_Quantifier(log.fuzzy_ops.Aggreg_LogMeanExp(alpha=2.0), "exists")

    def test_forall_is_batch_size_invariant(self):
        small = ltn.Variable("small", np.full((7, 1), 0.3))
        large = ltn.Variable("large", np.full((70, 1), 0.3))
        P = log.Predicate.Lambda(lambda x: x[:, 0])
        Forall_Sum = log.Wrapper_Quantifier(log.fuzzy_ops.Aggreg_Sum(), "forall")
        self.assertTrue(
            array_allclose(self.Forall(small, P.log(small)).tensor, np.log(0.3), atol=1e-3)
        )
        self.assertTrue(
            array_allclose(self.Forall(large, P.log(large)).tensor, np.log(0.3), atol=1e-3)
        )
        # the product aggregator, in contrast, gets smaller with more individuals
        self.assertTrue(
            array_allclose(
                Forall_Sum(large, P.log(large)).tensor,
                10 * Forall_Sum(small, P.log(small)).tensor,
            )
        )

    def test_masked_quantifiers(self):
        x, y, P = self.x, self.y, self.P
        greater = ltn.Predicate.Lambda(lambda args: args[0][:, 0] > args[1][:, 0])
        log_p = P.log([x, y]).tensor.numpy()
        mask = greater([x, y]).tensor.numpy().astype(bool)
        forall = self.Forall(x, P.log([x, y]), mask=greater([x, y])).tensor
        exists = self.Exists(x, P.log([x, y]), mask=greater([x, y])).tensor
        self.assertEqual(forall.shape, [5])
        for j in range(5):
            guarded = log_p[mask[:, j], j]
            if guarded.size:
                self.assertAlmostEqual(forall[j].numpy(), guarded.mean(), places=5)
                expected = np.log(np.mean(np.exp(2.0 * guarded))) / 2.0
                self.assertAlmostEqual(exists[j].numpy(), expected, places=5)

    def test_empty_semantics(self):
        """Over an empty domain, forall is log(1) = 0 and exists is log(0) = -inf."""
        x = ltn.Variable("x", np.random.uniform(size=(6, 1)))
        y = ltn.Variable("y", np.random.uniform(size=(5, 1)) + 1.0)  # all y are greater
        greater = ltn.Predicate.Lambda(lambda args: args[0][:, 0] > args[1][:, 0])
        with tf.GradientTape() as tape:
            tape.watch(x.tensor)
            forall = self.Forall(x, self.P.log([x, y]), mask=greater([x, y])).tensor
            exists = self.Exists(x, self.P.log([x, y]), mask=greater([x, y])).tensor
            loss = tf.reduce_sum(forall) + tf.reduce_sum(tf.exp(exists))
        self.assertTrue(array_allclose(forall, np.zeros(5)))
        self.assertTrue(np.all(exists.numpy() == -np.inf))
        self.assertTrue(np.all(np.isfinite(tape.gradient(loss, x.tensor))))
        empty = ltn.Variable("empty", np.zeros((0, 1)))
        P = log.Predicate.Lambda(lambda x: x[:, 0])
        self.assertEqual(self.Forall(empty, P.log(empty)).tensor, 0.0)
        self.assertEqual(self.Exists(empty, P.log(empty)).tensor, -np.inf)


class TestLogTraining(unittest.TestCase):
    def test_binary_classification(self):
        tf.keras.utils.set_random_seed(0)
        points = np.random.uniform(size=(100, 2)).astype(np.float32)
        labels = np.linalg.norm(points - 0.5, axis=1) < 0.3
        x_pos = ltn.Variable("x_pos", points[labels])
        x_neg = ltn.Variable("x_neg", points[~labels])
        logits_model = tf.keras.Sequential(
            [tf.keras.layers.Dense(16, activation="elu"), tf.keras.layers.Dense(1)]
        )
        A = log.Predicate.FromLogits(
            logits_model, activation_function="sigmoid", with_class_indexing=False
        )
        Forall = log.Wrapper_Quantifier(log.fuzzy_ops.Aggreg_Mean(), "forall")
        SatAgg = log.Wrapper_Formula_Aggregator(log.fuzzy_ops.Aggreg_Mean())
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.05)

        def sat():
            return SatAgg([Forall(x_pos, A.log(x_pos)), Forall(x_neg, A.nlog(x_neg))]).sat()

        initial_sat = float(sat().tensor)
        for _ in range(100):
            with tf.GradientTape() as tape:
                loss = -SatAgg([Forall(x_pos, A.log(x_pos)), Forall(x_neg, A.nlog(x_neg))]).tensor
            grads = tape.gradient(loss, logits_model.trainable_variables)
            optimizer.apply_gradients(zip(grads, logits_model.trainable_variables, strict=True))
        self.assertGreater(float(sat().tensor), max(initial_sat, 0.8))


if __name__ == "__main__":
    unittest.main()
