"""Predicate.Sigmoid and Predicate.Softmax: weightless predicates on a term of logits."""

import unittest
import warnings

import numpy as np
import tensorflow as tf

import ltn
from ltn import log


def array_allclose(actual, desired, atol=1e-6):
    actual, desired = np.asarray(actual), np.asarray(desired)
    return np.allclose(actual, desired, atol=atol) and actual.shape == desired.shape


class CountingLogits(tf.keras.Model):
    """Logits model that counts the individuals it runs on (eagerly)."""

    def __init__(self, n_classes, dropout=0.0):
        super().__init__()
        self.dropout = tf.keras.layers.Dropout(dropout)
        self.dense = tf.keras.layers.Dense(n_classes)
        self.rows = 0

    def call(self, inputs, training=False):
        self.rows += int(inputs.shape[0])
        return self.dense(self.dropout(inputs, training=training))


class TestSelection(unittest.TestCase):
    """Values and free variables, for constant, cartesian and paired class indices."""

    def setUp(self):
        tf.keras.utils.set_random_seed(0)
        self.n, self.n_classes = 6, 4
        self.x = ltn.Variable("x", np.random.normal(size=(self.n, 2)))
        self.model = CountingLogits(self.n_classes)
        self.logits = ltn.Function(self.model)
        self.Softmax = ltn.Predicate.Softmax()
        self.Sigmoid = ltn.Predicate.Sigmoid()

    def native(self, activation):
        return activation(self.model.dense(self.x.tensor)).numpy()

    def test_cartesian(self):
        scores = self.logits(self.x)
        labels = ltn.Variable("l", [3, 0, 1])
        for P, activation in [(self.Softmax, tf.nn.softmax), (self.Sigmoid, tf.sigmoid)]:
            with self.subTest(activation=activation.__name__):
                phi = P([scores, labels])
                self.assertIsInstance(phi, ltn.core.Formula)
                self.assertEqual(phi.free_vars, ["x", "l"])
                self.assertTrue(array_allclose(phi.tensor, self.native(activation)[:, [3, 0, 1]]))

    def test_constant(self):
        scores = self.logits(self.x)
        for index in [ltn.Constant(2, trainable=False), ltn.Constant([2], trainable=False)]:
            phi = self.Softmax([scores, index])
            self.assertEqual(phi.free_vars, ["x"])
            self.assertTrue(array_allclose(phi.tensor, self.native(tf.nn.softmax)[:, 2]))

    def test_paired(self):
        """An index paired with the variable of the logits picks one class per individual."""
        values = np.array([1, 3, 0, 0, 2, 1])
        expected = self.native(tf.nn.softmax)[np.arange(self.n), values]
        same_label = ltn.Variable("x", values)
        phi = self.Softmax([self.logits(self.x), same_label])
        self.assertEqual(phi.free_vars, ["x"])
        self.assertTrue(array_allclose(phi.tensor, expected))

        labels = ltn.Variable("labels", values)
        ltn.diag(self.x, labels)
        phi = self.Softmax([self.logits(self.x), labels])
        ltn.undiag(self.x, labels)
        self.assertEqual(len(phi.free_vars), 1)
        self.assertTrue(array_allclose(phi.tensor, expected))

    def test_logits_with_two_free_variables(self):
        """The index pairs with the variable it shares and ranges over the other."""
        y = ltn.Variable("y", np.random.normal(size=(3, 2)))
        f = ltn.Function.Lambda(lambda args: tf.concat([args[0], args[1]], axis=1))
        scores = f([self.x, y])  # free vars [x, y], 4 "logits" per pair
        labels_y = ltn.Variable("y", [0, 3, 1])
        phi = self.Softmax([scores, labels_y])
        self.assertEqual(phi.free_vars, ["x", "y"])
        probs = tf.nn.softmax(scores.tensor).numpy()
        expected = np.take_along_axis(probs, np.array([0, 3, 1])[None, :, None], axis=-1)[..., 0]
        self.assertTrue(array_allclose(phi.tensor, expected))

    def test_single_logit(self):
        """Without an index, Sigmoid takes one logit per individual, with or without class axis."""
        one_logit = ltn.Function(tf.keras.layers.Dense(1))
        scores = one_logit(self.x)  # [n, 1]
        expected = tf.sigmoid(scores.tensor[:, 0]).numpy()
        squeezed = ltn.Function.Lambda(lambda x: one_logit.model(x)[:, 0])(self.x)  # [n]
        for logits in [scores, squeezed]:
            phi = self.Sigmoid(logits)
            self.assertEqual(phi.free_vars, ["x"])
            self.assertTrue(array_allclose(phi.tensor, expected))
        self.assertTrue(array_allclose(self.Sigmoid([scores]).tensor, expected))
        # a class axis of size one can also be indexed
        zero = ltn.Constant(0, trainable=False)
        self.assertTrue(array_allclose(self.Sigmoid([scores, zero]).tensor, expected))
        self.assertTrue(array_allclose(self.Softmax([scores, zero]).tensor, np.ones(self.n)))

    def test_empty_domains(self):
        empty_x = ltn.Variable("x", np.zeros((0, 2)))
        labels = ltn.Variable("l", [0, 1])
        phi = self.Softmax([self.logits(empty_x), labels])
        self.assertEqual(tuple(phi.tensor.shape), (0, 2))
        no_labels = ltn.Variable("l", np.zeros((0,)))
        phi = self.Softmax([self.logits(self.x), no_labels])
        self.assertEqual(tuple(phi.tensor.shape), (self.n, 0))
        phi = self.Sigmoid(ltn.Function(tf.keras.layers.Dense(1))(empty_x))
        self.assertEqual(tuple(phi.tensor.shape), (0,))

    def test_masked_quantification(self):
        scores = self.logits(self.x)
        labels = ltn.Variable("l", range(self.n_classes))
        threshold = ltn.Variable("x", np.arange(self.n) % self.n_classes)  # paired with x
        mask = ltn.Predicate.Lambda(lambda args: args[0][:, 0] >= args[1][:, 0])(
            [labels, threshold]
        )
        Forall = ltn.Wrapper_Quantifier(ltn.fuzzy_ops.Aggreg_Min(), "forall")
        result = Forall(labels, self.Softmax([scores, labels]), mask=mask)
        probs = self.native(tf.nn.softmax)
        expected = [probs[i, i % self.n_classes :].min() for i in range(self.n)]
        self.assertEqual(result.free_vars, ["x"])
        self.assertTrue(array_allclose(result.tensor, expected))


class TestEfficiency(unittest.TestCase):
    def test_model_runs_once_per_individual(self):
        tf.keras.utils.set_random_seed(0)
        x = ltn.Variable("x", np.random.normal(size=(32, 2)))
        labels = ltn.Variable("l", range(10))
        model = CountingLogits(10)
        model(x.tensor)  # build it first: Keras may trace a first call again
        model.rows = 0
        scores = ltn.Function(model)(x)
        phi = ltn.Predicate.Softmax()([scores, labels])
        psi = ltn.Predicate.Softmax()([scores, ltn.Constant(3, trainable=False)])
        self.assertEqual(model.rows, 32)  # reused for both formulas
        model.rows = 0
        reference = ltn.Predicate.FromLogits(model, "softmax")([x, labels])
        self.assertEqual(model.rows, 320)
        self.assertTrue(array_allclose(phi.tensor, reference.tensor))
        self.assertTrue(array_allclose(psi.tensor, reference.tensor[:, 3]))

    def test_no_class_vector_per_index(self):
        """Selecting L classes of [N, C] logits creates no [N, L, C] tensor."""
        n, n_labels, n_classes = 5, 3, 4
        x = ltn.Variable("x", np.random.normal(size=(n, 2)))
        labels = ltn.Variable("l", [0, 2, 3])
        logits = ltn.Function(tf.keras.layers.Dense(n_classes))
        Softmax, LogSoftmax = ltn.Predicate.Softmax(), log.Predicate.Softmax()

        @tf.function
        def ground():
            scores = logits(x)
            return [
                Softmax([scores, labels]).tensor,
                LogSoftmax.log([scores, labels]).tensor,
                LogSoftmax.nlog([scores, labels]).tensor,
            ]

        graph = ground.get_concrete_function().graph
        ranks = [t.shape.rank for op in graph.get_operations() for t in op.outputs if t.shape.rank]
        self.assertLessEqual(max(ranks), 2, f"no tensor of shape {(n, n_labels, n_classes)}")


class TestTraining(unittest.TestCase):
    def test_gradients_and_update_match_native(self):
        tf.keras.utils.set_random_seed(0)
        x_values = tf.constant(np.random.normal(size=(8, 3)), dtype=tf.float32)
        y_values = np.random.randint(5, size=8)
        ltn_model, native_model = tf.keras.layers.Dense(5), tf.keras.layers.Dense(5)
        ltn_model.build((None, 3)), native_model.build((None, 3))
        native_model.set_weights(ltn_model.get_weights())
        logits = ltn.Function(ltn_model)
        Softmax = ltn.Predicate.Softmax()

        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x_values)
            x, labels = ltn.diag(ltn.Variable("x", x_values), ltn.Variable("y", y_values))
            ltn_loss = -tf.reduce_mean(Softmax([logits(x), labels]).tensor)
            probs = tf.nn.softmax(native_model(x_values))
            native_loss = -tf.reduce_mean(tf.gather(probs, y_values, batch_dims=1))
        self.assertAlmostEqual(float(ltn_loss), float(native_loss), places=6)
        for ltn_grad, native_grad in zip(
            tape.gradient(ltn_loss, [x_values, *ltn_model.trainable_variables]),
            tape.gradient(native_loss, [x_values, *native_model.trainable_variables]),
            strict=True,
        ):
            self.assertTrue(array_allclose(tf.convert_to_tensor(ltn_grad), native_grad))

        for model, loss in [(ltn_model, ltn_loss), (native_model, native_loss)]:
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer = tf.keras.optimizers.SGD(0.5)
            optimizer.apply_gradients(zip(grads, model.trainable_variables, strict=True))
        for ltn_weight, native_weight in zip(
            ltn_model.get_weights(), native_model.get_weights(), strict=True
        ):
            self.assertTrue(array_allclose(ltn_weight, native_weight))

    def test_parameters(self):
        logits = ltn.Function(tf.keras.layers.Dense(3))
        logits(ltn.Variable("x", np.zeros((2, 2))))
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no "empty trainable_variables" warning
            self.assertEqual(ltn.Predicate.Softmax().trainable_variables, [])
            self.assertEqual(log.Predicate.Sigmoid().trainable_variables, [])
        self.assertEqual(len(logits.trainable_variables), 2)

    def test_one_dropout_realization_per_logits_term(self):
        """Classes selected from one logits term share the model's forward pass."""
        tf.keras.utils.set_random_seed(0)
        x = ltn.Variable("x", np.random.normal(size=(16, 2)))
        logits = ltn.Function(CountingLogits(4, dropout=0.5))
        scores = logits(x, training=True)
        labels = ltn.Variable("l", range(4))
        total = tf.reduce_sum(ltn.Predicate.Softmax()([scores, labels]).tensor, axis=1)
        self.assertTrue(array_allclose(total, np.ones(16), atol=1e-5))

    def test_tf_function_matches_eager(self):
        x = ltn.Variable("x", np.random.normal(size=(6, 2)))
        labels = ltn.Variable("l", [0, 2])
        logits = ltn.Function(tf.keras.layers.Dense(3))
        Softmax = ltn.Predicate.Softmax()

        def ground():
            return Softmax([logits(x), labels]).tensor

        self.assertTrue(array_allclose(tf.function(ground)(), ground()))


class TestInvalidInputs(unittest.TestCase):
    def setUp(self):
        self.scores = ltn.Variable("x", np.random.normal(size=(3, 4)))  # logits of 3 individuals
        self.Softmax = ltn.Predicate.Softmax()

    def test_invalid_index_values(self):
        for values in [[0.5], [-1], [4]]:
            index = ltn.Variable("l", values)
            with self.subTest(values=values):
                with self.assertRaises(tf.errors.InvalidArgumentError):
                    self.Softmax([self.scores, index])
                with self.assertRaises(tf.errors.InvalidArgumentError):
                    tf.function(lambda index=index: self.Softmax([self.scores, index]).tensor)()

    def test_invalid_shapes(self):
        Sigmoid = ltn.Predicate.Sigmoid()
        tuples = ltn.Variable("l", [[0, 1], [2, 3]])  # one index per class axis is not supported
        with self.assertRaisesRegex(ValueError, "one integer"):
            self.Softmax([self.scores, tuples])
        with self.assertRaisesRegex(ValueError, "Softmax needs a class index"):
            self.Softmax(self.scores)
        with self.assertRaisesRegex(ValueError, "one logit"):
            Sigmoid(self.scores)
        two_class_axes = ltn.Variable("x", np.zeros((3, 2, 2)))
        with self.assertRaisesRegex(ValueError, "class axis"):
            self.Softmax([two_class_axes, ltn.Constant(0, trainable=False)])
        no_class_axis = ltn.Function.Lambda(lambda x: x[:, 0])(self.scores)
        with self.assertRaisesRegex(ValueError, "class axis"):
            self.Softmax([no_class_axis, ltn.Constant(0, trainable=False)])
        with self.assertRaises(ValueError):
            self.Softmax([self.scores, ltn.Constant(0, trainable=False), self.scores])
        with self.assertRaises(TypeError):
            self.Softmax([self.scores, 0])


class TestLogSpace(unittest.TestCase):
    def test_matches_log_of_truth_degrees(self):
        scores = ltn.Variable("x", np.random.default_rng(0).normal(size=(5, 4)))
        labels = ltn.Variable("l", [1, 3])
        for name in ["Sigmoid", "Softmax"]:
            P, LogP = getattr(ltn.Predicate, name)(), getattr(log.Predicate, name)()
            with self.subTest(name=name):
                truth = P([scores, labels]).tensor
                self.assertIsInstance(LogP.log([scores, labels]), log.LogFormula)
                self.assertTrue(array_allclose(LogP.log([scores, labels]).tensor, np.log(truth)))
                self.assertTrue(
                    array_allclose(LogP.nlog([scores, labels]).tensor, np.log(1 - truth), 1e-5)
                )
                self.assertTrue(array_allclose(LogP([scores, labels]).tensor, truth))

    def test_extreme_logits(self):
        """log(1 - P) stays exact and differentiable where the truth degree rounds to 1."""
        logits = tf.constant([[0.0, 0.0, 1000.0], [10000.0, 0.0, 0.0]])
        x = ltn.Variable("x", logits)
        classes = ltn.Variable("l", [0, 1, 2])
        with tf.GradientTape() as tape:
            tape.watch(x.tensor)
            nlog = log.Predicate.Softmax().nlog([x, classes]).tensor
            nlog_sigmoid = log.Predicate.Sigmoid().nlog([x, classes]).tensor
        grads = tape.gradient([nlog, nlog_sigmoid], x.tensor)
        expected = [[0.0, 0.0, np.log(2.0) - 1000.0], [np.log(2.0) - 10000.0, 0.0, 0.0]]
        self.assertTrue(array_allclose(nlog, expected, atol=1e-3))
        self.assertTrue(array_allclose(nlog_sigmoid, -np.logaddexp(0.0, logits.numpy()), 1e-3))
        self.assertTrue(np.all(np.isfinite(grads)))

    def test_nlog_softmax_matches_reference(self):
        rng = np.random.default_rng(0)
        logits = np.concatenate([rng.normal(scale=5, size=(50, 6)), np.zeros((1, 6))])  # ties
        reference = np.log1p(-np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)))
        actual = log.core._nlog_softmax(tf.constant(logits, dtype=tf.float32))
        self.assertTrue(array_allclose(actual, reference, atol=1e-4))

    def test_single_class_softmax(self):
        """With one class, softmax is certain: its log-negation is log(0), with finite gradients."""
        x = ltn.Variable("x", [[2.0], [-3.0]])
        with tf.GradientTape() as tape:
            tape.watch(x.tensor)
            nlog = log.Predicate.Softmax().nlog([x, ltn.Constant(0, trainable=False)]).tensor
        self.assertTrue(np.all(nlog.numpy() == -np.inf))
        self.assertTrue(np.all(np.isfinite(tape.gradient(nlog, x.tensor))))


if __name__ == "__main__":
    unittest.main()
