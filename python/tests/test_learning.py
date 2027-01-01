"""High-precision machine learning functions and their batch layout."""
import math
import unittest

from puremp import Float, FloatMatrix, RoundingMode, ml, parallel_threads


class LearningTests(unittest.TestCase):
    def test_activations(self):
        x = Float(1, 113)
        for mode in RoundingMode:
            self.assertEqual(x.silu_and_derivative(20, mode),
                             (x.silu(20, mode), x.silu_derivative(20, mode)))
            self.assertEqual(x.gelu_and_derivative(37, mode),
                             (x.gelu(37, mode), x.gelu_derivative(37, mode)))
        self.assertEqual(float(x.silu()), 0.7310585786300049)
        self.assertEqual(float(x.gelu()), 0.8413447460685429)
        self.assertEqual(x.gelu_derivative().precision, 113)
        self.assertEqual(Float(0).sigmoid_derivative(), .25)

    def test_binary_loss(self):
        x = Float(1000, 128)
        y, dx = x.binary_cross_entropy_with_logits_and_gradient(1)
        self.assertEqual(y, x.binary_cross_entropy_with_logits(1))
        self.assertLess(dx, 0)
        self.assertGreater(y, 0)
        self.assertGreater(x.sigmoid_derivative(), 0)
        self.assertEqual(x.sigmoid(), 1)
        self.assertEqual((y, dx), (ml.softmax_cross_entropy([x, 0], 0),
                                   ml.softmax_cross_entropy_with_gradient([x, 0], 0)[1][0]))
        y, dx = Float(0).binary_cross_entropy_with_logits_and_gradient(Float(.75, 192))
        self.assertEqual(dx, -.25)
        self.assertEqual(y.precision, 192)
        with self.assertRaises(ValueError):
            x.binary_cross_entropy_with_logits(1.1)
        with self.assertRaises(TypeError):
            x.binary_cross_entropy_with_logits_and_gradient(None)

    def test_categorical(self):
        x, v = (3, 3), (1, -1)
        self.assertEqual(ml.softmax(x), (.5, .5))
        self.assertEqual(ml.log_softmax(x), (-math.log(2),) * 2)
        self.assertEqual(ml.softmax_jvp(x, v), (.5, -.5))
        self.assertEqual(ml.log_softmax_jvp(x, v), v)
        self.assertEqual(ml.softmax_entropy(iter(x)), math.log(2))
        self.assertEqual(ml.softmax_kl_divergence(x, [4, 4]), 0)
        self.assertEqual(ml.softmax_cross_entropy_with_gradient(x, 1), (math.log(2), (.5, -.5)))
        self.assertEqual(ml.softmax([2**300, 2**300 + 1], 53), ml.softmax([0, 1]))
        self.assertEqual(ml.softmax([Float(1, 113), 0])[0].precision, 113)

    def test_sparse_distributions(self):
        v = [0, 1, 0]
        boundary = [1, 0, 0]
        with self.assertRaises(ValueError):
            ml.sparsemax_jvp(boundary, v)
        self.assertEqual(ml.sparsemax_directional_derivative(boundary, v), (-.5, .5, 0))
        self.assertEqual(ml.sparsemax_jvp([1, .5, -5], v), (-.5, .5, 0))
        self.assertEqual(ml.entmax15_jvp([2, 0, 0], v), (0, 0, 0))
        logits = FloatMatrix([[1, .5, -5], [0, 2, 0]], 128)
        dirs = FloatMatrix([[0, 1, 0], [-1, 0, 1]], 64)
        for name in ("entmax15", "sparsemax"):
            op = getattr(ml, name)
            loss = getattr(ml, name + "_loss")
            grad = getattr(ml, name + "_loss_with_gradient")
            jvp = getattr(ml, name + "_jvp")
            with self.assertRaises(ValueError):
                grad(logits, [1, 3])
            for m in RoundingMode:
                p = op(logits, 57, m)
                a, g = grad(logits, [2, 1], 57, m)
                self.assertEqual(a, loss(logits, [2, 1], 57, m))
                self.assertEqual(g[0, 2], -1)
                self.assertEqual(a[1, 0], 0)
                self.assertEqual(g[1], (0, 0, 0))
                for i in range(2):
                    self.assertEqual(p[i], op(iter(logits[i]), 57, m))
                    self.assertEqual((a[i, 0], g[i]), grad(logits[i], 2-i, 57, m))
                    self.assertEqual(jvp(logits, dirs, 57, m)[i],
                                     jvp(logits[i], dirs[i], 57, m))

    def test_logit_pullbacks(self):
        x = [10000, 0]
        for mode in RoundingMode:
            g = ml.log_softmax_vjp(x, [-1, 0], 72, mode)
            self.assertEqual(g, ml.softmax_cross_entropy_with_gradient(x, 0, 72, mode)[1])
            self.assertLess(g[0], 0)
            h, dh = ml.softmax_entropy_with_gradient(x, 72, mode)
            self.assertEqual(h, ml.softmax_entropy(x, 72, mode))
            self.assertLess(dh[0], 0)
            value, dx, dy = ml.softmax_kl_divergence_with_gradients(x, [9999, 0], 72, mode)
            self.assertGreater(value, 0)
            self.assertGreater(dx[0], 0)
            self.assertLess(dy[0], 0)
        with self.assertRaises(ValueError):
            ml.log_softmax_vjp(x, [1])
        with self.assertRaises(TypeError):
            ml.softmax_kl_divergence_with_gradients(x, FloatMatrix([x]))

    def test_normalization(self):
        x, y = (3, 4), (-4, 3)
        self.assertEqual(ml.l2_normalize(x), (.6, .8))
        self.assertEqual(ml.l2_normalize_jvp(x, x), (0, 0))
        self.assertEqual(ml.rms_norm((1, -1)), (1, -1))
        self.assertEqual(ml.rms_norm_jvp(x, x), (0, 0))
        self.assertEqual(ml.layer_norm(x), (-1, 1))
        self.assertEqual(ml.layer_norm_jvp(x, y), (0, 0))
        self.assertEqual(ml.layer_norm([2, 2], epsilon=.5), (0, 0))
        self.assertEqual(ml.cosine_similarity(x, y), 0)
        self.assertEqual(ml.cosine_similarity_with_gradients(x, y),
                         (0, (-.16, .12), (.12, .16)))

    def test_batch(self):
        x = FloatMatrix([[1, 2, 2], [-2, 1, 3]], 90)
        v = FloatMatrix([[0, 1, 1], [3, 2, -2]], 140)
        for mode in RoundingMode:
            for op, args in [(ml.softmax, (x,)), (ml.log_softmax, (x,)),
                             (ml.layer_norm, (x,)), (ml.rms_norm, (x,)),
                             (ml.l2_normalize, (x,)), (ml.softmax_jvp, (x, v)),
                             (ml.log_softmax_jvp, (x, v)), (ml.log_softmax_vjp, (x, v)),
                             (ml.l2_normalize_jvp, (x, v)),
                             (ml.layer_norm_jvp, (x, v)), (ml.rms_norm_jvp, (x, v))]:
                batch = op(*args, rounding=mode)
                self.assertEqual(batch.precision, max(a.precision for a in args))
                for i in range(x.rows):
                    self.assertEqual(batch[i], op(*(a[i] for a in args), rounding=mode))
            h, dh = ml.softmax_entropy_with_gradient(x, 72, mode)
            kl, da, db = ml.softmax_kl_divergence_with_gradients(x, v, 61, mode)
            for i in range(x.rows):
                self.assertEqual((h[i, 0], dh[i]), ml.softmax_entropy_with_gradient(x[i], 72, mode))
                self.assertEqual((kl[i, 0], da[i], db[i]),
                                 ml.softmax_kl_divergence_with_gradients(x[i], v[i], 61, mode))
            losses, grad = ml.softmax_cross_entropy_with_gradient(x, [1, 2], 45, mode)
            self.assertEqual(losses, ml.softmax_cross_entropy(x, [1, 2], 45, mode))
            sim, dx, dy = ml.cosine_similarity_with_gradients(x, v, 49, mode)
            self.assertEqual(sim, ml.cosine_similarity(x, v, 49, mode))
            for i in range(x.rows):
                self.assertEqual((losses[i, 0], grad[i]),
                                 ml.softmax_cross_entropy_with_gradient(x[i], i + 1, 45, mode))
                self.assertEqual((sim[i, 0], dx[i], dy[i]),
                                 ml.cosine_similarity_with_gradients(x[i], v[i], 49, mode))
                self.assertEqual(ml.softmax_entropy(x, 32, mode)[i, 0],
                                 ml.softmax_entropy(x[i], 32, mode))
                self.assertEqual(ml.softmax_kl_divergence(x, v, 32, mode)[i, 0],
                                 ml.softmax_kl_divergence(x[i], v[i], 32, mode))
        self.assertEqual(x.columns(1, 2), FloatMatrix([[2, 2], [1, 3]]))
        self.assertEqual(x.columns(3, 0).shape, (2, 0))
        with self.assertRaises(ValueError):
            x.columns(2, 2)

    def test_symmetric_distances(self):
        x = FloatMatrix([[0, 1], [10000, 0], [0, 0]], 80)
        y = FloatMatrix([[-2, 0], [9999, 0], [1, 1]], 113)
        for name, ref in (("softmax_jensen_shannon_divergence", 0.01830558979742836),
                          ("softmax_squared_hellinger_distance", 0.018508152336770982),
                          ("softmax_bhattacharyya_distance", 0.018681571297845256),
                          ("softmax_bhattacharyya_coefficient", 0.981491847663229),
                          ("softmax_triangular_discrimination", 0.07167662362464736),
                          ("softmax_total_variation_distance", 0.14973849934787757)):
            value = getattr(ml, name)
            both = getattr(ml, name + "_with_gradients")
            self.assertAlmostEqual(float(value(x[0], y[0])), ref)
            self.assertEqual(value(x, y).precision, 113)
            for m in RoundingMode:
                loss, a, b = both(x, y, 64, m)
                self.assertEqual((loss, b, a), both(y, x, 64, m))
                self.assertEqual(loss, value(x, y, 64, m))
                self.assertGreater(loss[1, 0], 0)
                self.assertEqual(loss[2, 0], int(name == "softmax_bhattacharyya_coefficient"))
                self.assertEqual(a[2], (0, 0))
                for i in range(3):
                    self.assertEqual((loss[i, 0], a[i], b[i]), both(x[i], y[i], 64, m))
            with self.assertRaises(ValueError):
                value([1, 2], [1])
            with self.assertRaises(TypeError):
                both(x, [1, 2])

    def test_soft_targets(self):
        loss, g = ml.softmax_weighted_cross_entropy_with_gradient([0, 0], [1, 3], precision=80)
        self.assertEqual(loss, ml.softmax_weighted_cross_entropy([0, 0], [2, 6], 80))
        self.assertEqual(g, (.25, -.25))
        x = FloatMatrix([[0, 0], [0, 0]], 80)
        y = FloatMatrix([[1, 3], [3, 1]])
        a, b = ml.softmax_weighted_cross_entropy_with_gradient(x, y)
        self.assertEqual(a, ml.softmax_weighted_cross_entropy(x, y))
        self.assertEqual(b, FloatMatrix([[.25, -.25], [-.25, .25]]))
        with self.assertRaises(ValueError):
            ml.softmax_weighted_cross_entropy(x, x)
        with self.assertRaises(ValueError):
            ml.softmax_weighted_cross_entropy([0, 0], [-1, 3])

    def test_attention(self):
        q = FloatMatrix([[0], [1]], 53)
        k = FloatMatrix([[0], [0], [1]], 60)
        v = FloatMatrix([[2, 3], [4, 7], [6, 11]], 92)
        mask = [[True, False, True], [0, 1, 0]]
        self.assertEqual(ml.attention_weights(q, k, mask=mask),
                         FloatMatrix([[.5, 0, .5], [0, 1, 0]]))
        self.assertEqual(ml.attention_weights(q, k, causal_offset=0),
                         FloatMatrix([[1, 0, 0], [.5, .5, 0]]))
        self.assertEqual(ml.attention_weights(q, k, causal_offset=1)[0], (.5, .5, 0))
        self.assertEqual(ml.attention_weights(q, k, precision=53)[0], (1/3,) * 3)
        for n in {0, 1, min(2, parallel_threads())}:
            y = ml.scaled_dot_product_attention(q, k, v, mask=mask, threads=n)
            self.assertEqual(y, FloatMatrix([[4, 7], [4, 7]]))
            self.assertEqual(y.precision, 92)
            self.assertEqual(ml.scaled_dot_product_attention(q, k, v, causal_offset=0, threads=n),
                             FloatMatrix([[2, 3], [3, 5]]))

    def test_attention_plan(self):
        q = FloatMatrix([[0], [1]], 53)
        k = FloatMatrix([[0], [0], [1]], 60)
        v = FloatMatrix([[2, 3], [4, 7], [6, 11]], 92)
        plan = ml.AttentionPlan(k, v)
        mask = [[1, 1, 0], [0, 1, 1]]
        expected = ml.scaled_dot_product_attention(q, k, v, mask=mask)
        weights = ml.attention_weights(q, k, mask=mask)
        del k, v
        self.assertEqual((plan.key_count, plan.key_width, plan.value_width), (3, 1, 2))
        self.assertEqual(plan.weights(q, mask=mask), weights)
        self.assertEqual(plan.weights(q).precision, 60)
        for n in {0, 1, min(2, parallel_threads())}:
            self.assertEqual(plan.apply(q, mask=mask, threads=n), expected)
            self.assertEqual(plan.apply_window(q, 1, 2, threads=n), expected)
            compact = plan.weights_window(q, 1, 2, threads=n)
            self.assertEqual(compact.precision, 60)
            self.assertEqual(compact[0], weights[0][:2])
            self.assertEqual(compact[1], weights[1][1:])
        self.assertEqual(plan.weights_window(q, 0, 2), FloatMatrix([[1, 0], [.5, .5]]))
        self.assertEqual(plan.weights_window(q, 1, 1), FloatMatrix([[1], [1]]))
        with self.assertRaises(ValueError):
            plan.weights_window(q, 0, 0)
        self.assertEqual(plan.apply_window(q, 0, 1), FloatMatrix([[2, 3], [4, 7]]))
        self.assertEqual(plan.apply(q, causal_offset=0, precision=111).precision, 111)
        with self.assertRaises(ValueError):
            plan.apply_window(q, 0, 0)
        with self.assertRaises(ValueError):
            plan.apply(q, causal_offset=0, mask=mask)
        with self.assertRaises(TypeError):
            plan.weights([[]])

    def test_attention_prefixes(self):
        q = FloatMatrix([[1], [0]], 53)
        original = ml.AttentionPlan(q, q)
        extra = FloatMatrix([[1.5], [2]], 78)
        values = FloatMatrix([[7], [-1]], 113)
        plan = original.extended(extra, values)
        self.assertEqual((original.key_count, plan.key_count), (2, 4))
        self.assertEqual(plan.weights(q).precision, 78)
        self.assertEqual(plan.apply_window(q, original.key_count, 1), values)
        self.assertEqual(plan.apply(q).precision, 113)
        self.assertEqual(plan.slice(0, 2).apply_window(q, 0, 1), q)
        self.assertEqual(plan.slice(0, 2).apply(q).precision, 113)
        last = plan.slice(2, 2)
        del original, plan
        self.assertEqual(last.apply(q), ml.AttentionPlan(extra, values).apply(q))
        with self.assertRaises(ValueError):
            last.slice(0, 0)
        with self.assertRaises(ValueError):
            last.slice(1, 2)
        with self.assertRaises(ValueError):
            last.extended(extra, FloatMatrix([[1]]))
        with self.assertRaises(TypeError):
            last.extended(extra, [])

    def test_cached_attention_gradients(self):
        q = FloatMatrix([[0], [1]], 53)
        k = FloatMatrix([[0], [0], [1]], 58)
        v = FloatMatrix([[2, 3], [4, 7], [6, 11]], 92)
        g = FloatMatrix([[1, 1], [0, 1]], 105)
        dk = FloatMatrix([[1], [0], [.25]], 124)
        plan = ml.AttentionPlan(k, v)
        mask = [[1, 1, 0], [0, 1, 1]]
        y = ml.scaled_dot_product_attention_jvp(q, k, v, q, dk, v, mask=mask)
        grad = ml.scaled_dot_product_attention_vjp(q, k, v, g, mask=mask)
        for n in {0, 1, min(2, parallel_threads())}:
            self.assertEqual(plan.weights(q, mask=mask, threads=n), plan.weights(q, mask=mask))
            self.assertEqual(plan.jvp(q, q, dk, v, mask=mask, threads=n), y)
            a = plan.jvp_window(q, q, dk, v, 1, 2, threads=n)
            self.assertEqual(a, y)
            self.assertEqual(a.precision, 124)
            self.assertEqual(plan.vjp(q, g, mask=mask, threads=n), grad)
            result = plan.vjp_window(q, g, 1, 2, threads=n)
            self.assertEqual(result, grad)
            self.assertEqual([x.precision for x in result], [105] * 3)
            self.assertEqual(plan.vjp(q, g, causal_offset=0, precision=61, threads=n),
                             plan.vjp_window(q, g, 0, 3, precision=61))
        with self.assertRaises(ValueError):
            plan.jvp_window(q, q, dk, v, 0, 0)
        with self.assertRaises(ValueError):
            plan.vjp(q, v)
        with self.assertRaises(TypeError):
            plan.vjp_window(q, [[1]], 0, 1)
        with self.assertRaises(TypeError):
            plan.jvp(q, 1, dk, v)

    def test_attention_derivatives(self):
        q = FloatMatrix([[0], [1]], 70)
        k = FloatMatrix([[0], [0], [1]], 60)
        v = FloatMatrix([[2, 3], [4, 7], [6, 11]], 92)
        mask = [[True, False, True], [0, 1, 0]]
        ones = FloatMatrix([[1], [1]])
        z = FloatMatrix([[0], [0], [0]])
        zero = FloatMatrix([[0, 0]] * 3)
        g = FloatMatrix([[1, 1], [0, 1]])
        y = ml.scaled_dot_product_attention_jvp(q, k, v, ones, z, zero, mask=mask)
        self.assertEqual(y, FloatMatrix([[1, 2], [0, 0]]))
        dq, dk, dv = ml.scaled_dot_product_attention_vjp(q, k, v, g, mask=mask)
        self.assertEqual(dq, FloatMatrix([[3], [0]]))
        self.assertEqual(dk, z)
        self.assertEqual(dv, FloatMatrix([[.5, .5], [0, 1], [.5, .5]]))
        self.assertEqual([x.precision for x in (y, dq, dk, dv)], [92] * 4)
        with self.assertRaises(ValueError):
            ml.scaled_dot_product_attention_vjp(q, k, v, z)
        with self.assertRaises(ValueError):
            ml.scaled_dot_product_attention_jvp(q, k, v, ones, zero, zero)

    def test_errors(self):
        x = FloatMatrix([[1, 2]])
        for mask in ([], [[False]], [[256]], [[0, 0]], [[1, 1], [0, 1]]):
            with self.assertRaises(ValueError):
                ml.attention_weights(x, x, mask=mask)
        with self.assertRaises(ValueError):
            ml.attention_weights(x, x, mask=[[True]], causal_offset=0)
        with self.assertRaises(OverflowError):
            ml.attention_weights(x, x, causal_offset=-1)
        with self.assertRaises(TypeError):
            ml.scaled_dot_product_attention(x, x, None)
        for f, args in [(ml.layer_norm, ([0],)), (ml.layer_norm, ([0], -1)),
                        (ml.softmax, ([],)), (ml.l2_normalize, ([0],)),
                        (ml.softmax_cross_entropy, (x, [0, 1])),
                        (ml.softmax_cross_entropy, ([1], 1)),
                        (ml.softmax_kl_divergence, ([1], [1, 2]))]:
            with self.assertRaises(ValueError):
                f(*args)
        with self.assertRaises(TypeError):
            ml.softmax_jvp(x, [1, 2])
        with self.assertRaises(TypeError):
            ml.rms_norm([1], None)
        with self.assertRaises(TypeError):
            ml.softmax([1], rounding=2)
