import threading
import unittest

from rag.models import ModelRegistry


class ModelRegistryTests(unittest.TestCase):
    def setUp(self):
        ModelRegistry.clear()
        self.calls = []

        def loader(kind, name):
            self.calls.append((kind, name))
            return object()

        ModelRegistry._loader_override = loader

    def tearDown(self):
        ModelRegistry.clear()

    def test_loaded_once_per_name(self):
        a = ModelRegistry.get_sentence_transformer("m1")
        b = ModelRegistry.get_sentence_transformer("m1")
        c = ModelRegistry.get_sentence_transformer("m2")
        self.assertIs(a, b)
        self.assertIsNot(a, c)
        self.assertEqual(self.calls, [("sentence_transformer", "m1"), ("sentence_transformer", "m2")])

    def test_cross_encoder_cached_separately(self):
        ModelRegistry.get_sentence_transformer("x")
        ModelRegistry.get_cross_encoder("x")
        ModelRegistry.get_cross_encoder("x")
        self.assertEqual(self.calls, [("sentence_transformer", "x"), ("cross_encoder", "x")])

    def test_thread_safe_single_load(self):
        results = []

        def worker():
            results.append(ModelRegistry.get_cross_encoder("shared"))

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len({id(r) for r in results}), 1)

    def test_failed_cross_encoder_load_not_retried(self):
        def broken(kind, name):
            self.calls.append((kind, name))
            raise RuntimeError("boom")

        ModelRegistry._loader_override = broken
        self.assertIsNone(ModelRegistry.get_cross_encoder("bad"))
        self.assertIsNone(ModelRegistry.get_cross_encoder("bad"))
        self.assertEqual(len(self.calls), 1)

    def test_missing_package_returns_none(self):
        def missing(kind, name):
            raise ImportError("nope")

        ModelRegistry._loader_override = missing
        self.assertIsNone(ModelRegistry.get_sentence_transformer("m"))
        self.assertIsNone(ModelRegistry.get_cross_encoder("m"))

    def test_sentence_transformer_other_errors_propagate(self):
        def broken(kind, name):
            raise RuntimeError("boom")

        ModelRegistry._loader_override = broken
        with self.assertRaises(RuntimeError):
            ModelRegistry.get_sentence_transformer("m")

    def test_clear_resets(self):
        ModelRegistry.get_sentence_transformer("m")
        ModelRegistry.clear()
        ModelRegistry._loader_override = lambda k, n: object()
        self.assertIsNotNone(ModelRegistry.get_sentence_transformer("m"))


if __name__ == "__main__":
    unittest.main()
