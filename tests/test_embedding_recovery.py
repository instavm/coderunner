import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from coderunner.models.coreml_server import Encoder


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.encoder = Encoder.__new__(Encoder)
        self.encoder.models = {}
        self.encoder.cpu_packages = set()
        self.encoder.units = "CPU_AND_NE"
        self.encoder._compiled = Mock(side_effect=lambda name: name)
        self.encoder.config = {"vision": {"package": "vision.mlpackage"}}
        self.load = Mock()
        ct = SimpleNamespace(models=SimpleNamespace(CompiledMLModel=self.load),
                             ComputeUnit=SimpleNamespace(CPU_AND_NE="ane", CPU_ONLY="cpu"))
        modules = patch.dict("sys.modules", {"coremltools": ct})
        modules.start()
        self.addCleanup(modules.stop)

    def test_accelerator_fallback_keeps_the_same_function_and_isolated_package(self):
        self.load.side_effect = [RuntimeError("unavailable"), 1, 2, 3]
        self.assertEqual(self.encoder._model(32), 1)
        self.assertEqual(self.encoder._model(32), 1)
        self.assertEqual(self.encoder._model(128), 2)
        self.assertEqual(self.encoder._encoder("vision"), 3)
        calls = self.load.call_args_list
        self.assertEqual([call.kwargs["compute_units"] for call in calls], ["ane", "cpu", "cpu", "ane"])
        self.assertEqual(calls[0].args, calls[1].args)
        self.assertEqual([c.kwargs.get("function_name") for c in calls], ["embed_32", "embed_32", "embed_128", None])

    def test_broken_weights_never_count_as_loaded(self):
        self.load.side_effect = RuntimeError("bad file")
        with self.assertRaises(RuntimeError):
            self.encoder._model(32)
        self.assertFalse(self.encoder.cpu_packages)
        self.assertFalse(self.encoder.models)
        self.encoder.units = "CPU_ONLY"
        with self.assertRaises(RuntimeError):
            self.encoder._model(32)
        self.assertEqual(self.load.call_count, 3)
