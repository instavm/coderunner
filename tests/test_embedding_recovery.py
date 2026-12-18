import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from coderunner.models.coreml_server import Encoder
from files_eval import measure, missing_media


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

    async def test_partial_index_is_not_a_ranking_failure(self):
        for failed in (0, 2):
            index = SimpleNamespace(index_once=AsyncMock(return_value={"more": False, "failed": failed}),
                                    status=lambda failed=failed: {"chunks": 23, "waiting_for_power": int(not failed)})
            self.assertEqual(await measure(index), 2)

    async def test_empty_index_is_an_infrastructure_failure(self):
        index = SimpleNamespace(index_once=AsyncMock(return_value={"more": False}), status=lambda: {"chunks": 0})
        self.assertEqual(await measure(index), 2)

    async def test_missing_fixture_is_an_infrastructure_failure(self):
        index = SimpleNamespace(index_once=AsyncMock(return_value={"more": False}),
                                status=lambda: {"chunks": 6, "by_kind": {"text": {"files": 3}}})
        self.assertEqual(await measure(index, expected_files=4), 2)

    async def test_keyword_hit_during_semantic_outage_is_unscored(self):
        searcher = SimpleNamespace(semantic_fallbacks=0, embedder=SimpleNamespace(_queries={}))
        async def search(query):
            searcher.semantic_fallbacks += 1
            return [{"path": "dentist.md"}]
        index = SimpleNamespace(index_once=AsyncMock(return_value={"more": False}),
                                status=lambda: {"chunks": 6}, search=search, searcher=searcher)
        self.assertEqual(await measure(index), 2)

    def test_filename_and_image_alone_cannot_pass_as_ocr(self):
        rows = [dict(path="dir/" + name, modality="image") for name in ["red.png", "wifi.png", "error.png"]]
        rows.extend([dict(path="voice-memo.aiff", modality="audio"),
                     dict(path="error.png", modality="text", text="disk space"),
                     dict(path="wifi.png", modality="text", text=" ")])
        store = Mock()
        store.query.return_value = rows
        self.assertEqual(missing_media(store), [("wifi.png", "text")])
        rows[-1]["text"] = "WiFi"
        self.assertEqual(missing_media(store), [])
