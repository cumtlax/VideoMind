"""百炼向量顺序、模型隔离、重排失败回退测试。"""
import unittest
from unittest.mock import patch

from videomind.rag import embedding
from videomind.rag.hybrid import search


class AliyunRetrievalTests(unittest.TestCase):
    def test_models_are_resolved_after_loading_environment(self):
        from videomind import config

        models = {
            "DASHSCOPE_EMBEDDING_MODEL": (config.embedding_model, "qwen3.7-text-embedding"),
            "DASHSCOPE_RERANK_MODEL": (config.rerank_model, "qwen3.7-text-rerank"),
            "DASHSCOPE_AUDIO_MODEL": (config.audio_model, "qwen-audio-3.1-understanding"),
            "DASHSCOPE_VLM_MODEL": (config.vlm_model, "qwen3-vl-plus"),
            "DASHSCOPE_OCR_MODEL": (config.ocr_model, "qwen-vl-ocr"),
        }
        for key, (resolve, default) in models.items():
            with self.subTest(key=key), patch.dict("os.environ", {key: "  "}):
                self.assertEqual(resolve(), default)
                with patch.dict("os.environ", {key: " new-model "}):
                    self.assertEqual(resolve(), "new-model")

    def test_online_asr_config_and_override(self):
        from unittest.mock import Mock

        from videomind.video.online import OnlineVideo
        from videomind.workflow.media import MediaProcessor

        source = Mock(spec=OnlineVideo)
        source.subtitles.return_value = ([], None)
        with patch.dict("os.environ", ASR_MODEL="fun-asr-realtime-2026-02-28"):
            MediaProcessor().subtitles(source)
            self.assertEqual(source.subtitles.call_args.args[2], "fun-asr-realtime-2026-02-28")
            MediaProcessor().subtitles(source, model_name="fun-asr-realtime")
            self.assertEqual(source.subtitles.call_args.args[2], "fun-asr-realtime")

    def test_reorder_batches_and_check_shape(self):
        def batch(stage, endpoint, body, timeout):
            self.assertEqual(stage, "embedding")
            return {"data": [{"index": i, "embedding": [int(t)] * embedding.DIM}
                             for i, t in reversed(list(enumerate(body["input"])))]}

        with patch.object(embedding, "_post", side_effect=batch) as call:
            result = embedding.encode([str(i) for i in range(1, 12)])
            self.assertEqual(call.call_count, 2)
            self.assertEqual(result[:, 0].tolist(), list(range(1, 12)))
        with patch.object(embedding, "_post", return_value={"data":[{"index":0, "embedding":[1]}]}), self.assertRaisesRegex(ValueError, "格式"):
            embedding.encode(["a"])

    def test_same_query_different_models(self):
        self.addCleanup(embedding._query.cache_clear)
        with patch.object(embedding, "encode", return_value=[[1]]) as encode:
            for name in ["one", "one", "two"]:
                with patch.dict("os.environ", DASHSCOPE_EMBEDDING_MODEL=name):
                    embedding.query_vector("example")
            self.assertEqual(encode.call_count, 2)

    def test_rank_is_scoped_and_malformed_results_fall_back(self):
        rows = [(1, "ASR", 0, 1000, "水果 苹果"), (2, "ASR", 1000, 2000, "水果 梨")]
        with patch("videomind.rag.hybrid._semantic", return_value=[]), patch.object(embedding, "_post") as api:
            api.return_value = {"results":[{"index":1},{"index":0}]}
            result = search(rows, "水果", expand=False)
            self.assertIn("百炼重排", result.status)
            self.assertEqual(result.hits[0][-1], api.call_args.args[2]["documents"][1])
            api.return_value = {"results":[{"index":0},{"index":0}]}
            result = search(rows, "水果", expand=False)
            self.assertIn("融合排序", result.status)
            self.assertEqual(len(result.hits), 2)
