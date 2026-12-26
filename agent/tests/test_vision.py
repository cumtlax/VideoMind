import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from videomind.storage import cache
from videomind.video.vision import AliyunVisionClient


class VisionTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "cache"
        self.enterContext(patch.object(cache, "ROOT", root))
        self.enterContext(patch.dict("os.environ", DASHSCOPE_API_KEY="fake"))
        self.api = self.enterContext(
            patch("videomind.video.vision.OpenAI")
        ).return_value.chat.completions.create
        self.client = AliyunVisionClient()
        self.key = "a" * 24

    def test_empty_ocr_reuse_and_invalid_responses(self):
        self.api.side_effect = [
            Mock(choices=[Mock(message=Mock(content=t))])
            for t in ("", None, " ", "描述")
        ]
        for _ in range(2):
            self.assertEqual(self.client.ocr(b"a", key=self.key), "")
        self.assertEqual(self.api.call_count, 1)
        with self.assertRaises(ValueError):
            self.client.ocr(b"b", key=self.key)
        with self.assertRaises(ValueError):
            self.client.describe(b"a", key=self.key)
        self.assertEqual(self.client.describe(b"a", key=self.key), "描述")
        self.assertEqual(cache.usage()[self.key]["counts"]["VLM"], [0, 2])

    def test_cache_invalidation_corruption_and_cleanup(self):
        self.api.return_value = Mock(choices=[Mock(message=Mock(content="文字"))])
        self.client.ocr(b"a", key=self.key)
        folder = cache.ROOT / "frames" / self.key
        next(folder.glob("vision-*.json")).write_text("{")
        self.client.ocr(b"a", key=self.key)
        self.client.ocr(b"b", key=self.key)
        self.client.ocr_model = "new"
        self.client.ocr(b"b", key=self.key)
        self.assertEqual(self.api.call_count, 4)
        cache.report({self.key}, clean=True, apply=True)
        self.assertFalse(folder.exists())

    def test_concurrent_reuse(self):
        self.api.return_value = Mock(choices=[Mock(message=Mock(content="文字"))])
        with ThreadPoolExecutor(2) as pool:
            results = list(
                pool.map(lambda _: self.client.ocr(b"a", key=self.key), range(2))
            )
        self.assertEqual(results, ["文字", "文字"])
        self.assertEqual(self.api.call_count, 1)

    def test_vlm_and_ocr_use_configured_models(self):
        with patch.dict(
            "os.environ",
            {
                "DASHSCOPE_API_KEY": "test-key",
                "DASHSCOPE_VLM_MODEL": "qwen3-vl-plus",
                "DASHSCOPE_OCR_MODEL": "qwen3-vl-plus",
            },
        ):
            client = AliyunVisionClient()
            client.client = Mock()
            client.client.chat.completions.create.side_effect = [
                Mock(choices=[Mock(message=Mock(content="画面中是一张键盘。"))]),
                Mock(choices=[Mock(message=Mock(content="Enter"))]),
            ]
            self.assertIn("键盘", client.describe(b"jpeg"))
            self.assertEqual(client.ocr(b"jpeg"), "Enter")
            self.assertEqual(client.client.chat.completions.create.call_count, 2)


if __name__ == "__main__":
    unittest.main()
