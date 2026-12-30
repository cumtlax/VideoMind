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
            Mock(choices=[Mock(message=Mock(content=t))]) for t in ("", None, " ", "描述")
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

    def test_denied_vlm_keeps_only_ocr_and_stops_without_text(self):
        import httpx
        from openai import PermissionDeniedError
        from videomind.core.runtime import service_error
        from videomind.video.vision import analyze_frames
        from videomind.workflow.worker import retry_delay

        response = httpx.Response(403, request=httpx.Request("POST","https://example.org"))
        exc = PermissionDeniedError("denied", response=response, body={"message":"Free quota exhausted secret"})
        self.assertIn("免费额度", service_error(exc))
        self.assertNotIn("secret", service_error(exc))
        self.assertIsNone(retry_delay(exc,1))
        with patch("videomind.video.vision.AliyunVisionClient") as provider, patch(
            "videomind.video.vision.OnlineVideo"
        ) as online:
            online.return_value.stem = self.key
            online.return_value.frames.return_value = {1:b"a"}
            provider.return_value.describe.side_effect = exc
            provider.return_value.ocr.return_value = "标题"
            video = Mock(source_type="ONLINE", id="test")
            self.assertEqual(next(analyze_frames(video,[1],interactive=True))[2:], (None,"标题"))
            provider.return_value.ocr.return_value = ""
            with self.assertRaises(PermissionDeniedError):
                list(analyze_frames(video,[1],interactive=True))

    def test_concurrent_reuse(self):
        self.api.return_value = Mock(choices=[Mock(message=Mock(content="文字"))])
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: self.client.ocr(b"a", key=self.key), range(2)))
        self.assertEqual(results, ["文字", "文字"])
        self.assertEqual(self.api.call_count, 1)

    def test_interactive_ocr_connection_failure_keeps_frame_only(self):
        from threading import Barrier

        from openai import APIConnectionError
        from videomind.video.vision import analyze_frames

        barrier = Barrier(2, timeout=3)

        def describe(*args, **kwargs):
            barrier.wait()
            return "观察"

        def ocr(*args, **kwargs):
            barrier.wait()
            raise APIConnectionError(request=Mock(headers={}))

        with (
            patch("videomind.video.vision.AliyunVisionClient") as provider,
            patch("videomind.video.vision.OnlineVideo") as online,
        ):
            online.return_value.stem = self.key
            online.return_value.frames.return_value = {1: b"a"}
            provider.return_value.describe.side_effect = describe
            provider.return_value.ocr.side_effect = ocr
            video = Mock(source_type="ONLINE", id="test")
            (sample,) = analyze_frames(video, [1], interactive=True)
            self.assertEqual(sample[2:], ("观察", None))
            with self.assertRaises(APIConnectionError):
                list(analyze_frames(video, [1]))

    def test_identical_images_share_jobs_but_keep_times_and_warm_cache(self):
        from videomind.video.vision import analyze_frames

        with patch("videomind.video.vision.OnlineVideo") as online:
            online.return_value.stem = self.key
            online.return_value.frames.return_value = {1: b"a", 2: b"a", 3: b"b"}
            video = Mock(source_type="ONLINE", id="v")
            self.api.return_value = Mock(choices=[Mock(message=Mock(content="text"))])
            cold = list(analyze_frames(video, [1, 2, 3]))
            self.assertEqual([x[0] for x in cold], [1, 2, 3])
            self.assertNotEqual(cold[0][1], cold[1][1])
            self.assertEqual(self.api.call_count, 4)
            self.assertEqual(cache.usage()[self.key]["counts"]["OCR"], [0, 2])
            with patch("videomind.video.vision.OpenAI", side_effect=AssertionError):
                self.assertEqual(list(analyze_frames(video, [1, 2, 3])), cold)

    def test_shared_pool_limits_overlapping_batches(self):
        from threading import Barrier, Lock

        from videomind.video import vision

        guard = Lock()
        barrier = Barrier(2, timeout=3)
        active = peak = 0

        def call(*args, **kwargs):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            barrier.wait()
            with guard:
                active -= 1
            return "ok"

        with (
            patch.object(vision, "_pool", None),
            patch.dict("os.environ", VIDEOMIND_VISION_CONCURRENCY="2"),
            patch.object(vision, "OnlineVideo") as online,
            patch.object(vision, "AliyunVisionClient") as provider,
            ThreadPoolExecutor(2) as callers,
        ):
            online.return_value.stem = self.key
            online.return_value.frames.return_value = {1: b"a", 2: b"b"}
            provider.return_value.describe.side_effect = call
            provider.return_value.ocr.side_effect = call
            video = Mock(source_type="ONLINE", id="v")
            self.addCleanup(vision._workers().shutdown)
            replies = list(callers.map(lambda _: list(vision.analyze_frames(video, [1, 2])), range(2)))
            self.assertEqual(peak, 2)
            self.assertEqual(replies[0], replies[1])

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
