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

    def test_existing_ocr_cache_is_read_without_another_request(self):
        from videomind.video.vision import OCR_LEGACY, OCR_PREVIOUS, OCR_PREVIOUS_CHAT

        for i, old in enumerate((OCR_LEGACY, OCR_PREVIOUS, OCR_PREVIOUS_CHAT)):
            image = bytes([i])
            self.api.return_value = Mock(choices=[Mock(message=Mock(content="旧识别结果"))])
            self.client._result(self.key, "OCR", self.client.ocr_model, old, image)
            for interactive in ((True,) if old == OCR_PREVIOUS_CHAT else (False, True)):
                self.assertEqual(AliyunVisionClient(interactive=interactive).ocr(image, key=self.key), "旧识别结果")
            self.assertEqual(self.api.call_count, i + 1)

    def test_interactive_ocr_limits_output_and_does_not_repeat_truncation(self):
        from videomind.video.vision import TruncatedOutput

        client = AliyunVisionClient(interactive=True)
        client.client = self.client._client()
        self.api.return_value = Mock(choices=[Mock(finish_reason="length", message=Mock(content="半截"))])
        with (
            patch.dict("os.environ", VIDEOMIND_OCR_CHAT_TOKENS="900", VIDEOMIND_OCR_CHAT_SECONDS="7"),
            self.assertRaises(TruncatedOutput),
        ):
            client.ocr(b"ocr", key=self.key)
        self.api.assert_called_once()
        self.assertEqual(self.api.call_args.kwargs["max_tokens"], 900)
        self.assertEqual(self.api.call_args.kwargs["timeout"], 7)
        self.assertFalse(list(cache.ROOT.glob("**/vision-*.json")))

    def test_full_ocr_reused_by_chat_but_short_result_not_used_for_full(self):
        client = AliyunVisionClient(interactive=True)
        with patch.object(client, "_call", return_value="短") as compact, \
                patch.object(self.client, "_call", return_value="全") as full:
            self.assertEqual(self.client.ocr(b"existing", key=self.key), "全")
            self.assertEqual(client.ocr(b"existing", key=self.key), "全")
            compact.assert_not_called()
            self.assertEqual(client.ocr(b"new", key=self.key), "短")
            self.assertEqual(self.client.ocr(b"new", key=self.key), "全")
            self.assertEqual(full.call_count, 2)

    def test_chat_ocr_uses_one_deadline_for_all_frames(self):
        from concurrent.futures import Future

        from videomind.video.vision import analyze_frames

        pending = [Future(), Future()]
        complete = Future()
        complete.set_result("可见动作")
        with (
            patch("videomind.video.vision.OnlineVideo") as online,
            patch("videomind.video.vision._workers") as workers,
            patch("videomind.video.vision.monotonic", side_effect=[0, 15, 16]),
            patch.dict("os.environ", VIDEOMIND_OCR_CHAT_SECONDS="12"),
        ):
            online.return_value.stem = self.key
            online.return_value.frames.return_value = {1: b"a", 2: b"b"}
            workers.return_value.submit.side_effect = [complete, pending[0], complete, pending[1]]
            rows = list(analyze_frames(Mock(source_type="ONLINE", id="test", source="https://www.bilibili.com/video/BV1xG4y1F7nC?p=1"), [1, 2], interactive=True))
        self.assertEqual([r[2:] for r in rows], [("可见动作", None)] * 2)
        self.assertTrue(all(f.cancelled() for f in pending))

    def test_same_frame_uses_one_description_across_questions(self):
        self.api.return_value = Mock(choices=[Mock(message=Mock(content="指针位于下标 2"))])
        for _ in range(2):
            self.assertEqual(self.client.describe(b"x", key=self.key), "指针位于下标 2")
        self.api.assert_called_once()

    def test_interactive_ocr_preserves_code_instructions(self):
        client = AliyunVisionClient(interactive=True)
        with patch.object(client, "_result", return_value="left <= right") as invoke:
            self.assertEqual(client.ocr(b"full-frame"), "left <= right")
        self.assertEqual(invoke.call_args.args[-1], b"full-frame")
        self.assertIn("运算符", invoke.call_args.args[-2])

    def test_only_truncation_retries_and_only_final_text_is_cached(self):
        with patch.dict("os.environ", VIDEOMIND_OCR_MAX_TOKENS="1024"):
            self.api.side_effect = [
                Mock(choices=[Mock(finish_reason="length", message=Mock(content="截断内容"))]),
                Mock(choices=[Mock(finish_reason="stop", message=Mock(content="完整文字"))]),
            ]
            for _ in range(2):
                self.assertEqual(self.client.ocr(b"ocr", key=self.key), "完整文字")
            self.assertEqual([c.kwargs["max_tokens"] for c in self.api.call_args_list], [1024, 4096])

    def test_truncated_at_ceiling_not_cached(self):
        with patch.dict("os.environ", VIDEOMIND_OCR_MAX_TOKENS="4096"):
            self.api.return_value = Mock(choices=[Mock(finish_reason="length", message=Mock(content="半句"))])
            with self.assertRaisesRegex(ValueError, "截断|上限"):
                self.client.ocr(b"image", key=self.key)
            self.api.assert_called_once()
            self.assertFalse(list(cache.ROOT.glob("**/vision-*.json")))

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
        from videomind.runtime.model import service_error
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
            video = Mock(source_type="ONLINE", id="test", source="https://www.bilibili.com/video/BV1xG4y1F7nC?p=1")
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
            video = Mock(source_type="ONLINE", id="test", source="https://www.bilibili.com/video/BV1xG4y1F7nC?p=1")
            (sample,) = analyze_frames(video, [1], interactive=True)
            self.assertEqual(sample[2:], ("观察", None))
            with self.assertRaises(APIConnectionError):
                list(analyze_frames(video, [1]))

    def test_identical_images_share_jobs_but_keep_times_and_warm_cache(self):
        from videomind.video.vision import analyze_frames

        with patch("videomind.video.vision.OnlineVideo") as online:
            online.return_value.stem = self.key
            online.return_value.frames.return_value = {1: b"a", 2: b"a", 3: b"b"}
            video = Mock(source_type="ONLINE", id="v", source="https://www.bilibili.com/video/BV1xG4y1F7nC?p=1")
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
            video = Mock(source_type="ONLINE", id="v", source="https://www.bilibili.com/video/BV1xG4y1F7nC?p=1")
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
