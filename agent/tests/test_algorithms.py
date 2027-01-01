"""S2 确定性演示引擎测试：协议 v2、两种二分变体、used 数组全排列与资源限额。"""

from __future__ import annotations

import json
import random
import time
import unittest
from itertools import permutations as reference_permutations
from pathlib import Path

from videomind.algorithms import DemoInputError, DemoLimitError, RunLimits, catalogue, run_demo

FIXTURES = Path(__file__).parent / "fixtures" / "visualization"


class BinarySearchTests(unittest.TestCase):
    def run_closed(self, nums, target):
        return run_demo("binary_search", "closed", {"nums": nums, "target": target}).model_dump()

    def run_half(self, nums, target):
        return run_demo("binary_search", "half_open", {"nums": nums, "target": target}).model_dump()

    def test_closed_example_mids_and_boundaries(self):
        trace = self.run_closed([1, 3, 5, 7, 9, 11, 13], 9)
        self.assertEqual(trace["result"], 4)
        events = [frame["event"] for frame in trace["frames"]]
        self.assertEqual(events[0], "init")
        self.assertEqual(events[-1], "found")
        mids = [frame["variables"]["mid"] for frame in trace["frames"] if frame["event"] == "compare"]
        self.assertEqual(mids, [3, 5, 4])
        self.assertEqual(trace["total_steps"], len(trace["frames"]) - 1)
        # 比较帧不移动边界，移动帧才改变边界并严格缩小
        compare = trace["frames"][1]
        self.assertEqual((compare["variables"]["left"], compare["variables"]["right"]), (0, 6))
        self.assertEqual(compare["operands"], {
            "value": 7, "target": 9, "relation": "lt", "excluded": [0, 3],
        })
        self.assertIn("排除下标 0–3", compare["description"])
        moved = trace["frames"][2]
        self.assertEqual(moved["event"], "move_left")
        self.assertEqual((moved["variables"]["left"], moved["variables"]["right"]), (4, 6))
        # 命中前先比较，命中与比较分为两帧
        self.assertEqual(trace["frames"][-2]["event"], "compare")
        self.assertEqual(trace["frames"][-2]["operands"]["relation"], "eq")
        # 比较帧没有伪造边界变化
        for index in range(1, len(trace["frames"])):
            now, before = trace["frames"][index], trace["frames"][index - 1]
            if now["event"] not in ("move_left", "move_right"):
                self.assertEqual(
                    (now["variables"]["left"], now["variables"]["right"]),
                    (before["variables"]["left"], before["variables"]["right"]),
                )

    def test_half_open_first_mid_contrasts_with_closed(self):
        nums, target = [1, 3, 5, 7], 1
        closed = self.run_closed(nums, target)
        half = self.run_half(nums, target)
        first = lambda trace: next(
            f["variables"]["mid"] for f in trace["frames"] if f["event"] == "compare"
        )
        self.assertEqual(first(closed), 1)
        self.assertEqual(first(half), 2)
        self.assertEqual(half["frames"][0]["variables"]["right"], 4)
        self.assertEqual(closed["frames"][0]["variables"]["right"], 3)
        self.assertEqual(half["result"], 0)
        self.assertEqual(closed["result"], 0)
        # 右开边界 n 不被访问，任何帧的 mid 均小于 n
        for trace in (closed, half):
            for frame in trace["frames"]:
                mid = frame["variables"]["mid"]
                if mid is not None:
                    self.assertLess(mid, len(nums))

    def test_right_open_boundary_not_accessed(self):
        nums = [2, 4, 6, 8, 10]
        for variant in ("closed", "half_open"):
            trace = run_demo("binary_search", variant, {"nums": nums, "target": 6}).model_dump()
            self.assertEqual(trace["result"], 2)
            for frame in trace["frames"]:
                mid = frame["variables"]["mid"]
                if mid is not None:
                    self.assertLess(mid, len(nums))
                if frame["event"] == "compare":
                    self.assertGreaterEqual(frame["operands"]["value"], 0)

    def test_empty_single_and_not_found(self):
        closed_empty = self.run_closed([], 3)
        self.assertEqual(closed_empty["result"], -1)
        self.assertEqual(closed_empty["frames"][0]["variables"]["right"], -1)
        self.assertEqual([f["event"] for f in closed_empty["frames"]], ["init", "not_found"])
        self.assertEqual(closed_empty["results"], [])
        half_empty = self.run_half([], 3)
        self.assertEqual(half_empty["frames"][0]["variables"]["right"], 0)
        self.assertEqual(half_empty["result"], -1)
        single = self.run_closed([5], 5)
        self.assertEqual(single["result"], 0)
        missing = self.run_half([5], 4)
        self.assertEqual(missing["result"], -1)
        self.assertEqual(missing["frames"][-1]["event"], "not_found")
        # 目标在首尾与区间外
        nums = [-4, 0, 7, 7, 9]
        self.assertIn(self.run_closed(nums, -4)["result"], (0,))
        self.assertIn(self.run_closed(nums, 9)["result"], (4,))
        self.assertEqual(self.run_closed(nums, 10)["result"], -1)
        self.assertEqual(self.run_closed(nums, -5)["result"], -1)

    def test_randomized_property_against_reference(self):
        rng = random.Random(20270101)
        for _ in range(120):
            size = rng.randint(0, 20)
            nums = sorted(rng.randint(-30, 30) for _ in range(size))
            target = rng.choice(nums) if nums and rng.random() < 0.6 else rng.randint(-40, 40)
            for variant in ("closed", "half_open"):
                trace = run_demo("binary_search", variant, {"nums": nums, "target": target}).model_dump()
                result = trace["result"]
                present = target in nums
                if present:
                    self.assertTrue(0 <= result < size and nums[result] == target)
                else:
                    self.assertEqual(result, -1)
                positions = [i for i, v in enumerate(nums) if v == target]
                self.assertEqual(trace["results"], [result] if result != -1 else [])
                if result != -1:
                    self.assertIn(result, positions)
                previous = None
                for frame in trace["frames"]:
                    if previous and frame["event"] in ("move_left", "move_right"):
                        before = previous["variables"]["right"] - previous["variables"]["left"]
                        after = frame["variables"]["right"] - frame["variables"]["left"]
                        self.assertLess(after, before)
                        self.assertGreaterEqual(after, -1)
                    previous = frame

    def test_input_validation(self):
        cases = [
            {"nums": [1, 2], "target": True},
            {"nums": [1, 2], "target": 1.0},
            {"nums": [1, 2], "target": "2"},
            {"nums": [True, 2], "target": 1},
            {"nums": [1.0, 2], "target": 1},
            {"nums": "123", "target": 1},
            {"nums": [1, 2, 3], "target": 1, "extra": 1},
            {"nums": [3, 1], "target": 1},
            {"nums": list(range(65)), "target": 1},
            {"nums": [1, 2]},
            {"nums": [1, 2], "target": 2**53},
            {"nums": [-(2**53)], "target": 1},
        ]
        for payload in cases:
            for variant in ("closed", "half_open"):
                with self.subTest(payload=payload, variant=variant):
                    with self.assertRaises(DemoInputError):
                        run_demo("binary_search", variant, payload)

    def test_line_ids_map_to_real_template_lines(self):
        trace = self.run_closed([1, 3, 5, 7, 9], 3)
        lines = trace["code"]["text"].splitlines()
        mapping = trace["code"]["lines"]
        for frame in trace["frames"]:
            line_id = frame["line_id"]
            if line_id is None:
                self.assertIn(frame["event"], ("init",))
                continue
            self.assertIn(line_id, mapping)
            self.assertGreaterEqual(mapping[line_id], 1)
            self.assertLessEqual(mapping[line_id], len(lines))
        self.assertIn("mid =", lines[mapping["mid"] - 1])
        self.assertIn("left = mid + 1", lines[mapping["move_left"] - 1])
        self.assertIn("right = mid - 1", lines[mapping["move_right"] - 1])
        self.assertIn("return mid", lines[mapping["found"] - 1])
        self.assertIn("return -1", lines[mapping["not_found"] - 1])
        half = self.run_half([1, 3, 5], 3)
        self.assertIn("right = mid", half["code"]["text"].splitlines()[half["code"]["lines"]["move_right"] - 1])


class PermutationTests(unittest.TestCase):
    def run_used(self, nums):
        return run_demo("permutations", "used_array", {"nums": nums}).model_dump()

    def test_n3_results_and_event_order(self):
        trace = self.run_used([1, 2, 3])
        expected = [list(p) for p in reference_permutations([1, 2, 3])]
        self.assertEqual(trace["results"], expected)
        self.assertEqual(len({tuple(p) for p in trace["results"]}), 6)
        self.assertEqual(trace["result"], expected)
        events = [frame["event"] for frame in trace["frames"]]
        self.assertEqual(events[0], "init")
        self.assertEqual(events[-1], "done")
        # mark_used → append_path → enter 固定顺序
        marks = [i for i, e in enumerate(events) if e == "mark_used"]
        self.assertEqual(len(marks), 15)
        for index in marks:
            self.assertEqual(events[index + 1], "append_path")
            self.assertEqual(events[index + 2], "enter")
        # 子调用 return → pop_path → release_used
        returns = [i for i, e in enumerate(events) if e == "return"]
        self.assertEqual(len(returns), 15)
        for index in returns:
            self.assertEqual(events[index + 1], "pop_path")
            self.assertEqual(events[index + 2], "release_used")
        # 每个 save_copy 紧跟在 enter 后（叶子节点），且不会提前出现未来结果
        for index, event in enumerate(events):
            if event == "save_copy":
                self.assertEqual(events[index - 1], "enter")
        last = trace["frames"][-1]
        self.assertEqual(last["variables"], {"i": 3, "path": [], "used": [False, False, False]})
        self.assertEqual(last["stack"], [])
        self.assertIsNone(last["active_node"])
        self.assertEqual(last["result_count"], 6)

    def test_pop_path_keeps_used_then_release(self):
        trace = self.run_used([1, 2, 3])
        frame = next(f for f in trace["frames"] if f["event"] == "pop_path")
        self.assertEqual(frame["line_id"], "pop_path")
        self.assertEqual(frame["phase"], "after")
        self.assertEqual(frame["variables"]["path"], [1, 2])
        self.assertEqual(frame["variables"]["used"], [True, True, True])
        self.assertEqual(frame["variables"]["i"], 2)
        self.assertEqual(frame["operands"], {"index": 2, "value": 3})
        self.assertIn("下一步释放", frame["description"])
        release = next(f for f in trace["frames"] if f["event"] == "release_used")
        self.assertEqual(release["variables"]["used"], [True, True, False])
        self.assertEqual(release["variables"]["path"], [1, 2])
        # return 后栈顶是父调用，且变量 i 为父层下标而非子调用局部 i
        returned = next(f for f in trace["frames"] if f["event"] == "return")
        self.assertEqual(returned["stack"][-1]["depth"], 2)
        self.assertEqual(returned["stack"][-1]["i"], 2)
        self.assertEqual(len(returned["stack"]), 3)
        self.assertEqual(returned["active_node"], "0/0/1")
        self.assertEqual(returned["variables"]["path"], [1, 2, 3])
        self.assertEqual(returned["variables"]["used"], [True, True, True])

    def test_unsorted_input_preserves_scan_order(self):
        for nums in ([3, 1, 2], [-1, 5, 0, 5 - 10]):
            trace = self.run_used(nums)
            expected = [list(p) for p in reference_permutations(nums)]
            self.assertEqual(trace["results"], expected)

    def test_single_element_and_unsupported_inputs(self):
        single = self.run_used([7])
        self.assertEqual(single["results"], [[7]])
        self.assertEqual(single["frames"][-1]["result_count"], 1)
        for payload in (
            {"nums": [1, 1]},
            {"nums": []},
            {"nums": [1, 2, 3, 4, 5, 6]},
            {"nums": [True]},
            {"nums": [1.0]},
            {"nums": ["1"]},
            {"nums": [1], "extra": 2},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(DemoInputError):
                    run_demo("permutations", "used_array", payload)

    def test_snapshots_are_immutable_after_emit(self):
        trace = self.run_used([1, 2, 3])
        first_paths = [list(f["variables"]["path"]) for f in trace["frames"][:8]]
        # 深拷贝：修改后续帧对象不会改变之前帧的内容
        trace["frames"][3]["variables"]["path"].append(99)
        trace["frames"][3]["variables"]["used"][0] = False
        for index in range(3):
            self.assertEqual(trace["frames"][index]["variables"]["path"], first_paths[index])
        source = self.run_used([1, 2, 3])
        self.assertEqual(source["frames"][3]["variables"]["path"], first_paths[3])
        self.assertEqual(source["frames"][3]["variables"]["used"], [True, False, False])

    def test_tree_nodes_are_unique_and_respect_creation_frame(self):
        trace = self.run_used([1, 2, 3])
        nodes = {node["id"]: node for node in trace["nodes"]}
        self.assertEqual(len(nodes), len(trace["nodes"]))
        self.assertEqual(nodes["0"]["created_frame"], 0)
        self.assertEqual(len(nodes), 16)
        for node in trace["nodes"][1:]:
            self.assertIn(node["parent_id"], nodes)
            self.assertEqual(node["depth"], nodes[node["parent_id"]]["depth"] + 1)
            self.assertEqual(node["id"], f"{node['parent_id']}/{node['choice_index']}")
        for frame in trace["frames"]:
            if frame["active_node"] is not None:
                node = nodes[frame["active_node"]]
                self.assertLessEqual(node["created_frame"], frame["index"])
                self.assertEqual(frame["stack"][-1]["node"], frame["active_node"])
                self.assertEqual(frame["stack"][-1]["depth"], node["depth"])
            for entry in frame["stack"]:
                self.assertLessEqual(nodes[entry["node"]]["created_frame"], frame["index"])
            self.assertLessEqual(frame["result_count"], len(trace["results"]))

    def test_frontier_results_visible_only_when_created(self):
        trace = self.run_used([1, 2, 3])
        seen = set()
        for frame in trace["frames"]:
            self.assertLessEqual(frame["result_count"], len(trace["results"]))
            if frame["event"] == "save_copy":
                seen.add(tuple(frame["operands"]["saved"]))
                self.assertEqual(frame["result_count"], len(seen))
            else:
                self.assertLessEqual(frame["result_count"], len(seen))
            if frame["event"] == "done":
                self.assertEqual(frame["result_count"], 6)
        self.assertEqual(len(seen), 6)

    def test_line_ids_map_to_real_template_lines(self):
        trace = self.run_used([1, 2, 3])
        lines = trace["code"]["text"].splitlines()
        mapping = trace["code"]["lines"]
        expected = {
            "scan": "for i in range(len(nums)):",
            "skip": "if used[i]:",
            "mark_used": "used[i] = True",
            "append_path": "path.append(nums[i])",
            "enter": "dfs()",
            "return": "dfs()",
            "save_copy": "results.append(path.copy())",
            "pop_path": "path.pop()",
            "release_used": "used[i] = False",
        }
        for line_id, snippet in expected.items():
            self.assertEqual(lines[mapping[line_id] - 1].strip(), snippet)
            self.assertIn(line_id, mapping)
        for frame in trace["frames"]:
            if frame["line_id"] is not None:
                self.assertIn(frame["line_id"], mapping)
                self.assertLessEqual(mapping[frame["line_id"]], len(lines))
            if frame["event"] in ("init", "done"):
                self.assertIsNone(frame["line_id"])
        self.assertEqual(mapping["enter"], mapping["return"])

    def test_limits_and_maximum_input(self):
        with self.assertRaises(DemoLimitError):
            run_demo("permutations", "used_array", {"nums": [1, 2, 3]}, RunLimits(max_frames=20))
        with self.assertRaises(DemoLimitError):
            run_demo("permutations", "used_array", {"nums": [1, 2, 3]}, RunLimits(max_bytes=1024))
        payload = {"nums": [5, 4, 3, 2, 1]}
        started = time.perf_counter()
        trace = run_demo("permutations", "used_array", payload).model_dump()
        elapsed = time.perf_counter() - started
        encoded = json.dumps(trace, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.assertLessEqual(len(trace["frames"]), 5000)
        self.assertLessEqual(len(encoded), 4 * 1024 * 1024)
        self.assertLess(elapsed, 2.0)
        # 最大输入记录实际规模，供报告引用（不写死为承诺）
        self.assertEqual(len(trace["results"]), 120)
        self.assertGreater(len(trace["frames"]), 3000)

    def test_deterministic_same_output(self):
        first = json.dumps(self.run_used([2, 1, 3]), ensure_ascii=False, sort_keys=True)
        second = json.dumps(self.run_used([2, 1, 3]), ensure_ascii=False, sort_keys=True)
        self.assertEqual(first, second)

    def test_unknown_algorithm_rejected(self):
        with self.assertRaises(DemoInputError):
            run_demo("bubble_sort", "bubble_sort", {"nums": [1, 2]})
        self.assertEqual(
            {item["code_ref"] for item in catalogue()},
            {
                "binary_search.closed.python.v1",
                "binary_search.half_open.python.v1",
                "permutations.used.python.v1",
            },
        )


class FixtureTests(unittest.TestCase):
    """S2 与 S3 共用同一组由真实 runner 生成的夹具。"""

    CASES = {
        "binary_closed.json": ("binary_search", "closed", {"nums": [1, 3, 5, 7, 9, 11, 13], "target": 9}),
        "binary_half_open.json": ("binary_search", "half_open", {"nums": [1, 3, 5, 7, 9, 11, 13], "target": 9}),
        "permutations.json": ("permutations", "used_array", {"nums": [1, 2, 3]}),
    }

    def test_fixtures_match_real_runner_output(self):
        for name, (algorithm, variant, payload) in self.CASES.items():
            path = FIXTURES / name
            self.assertTrue(path.is_file(), f"缺少共享夹具 {name}")
            stored = json.loads(path.read_text(encoding="utf-8"))
            current = run_demo(algorithm, variant, payload).model_dump()
            self.assertEqual(stored, current, f"{name} 与 runner 输出不一致")


if __name__ == "__main__":
    unittest.main()
