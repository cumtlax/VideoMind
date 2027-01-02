"""通用节点关系图：夹具回放、协议校验、追问摘要与复核采样。"""

from __future__ import annotations

import copy
import json
import re
import unittest
from pathlib import Path

from videomind.learning.animation import ResultConflict, _sample_frames, _trace, rerun
from videomind.learning.state import execution_state, read_state

FIXTURES = Path(__file__).parent / "fixtures" / "visualization"
CODE = "x = a\nreturn x"


def load_tree():
    return json.loads((FIXTURES / "tree.json").read_text(encoding="utf-8"))


def recipe(layout="graph", code=CODE):
    return dict(name="测试", time="", space="", language="Python", layout=layout, columns=1,
                code=code, program="()=>{}", approach="思路", origin="AI 补充", ref="AI 生成", ms=None)


def frame(graph=None, line=1, **extra):
    item = {"line": line, "description": "步骤"}
    if graph is not None:
        item["graph"] = graph
    item.update(extra)
    return item


def tree(nodes, edges, **extra):
    return {"layout": "tree", "nodes": nodes, "edges": edges, **extra}


def node(ident, label=None, **extra):
    return {"id": ident, "label": label or f"节点 {ident}", **extra}


def edge(source, target, **extra):
    return {"from": source, "to": target, **extra}


def build(*frames, layout="graph"):
    return _trace("测试", {"example": "1"}, recipe(layout), {"frames": list(frames), "result": 1})


class GraphFixtureTests(unittest.TestCase):
    def test_malformed_region_drops_only_the_overlay(self):
        for invalid in ([None, 1, 2], ["L", 1, 2], [0.5, 1, 2], [0, 2, 1], False, {}, [0, 1, -1]):
            with self.subTest(region=invalid):
                trace = build(frame(values=[2, 3], pointers={"L": 0}, region=invalid),
                              frame(values=[2, 3], region=[0, 1, 2]), layout="bars")
                first, last = trace["frames"]
                self.assertNotIn("region", first)
                self.assertEqual(first["pointers"], {"L": 0})
                self.assertEqual(last["region"], [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "柱图"):
            build(frame(values=[-1], region={}), layout="bars")

    def test_fixture_round_trip_and_protocol(self):
        fixture = load_tree()
        self.assertEqual(fixture["variant"], "graph")
        self.assertEqual(fixture["engine_version"], "wasm-v1")
        self.assertEqual(len(fixture["frames"]), 5)
        self.assertEqual([f["event"] for f in fixture["frames"]], ["enter", "enter", "return", "enter", "done"])
        raw, = fixture["spec"]["programs"],
        raw = copy.deepcopy(raw[0])
        frames = [
            {**{k: v for k, v in item.items() if k not in ("index", "phase", "line_id")}, "line": int(item["line_id"])}
            for item in fixture["frames"]
        ]
        rebuilt = _trace(fixture["algorithm"], fixture["spec"]["input"], raw, {"frames": frames, "result": fixture["result"]})
        self.assertEqual(rebuilt["frames"], fixture["frames"])
        self.assertEqual(rebuilt["total_steps"], fixture["total_steps"])
        self.assertEqual(rebuilt["frames"][1]["graph"]["edges"][0]["from"], "n0")
        self.assertNotIn("state", rebuilt["frames"][1]["graph"]["nodes"][2])
        self.assertEqual(rebuilt["frames"][2]["stack"][0]["call"], "dfs(2, -∞, +∞)")
        self.assertNotIn("stack", rebuilt["frames"][4])

    def test_level_order_children_respect_left_right_slots(self):
        fixture = load_tree()
        graph = fixture["frames"][1]["graph"]
        self.assertEqual(graph["nodes"][0]["label"], "节点 2")
        self.assertEqual(graph["nodes"][1]["label"], "节点 1")
        self.assertEqual(graph["nodes"][2]["label"], "节点 3")
        left, right = graph["edges"]
        self.assertEqual((left["from"], left["to"], left["slot"]), ("n0", "n1", "left"))
        self.assertEqual((right["from"], right["to"], right["slot"]), ("n0", "n2", "right"))
        self.assertEqual(graph["nodes"][1]["note"], "(-∞, 2)")

    def test_state_summary_keeps_focus_edges_and_stack(self):
        trace = load_tree()
        state = execution_state(trace, 1)
        graph = state["graph"]
        self.assertEqual(graph["layout"], "tree")
        self.assertEqual(graph["nodes"], 3)
        self.assertEqual([(n["label"], n.get("state"), n.get("note")) for n in graph["focus"]],
                         [("节点 1", "active", "(-∞, 2)")])
        self.assertEqual([n["label"] for n in graph["related"]], ["节点 2"])
        self.assertEqual(graph["edges"][0]["label"], "上界 2")
        self.assertEqual(state["stack"][-1]["call"], "dfs(1, -∞, 2)")
        self.assertEqual(state["stack_depth"], 2)
        self.assertEqual(state["line_number"], 1)
        self.assertEqual(state["code_line"], "def dfs(node, low, high):")
        done = execution_state(trace, 4)
        self.assertEqual(done["graph"]["focus"], [])
        self.assertEqual(done["graph"]["nodes"], 3)
        self.assertNotIn("related", done["graph"])
        self.assertNotIn("stack", done)
        self.assertIn("edges", done["graph"])

    def test_read_state_serves_graph_summary_for_frozen_step(self):
        trace = load_tree()
        from videomind.learning import state as module

        ctx = type("Ctx", (), {})()
        ctx.learning_drafts = [{"type": "visualization", "id": "v1", "trace": trace}]
        ctx.visualization_context = {"visualization_id": "v1", "step": 3, "method": 0}
        ctx.conversation_id = "c1"
        payload = json.loads(read_state(ctx))
        self.assertEqual(payload["step"], 3)
        self.assertEqual([n["label"] for n in payload["graph"]["focus"]], ["节点 3"])
        self.assertEqual(payload["stack"][-1]["call"], "dfs(3, 2, +∞)")
        self.assertTrue(module.read_state is read_state)


class GraphValidationTests(unittest.TestCase):
    def test_minimal_graph_only_frame_and_empty_tree(self):
        data = build(
            frame(tree([node("r", "节点 2")], [])),
            frame(tree([], [])),
        )
        self.assertEqual(len(data["frames"]), 2)
        self.assertEqual(data["frames"][0]["graph"]["nodes"][0]["label"], "节点 2")
        self.assertEqual(data["frames"][1]["graph"], {"layout": "tree", "nodes": [], "edges": []})
        self.assertNotIn("values", data["frames"][0])

    def test_compact_omits_defaults_and_keeps_aliases(self):
        data = build(frame(tree(
            [node("r", state="active", note="(-∞, +∞)"), node("l")],
            [edge("r", "l", slot="left", state="waiting", label="上界 2")],
            pointers=[{"name": "cur", "node": "l"}],
        )))
        graph = data["frames"][0]["graph"]
        self.assertEqual(graph["nodes"][0], {"id": "r", "label": "节点 r", "state": "active", "note": "(-∞, +∞)"})
        self.assertEqual(graph["nodes"][1], {"id": "l", "label": "节点 l"})
        self.assertEqual(graph["edges"][0], {"from": "r", "to": "l", "slot": "left", "state": "waiting", "label": "上界 2"})
        self.assertEqual(graph["pointers"], [{"name": "cur", "node": "l"}])

    def test_invalid_graphs_report_frame_and_field(self):
        cases = [
            (tree([node("r"), node("r")], []), "第0帧 graph 节点 id 重复"),
            (tree([node("r")], [edge("r", "x")]), "第0帧 graph edges[0] 悬空"),
            (tree([node("r"), node("l")], [edge("r", "l", slot="up")]), "slot 只能是 left 或 right"),
            (tree([node("a"), node("b")], [edge("a", "b"), edge("b", "a")]), "树中存在环"),
            (tree([node("r"), node("a"), node("b")], [edge("r", "a"), edge("r", "b"), edge("a", "b")]), "多个父节点"),
            (tree([node("r"), node("a"), node("b")], [edge("r", "a", slot="left"), edge("r", "b", slot="left")]), "重复的 left 孩子"),
            (tree([node("r"), node("a"), node("b")], [edge("r", "a", slot="left"), edge("r", "b")]), "混用左右槽"),
        ]
        for graph, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, re.escape(message)):
                build(frame(graph))

    def test_cycle_and_self_loop_allowed_for_non_tree_graphs(self):
        nodes = [node("a"), node("b"), node("c")]
        edges = [edge("a", "b"), edge("b", "a"), edge("c", "c")]
        for layout in ("linear", "network"):
            data = build(frame({"layout": layout, "nodes": nodes, "edges": edges}))
            self.assertEqual(len(data["frames"][0]["graph"]["edges"]), 3)
        multi = [node("a"), node("b"), node("c")]
        disconnected = [edge("a", "b")]
        data = build(frame({"layout": "network", "nodes": multi, "edges": disconnected}))
        self.assertEqual(data["frames"][0]["graph"]["edges"][0]["to"], "b")

    def test_graph_decorations_do_not_override_structure(self):
        graph = dict(layout="linear", nodes=[node("r", state="busy"), node("s")],
                     edges=[edge("r", "s", state=None, slot="left")],
                     pointers=[{}, dict(name="bad", node="missing"), dict(name="cur", node="r"),
                               dict(name="cur", node="r")])
        clean = build(frame(graph))["frames"][0]["graph"]
        self.assertEqual(clean["pointers"], [{"name":"cur", "node":"r"}])
        self.assertNotIn("state", clean["nodes"][0])
        self.assertEqual(clean["edges"], [{"from":"r", "to":"s"}])

    def test_stack_keeps_recent_calls_and_original_depth(self):
        stack = [dict(id="duplicate", call=f"f({i})") for i in range(80)]
        data = build(frame(tree([node("r")], []), stack=stack))
        calls = data["frames"][0]["stack"]
        self.assertEqual(len(calls), 64)
        self.assertEqual(len({c["id"] for c in calls}), 64)
        self.assertEqual(calls[-1]["call"], "f(79)")
        self.assertEqual(execution_state(data, 0)["stack_depth"], 80)

    def test_auxiliary_fields_degrade_independently(self):
        rows = [None, {"values": "broken"}, *[{"values":[i]} for i in range(12)]]
        item = frame(values=[2,3], rows=rows, pointers={"L":0,"R":None}, stack=False,
                     highlight=[1, -1, None, {}], variables=None, svg={}, graph={"nodes":"bad"})
        first = build(item, layout="array")["frames"][0]
        self.assertEqual(first["pointers"], {"L":0})
        self.assertEqual(first["highlight"], [1])
        self.assertEqual(len(first["rows"]), 12)
        self.assertNotIn("stack", first)
        self.assertEqual(first["values"], [2,3])
        self.assertEqual(first["variables"], {})
        large = build(frame(values=[1], rows=[{"values":[i]} for i in range(40)]), layout="array")["frames"][0]
        self.assertEqual((len(large["rows"]), large["hidden_rows"]), (32, 8))

    def test_graph_size_limits_and_required_media(self):
        big = [node(f"n{i}") for i in range(257)]
        graph = dict(layout="linear", nodes=big[:-1], edges=[])
        self.assertEqual(len(build(frame(graph))["frames"][0]["graph"]["nodes"]), 256)
        with self.assertRaises(ValueError):
            build(frame(graph | {"nodes": big}))
        with self.assertRaisesRegex(ValueError, "graph 需要显式 nodes"):
            build({"line": 1, "description": "没有画面"})

    def test_non_graph_layout_can_carry_stack(self):
        data = build(frame(line=1, values=[1, 2], stack=[{"id": "c0", "call": "f(1)"}]), layout="array")
        self.assertEqual(data["variant"], "array")
        self.assertEqual(data["frames"][0]["stack"][0]["call"], "f(1)")

    def test_empty_rows_are_dropped(self):
        data = build(frame(line=1, values=[1, 2], rows=[{"label": "栈"}, {"label": "序列", "values": [1, 2]}]), layout="array")
        rows = data["frames"][0]["rows"]
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["label"], rows[0]["values"]), ("序列", [1, 2]))
        with self.assertRaisesRegex(ValueError, "缺少 values"):
            build(frame(line=1, rows=[{"label": "空栈"}]), layout="array")


class RuntimeTests(unittest.TestCase):
    def test_preserve_model_states_and_numeric_stack_ids(self):
        graph = tree([node("a", state="active"), node("b", state="active")], [edge("a", "b")])
        stack = [dict(id=i, call="f()", status="执行中") for i in (1, 2)]
        step = build(frame(graph, stack=stack))["frames"][0]
        self.assertEqual([n["state"] for n in step["graph"]["nodes"]], ["active", "active"])
        self.assertEqual(step["stack"][0]["status"], "执行中")
        self.assertEqual(step["stack"][1]["id"], "2")

    def test_every_graph_frame_needs_nodes(self):
        for missing in (frame(), frame(values=[1]), frame({"edges": []})):
            with self.assertRaisesRegex(ValueError, "第1帧 graph"):
                build(frame(tree([], [])), missing)

    def test_sparse_tree_and_source_anchors(self):
        method = recipe() | {"program": """(input, emit) => {
          const t = binaryTree(input)
          emit('first', 'start', {graph:t.view(t.root)})
          emit('second', 'end', {graph:t.view()})
          return t.nodes.length
        }""", "anchors":{"first":1,"second":2}, "code": "x = a\nreturn len(x)"}
        for data, count in (("[]", 0), ("[0]", 1), ("[1,null,3,2]", 3)):
            trace = rerun("tree", {"example": data}, [method])
            self.assertEqual(trace["result"], count)
            self.assertEqual([f["line_id"] for f in trace["frames"]], ["1", "2"])
        edges = trace["frames"][0]["graph"]["edges"]
        self.assertEqual([(e["from"], e["to"], e["slot"]) for e in edges],
                         [("n0", "n2", "right"), ("n2", "n3", "left")])

    def test_no_majority_vote_for_conflicting_results(self):
        def method(result):
            return recipe("array") | {"program": "(a,e)=>{e(1,'step',{values:a});return " + result + "}"}
        for x, y in [("true", "false"), ("1", "true"), ("[1]", "[2]"), ('"a"', '"b"')]:
            with self.assertRaises(ResultConflict):
                rerun("test", {"example": "[1]"}, [method(x), method(y), method(y)])


class ReviewSamplingTests(unittest.TestCase):
    def test_long_trace_sampling_keeps_edges_events_and_failures(self):
        frames = [
            {"index": i, "event": "step", "graph": {"nodes": [{"id": "r", "label": "r"}]}}
            for i in range(60)
        ]
        frames[10]["event"] = "first-return"
        frames[33]["graph"]["nodes"][0]["state"] = "error"
        frames[33]["event"] = "failed"
        picked = _sample_frames(frames)
        indexes = [item["index"] for item in picked]
        self.assertEqual(len(indexes), 24)
        self.assertEqual(indexes, sorted(set(indexes)))
        self.assertEqual(indexes[:8], list(range(8)))
        self.assertEqual(indexes[-6:], list(range(54, 60)))
        self.assertIn(10, indexes)
        self.assertIn(33, indexes)
        self.assertEqual(len(_sample_frames(frames[:20])), 20)


if __name__ == "__main__":
    unittest.main()
