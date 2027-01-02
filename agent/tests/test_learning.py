"""S4 学习产物持久化：原例去重、两条写入路径、临时运行、清空与迁移。"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from pathlib import Path
import json
from videomind.service import ChatService
from videomind.storage import learning, pending
from videomind.storage.conversation import MemoryStore
from videomind.storage.database import connection, initialize
from videomind.storage.repositories import TaskRepository


def sample_trace():
    path = Path(__file__).resolve().parents[2] / "agent/tests/fixtures/visualization/cycle.json"
    return json.loads(path.read_text(encoding="utf8"))


def visualization_draft(**overrides):
    draft = {
        "type": "visualization",
        "slot": "demo",
        "title": "环形链表 II · 快慢指针",
        "source_label": "原片案例 · AI 动画",
        "trace": sample_trace(),
    }
    draft.update(overrides)
    return draft


def note_draft(**overrides):
    draft = {
        "type": "note",
        "slot": "note",
        "title": "二分查找笔记",
        "content": "# 思路\n每轮比较中点并排除一半。",
        "references": [{"type": "video", "start_ms": 12000, "end_ms": 18000}],
        "source_label": "原片案例",
    }
    draft.update(overrides)
    return draft


def owner_of(conversation_id):
    with connection() as db:
        return db.execute(
            "SELECT user_id FROM conversations WHERE id=%s", (conversation_id,)
        ).fetchone()[0]


def count_table(table, conversation_id):
    with connection() as db:
        return db.execute(
            f"SELECT count(*) FROM {table} WHERE conversation_id=%s", (conversation_id,)
        ).fetchone()[0]


@unittest.skipUnless(os.environ.get("VIDEOMIND_TEST_DSN"), "需要独立测试库")
class LearningStoreTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"],
                VIDEOMIND_SCHEMA="learning_" + uuid4().hex,
            )
        )
        initialize()
        self.chat = ChatService.open(uuid4().hex, "学习产物")
        self.cid = self.chat.conversation_id
        self.owner = owner_of(self.cid)

    def test_persist_dedupes_by_turn_and_slot(self):
        turn = uuid4()
        with connection() as db, db.transaction():
            first = learning.persist(db, self.cid, turn, [visualization_draft(), note_draft()])
        self.assertEqual([item["type"] for item in first], ["visualization", "note"])
        # 同一轮同一插槽的重复写入复用已有产物
        with connection() as db, db.transaction():
            again = learning.persist(db, self.cid, turn, [visualization_draft(), note_draft()])
        self.assertEqual(again, first)
        self.assertEqual(count_table("visualizations", self.cid), 1)
        self.assertEqual(count_table("learning_notes", self.cid), 1)
        # 不同轮次可以创建独立产物
        other_turn = uuid4()
        with connection() as db, db.transaction():
            second = learning.persist(db, self.cid, other_turn, [visualization_draft()])
        self.assertNotEqual(second[0]["id"], first[0]["id"])
        self.assertEqual(count_table("visualizations", self.cid), 2)
        # 不支持的草稿类型整体回滚
        with self.assertRaises(learning.ArtifactInvalid):
            with connection() as db, db.transaction():
                learning.persist(db, self.cid, uuid4(), [{"type": "unknown"}])

    def test_append_method_keeps_id_and_prevents_stale_update(self):
        video, task, _ = TaskRepository().register(self.cid, str(uuid4()), "LOCAL", "视频", "v1")
        identifier = str(uuid4())
        original = visualization_draft(id=identifier, video_id=str(video))
        spec = original["trace"]["spec"]
        spec.update(programs=[{"approach":"甲"}], pending_methods=["乙"])
        self.chat.store.save(video, "演示", "完成", [], drafts=[original])
        updated = visualization_draft(id=identifier, video_id=str(video), task_id=str(task),
            supplement={"completed":["甲"]}, source_refs=[])
        updated["trace"]["spec"].update(programs=[{"approach":"甲"}, {"approach":"乙"}], pending_methods=[])
        updated["trace"]["alternatives"] = [sample_trace()]
        self.chat.store.save(video, "补方法", "完成", [], drafts=[updated])
        self.assertEqual(count_table("visualizations", self.cid), 1)
        detail = learning.visualization_detail(identifier, conversation_id=self.cid)
        self.assertEqual(len(detail["alternatives"]), 1)
        with self.assertRaises(learning.ArtifactInvalid):
            self.chat.store.save(video, "过期请求", "完成", [], drafts=[updated])

    def test_store_save_and_pending_finish_write_same_refs(self):
        store = MemoryStore(self.cid)
        turn = store.save(
            None, "演示一下", "已生成演示", [], drafts=[visualization_draft(), note_draft()]
        )
        refs = learning.drafts_from_artifacts(
            [item for item in self._message_artifacts(turn) if isinstance(item, dict)]
        )
        self.assertEqual({item["type"] for item in refs}, {"visualization", "note"})
        self.assertEqual(count_table("visualizations", self.cid), 1)
        detail = learning.visualization_detail(refs[0]["id"], owner=self.owner)
        self.assertEqual(detail["title"], "环形链表 II · 快慢指针")
        self.assertEqual(len(detail["frames"]), len(sample_trace()["frames"]))
        self.assertEqual(detail["spec"]["input"], sample_trace()["spec"]["input"])

        # 后台续答路径：pending.finish 也必须写入产物引用
        repo = TaskRepository()
        video, task, _ = repo.register(self.cid, str(uuid4()), "LOCAL", "视频", "v1")
        row = next(r for r in repo.videos_for_conversation(self.cid) if r.id == video)
        spec = {
            "tasks": {str(video): str(task)},
            "needs": {str(video): [{"mode": "any"}]},
            "vision": False,
            "current": str(video),
        }
        version = store.version()
        turn_id, status, created = pending.enqueue(store, version, "总结", row, spec)
        self.assertTrue(created)
        self.assertEqual(status, "WAITING_FOR_VIDEO")
        request = pending.waiting()[0]
        self.assertTrue(pending.claim(request))
        self.assertTrue(
            pending.finish(
                request,
                "后台回答",
                [],
                [],
                drafts=[visualization_draft(request_id="pending-req", slot="demo"), note_draft()],
            )
        )
        with connection() as db:
            artifacts = db.execute(
                "SELECT artifacts FROM messages WHERE conversation_id=%s AND role='ASSISTANT' AND turn_id=%s",
                (self.cid, turn_id),
            ).fetchone()[0]
        pending_refs = learning.drafts_from_artifacts(artifacts)
        self.assertEqual({item["type"] for item in pending_refs}, {"visualization", "note"})
        self.assertEqual(count_table("visualizations", self.cid), 2)
        self.assertEqual(count_table("learning_notes", self.cid), 2)

    def _message_artifacts(self, turn):
        with connection() as db:
            return db.execute(
                "SELECT artifacts FROM messages WHERE conversation_id=%s AND role='ASSISTANT' AND turn_id=%s",
                (self.cid, turn),
            ).fetchone()[0]

    def test_detail_isolation(self):
        store = MemoryStore(self.cid)
        turn = store.save(None, "生成", "好", [], drafts=[visualization_draft()])
        ref = learning.drafts_from_artifacts(self._message_artifacts(turn))[0]
        other = owner_of(ChatService.open(uuid4().hex, "其他人").conversation_id)
        self.assertEqual(learning.visualization_detail(ref["id"], owner=self.owner)["visualization_id"], ref["id"])
        with self.assertRaises(learning.ArtifactMissing):
            learning.visualization_detail(ref["id"], owner=other)
        with self.assertRaises(learning.ArtifactMissing):
            learning.visualization_detail(uuid4(), owner=self.owner)
        note = note_draft()
        with connection() as db, db.transaction():
            note_ref = learning.persist(db, self.cid, uuid4(), [note])[0]
        detail = learning.note_detail(note_ref["id"], owner=self.owner)
        self.assertEqual(detail["title"], "二分查找笔记")
        self.assertEqual(detail["references"][0]["start_ms"], 12000)
        with self.assertRaises(learning.ArtifactMissing):
            learning.note_detail(note_ref["id"], owner=other)

    def test_reusable_methods_run_without_model_and_keep_private_programs(self):
        from videomind.learning.animation import rerun
        from videomind.learning.state import read_state
        from videomind.context.session import ToolContext

        recipe = dict(name="长度", code="a = input\nreturn len(a)", layout="array", approach="计数",
                      origin="视频", ref="AI 生成",
                      program="(a,emit)=>{emit(1,'开始',{values:a});emit(2,'完成',{values:a});return a.length}")
        trace = rerun("长度", {"example": "[1,2]"}, [recipe, recipe | {"name":"方法二"}])
        with connection() as db, db.transaction():
            item, = learning.persist(db, self.cid, uuid4(), [visualization_draft(title="长度",trace=trace)])
        with patch("videomind.learning.animation.generate_trace", side_effect=AssertionError("unexpected model call")):
            detail = learning.visualization_detail(item["id"], example="[]", owner=self.owner)
        self.assertEqual(detail["result"], 0)
        self.assertEqual(detail["alternatives"][0]["result"], 0)
        self.assertNotIn("programs", detail["spec"])
        original = learning.visualization_detail(item["id"], owner=self.owner)
        self.assertEqual(original["result"], 2)
        self.assertEqual(count_table("visualizations", self.cid), 1)
        ctx = ToolContext(self.cid, None)
        ctx.visualization_context = dict(visualization_id=item["id"], example="[]", method=1, step=1)
        self.assertEqual(json.loads(read_state(ctx))["method"], "方法二")

    def test_preview_rejects_missing_programs_and_invalid_inputs(self):
        with connection() as db:
            ref, = learning.persist(db, self.cid, uuid4(), [visualization_draft()])
        for example in (" ", "x"*4097, "x\0", 1, "[]"):
            with self.assertRaises(learning.ArtifactInvalid):
                learning.visualization_detail(ref["id"], example=example, owner=self.owner)
        with self.assertRaises(learning.ArtifactMissing):
            learning.visualization_detail(ref["id"], example="[]", owner=uuid4())

    def test_clear_removes_only_this_conversations_artifacts(self):
        other = ChatService.open(uuid4().hex, "保留")
        other_store = MemoryStore(other.conversation_id)
        other_store.save(None, "另一个", "回答", [], drafts=[visualization_draft(), note_draft()])
        store = MemoryStore(self.cid)
        store.save(None, "问", "答", [{"start_ms": 0, "end_ms": 10}], drafts=[visualization_draft(), note_draft()])
        self.assertEqual(count_table("visualizations", self.cid), 1)
        self.assertEqual(count_table("learning_notes", self.cid), 1)
        store.clear(*store.clear_snapshot())
        self.assertEqual(count_table("visualizations", self.cid), 0)
        self.assertEqual(count_table("learning_notes", self.cid), 0)
        # 另一个会话的产物不受影响
        self.assertEqual(count_table("visualizations", other.conversation_id), 1)
        self.assertEqual(count_table("learning_notes", other.conversation_id), 1)

    def test_upgrade_keeps_original_and_note_input(self):
        from psycopg.types.json import Jsonb
        from videomind.storage.database import migrations_dir

        vid = uuid4()
        link = dict(type="visualization", visualization_id=str(vid), step=1)
        with connection() as db:
            db.execute("DROP TABLE visualizations")
            db.execute((migrations_dir() / "20270101_learning_artifacts.sql").read_text("utf8"))
            for number, example in enumerate(("[1]", "[2]"), 1):
                spec = {"input": {"example": example}}
                db.execute("""INSERT INTO visualizations(visualization_id,conversation_id,revision,
                           request_id,spec,engine_version,code,trace,total_steps)
                           VALUES(%s,%s,%s,%s,%s,'test','{}',%s,0)""",
                           (vid, self.cid, number, str(number), Jsonb(spec), Jsonb({"spec": spec})))
            note, = learning.persist(db, self.cid, uuid4(), [note_draft(references=[dict(link, revision=2)])])
        initialize()
        initialize()
        self.assertEqual(count_table("visualizations", self.cid), 1)
        self.assertEqual(learning.visualization_detail(vid)["spec"]["input"]["example"], "[1]")
        self.assertEqual(learning.note_detail(note["id"])["references"], [dict(link, example="[2]")])

    def test_schema_upgrade_preserves_old_data_and_is_idempotent(self):
        # 模拟旧库：移除三张新表后保留既有业务数据，再执行初始化（与增量迁移同效）
        with connection() as db:
            db.execute("DROP TABLE learning_notes, visualizations CASCADE")
            db.execute(
                "INSERT INTO messages(id,conversation_id,role,content) VALUES(%s,%s,'USER','旧消息')",
                (uuid4(), self.cid),
            )
        initialize()
        with connection() as db:
            tables = {
                row[0]
                for row in db.execute(
                    "SELECT tablename FROM pg_tables WHERE schemaname=current_schema()"
                ).fetchall()
            }
            self.assertTrue({"visualizations", "learning_notes"} <= tables)
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM messages WHERE conversation_id=%s AND content='旧消息'",
                    (self.cid,),
                ).fetchone()[0],
                1,
            )
            indexes = {
                row[0]
                for row in db.execute(
                    "SELECT indexname FROM pg_indexes WHERE schemaname=current_schema()"
                ).fetchall()
            }
            self.assertTrue({"visualizations_first_slot", "learning_notes_first_slot"} <= indexes)
        # 重复执行不报错、不清空新增数据
        store = MemoryStore(self.cid)
        store.save(None, "问", "答", [], drafts=[visualization_draft()])
        initialize()
        self.assertEqual(count_table("visualizations", self.cid), 1)


@unittest.skipUnless(os.environ.get("VIDEOMIND_TEST_DSN"), "需要独立测试库")
class LearningDraftIntegrationTests(unittest.TestCase):
    """S5 工具草稿经 S4 事务持久化后可直接回放。"""

    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"],
                VIDEOMIND_SCHEMA="learning_draft_" + uuid4().hex,
            )
        )
        initialize()
        self.chat = ChatService.open(uuid4().hex, "草稿持久化")
        self.cid = self.chat.conversation_id
        self.owner = owner_of(self.cid)

    def test_tool_draft_persists_and_replays(self):
        import json
        from unittest.mock import Mock

        from videomind.context.session import ToolContext
        from videomind.core.tools import build_tools
        from videomind.storage.models import SessionVideo
        from videomind.video.media import Cue

        video_id, task_id, _ = TaskRepository().register(
            self.cid, "local.mp4", "LOCAL", "回溯", "draft-test"
        )
        row = SessionVideo(video_id, "回溯", 60000, task_id, "READY", "READY", None, "LOCAL", True)
        ctx = ToolContext(self.cid, row.id, model=Mock())
        ctx.videos = lambda: [row]
        ctx.learning = True
        ctx.record(row, "S0001", "SUBTITLE", 0, 6000)
        trace = json.loads((Path(__file__).parent / "fixtures/visualization/cycle.json").read_text(encoding="utf8"))
        example = trace["spec"]["input"]["example"]
        ctx.seen["S0001"] = Cue("S0001", 0, 6, example)
        tools = {tool.name: tool for tool in build_tools(ctx)}
        ctx.visible = {"S0001"}
        with patch("videomind.learning.animation.generate_trace", return_value=trace):
            created = json.loads(tools["create_visualization"].invoke({
                "title": trace["algorithm"], "approach": "快慢指针", "origin": "video",
                "input_quote": example, "source_ids": ["S0001"],
            }))
        self.assertEqual(created["status"], "created")
        store = MemoryStore(self.cid)
        turn = store.save(None, "演示一下", "演示已生成。", [], drafts=ctx.learning_drafts)
        with connection() as db:
            artifacts = db.execute(
                "SELECT artifacts FROM messages WHERE conversation_id=%s AND role='ASSISTANT' AND turn_id=%s",
                (self.cid, turn),
            ).fetchone()[0]
        refs = learning.drafts_from_artifacts(artifacts)
        self.assertEqual(len(refs), 1)
        detail = learning.visualization_detail(refs[0]["id"], owner=self.owner)
        self.assertEqual(detail["title"], trace["algorithm"])
        self.assertEqual(detail["source_label"], "原片案例 · AI 动画")
        self.assertEqual(detail["code"], trace["code"])
        self.assertEqual(detail["result"], trace["result"])
        self.assertEqual(len(detail["frames"]), len(ctx.learning_drafts[0]["trace"]["frames"]))
        self.assertEqual(detail["source_refs"][0]["video_id"], str(row.id))
        self.assertEqual(detail["source_refs"][0]["start_ms"], 0)


if __name__ == "__main__":
    unittest.main()
