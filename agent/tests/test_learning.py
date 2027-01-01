"""S4 学习产物持久化：首版去重、两条写入路径、改例版本、清空与迁移。"""

from __future__ import annotations

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

from videomind.algorithms import run_demo
from videomind.service import ChatService
from videomind.storage import learning, pending
from videomind.storage.conversation import MemoryStore
from videomind.storage.database import connection, initialize
from videomind.storage.repositories import TaskRepository


def sample_trace(nums=(1, 3, 5, 7), target=5):
    return run_demo("binary_search", "closed", {"nums": list(nums), "target": target}).model_dump(
        mode="json"
    )


def visualization_draft(**overrides):
    draft = {
        "type": "visualization",
        "slot": "demo",
        "title": "704 二分查找 · 闭区间",
        "source_label": "原片案例 · 模板演示",
        "request_id": "first-req",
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
        self.assertEqual(first[0]["revision"], 1)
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

    def test_store_save_and_pending_finish_write_same_refs(self):
        store = MemoryStore(self.cid)
        turn = store.save(
            None, "演示一下", "已生成演示", [], drafts=[visualization_draft(), note_draft()]
        )
        refs = learning.drafts_from_artifacts(
            [item for item in self._message_artifacts(turn) if isinstance(item, dict)]
        )
        self.assertEqual({item["type"] for item in refs}, {"visualization", "note"})
        self.assertEqual(refs[0]["revision"], 1)
        self.assertEqual(count_table("visualizations", self.cid), 1)
        detail = learning.visualization_detail(refs[0]["id"], owner=self.owner)
        self.assertEqual(detail["revision"], 1)
        self.assertEqual(detail["latest_revision"], 1)
        self.assertEqual(detail["title"], "704 二分查找 · 闭区间")
        self.assertEqual(len(detail["frames"]), len(sample_trace()["frames"]))
        self.assertEqual(detail["spec"]["input"], {"nums": [1, 3, 5, 7], "target": 5})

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

    def test_detail_isolation_and_invalid_revision(self):
        store = MemoryStore(self.cid)
        turn = store.save(None, "生成", "好", [], drafts=[visualization_draft()])
        ref = learning.drafts_from_artifacts(self._message_artifacts(turn))[0]
        other = owner_of(ChatService.open(uuid4().hex, "其他人").conversation_id)
        self.assertEqual(learning.visualization_detail(ref["id"], owner=self.owner)["revision"], 1)
        with self.assertRaises(learning.ArtifactMissing):
            learning.visualization_detail(ref["id"], owner=other)
        with self.assertRaises(learning.ArtifactMissing):
            learning.visualization_detail(uuid4(), owner=self.owner)
        with self.assertRaises(learning.ArtifactMissing):
            learning.visualization_detail(ref["id"], 9, owner=self.owner)
        with self.assertRaises(learning.ArtifactInvalid):
            learning.visualization_detail(ref["id"], 0, owner=self.owner)
        note = note_draft()
        with connection() as db, db.transaction():
            note_ref = learning.persist(db, self.cid, uuid4(), [note])[0]
        detail = learning.note_detail(note_ref["id"], owner=self.owner)
        self.assertEqual(detail["title"], "二分查找笔记")
        self.assertEqual(detail["references"][0]["start_ms"], 12000)
        with self.assertRaises(learning.ArtifactMissing):
            learning.note_detail(note_ref["id"], owner=other)

    def test_revision_replay_conflict_and_validation(self):
        store = MemoryStore(self.cid)
        turn = store.save(None, "生成", "好", [], drafts=[visualization_draft()])
        vid = learning.drafts_from_artifacts(self._message_artifacts(turn))[0]["id"]
        payload = {"nums": [1, 3, 5, 7], "target": 5}
        created = learning.create_revision(vid, 1, payload, "rev-1", owner=self.owner)
        self.assertEqual(created["revision"], 2)
        self.assertEqual(created["latest_revision"], 2)
        self.assertEqual([r["revision"] for r in created["revisions"]], [1, 2])
        self.assertEqual(created["result"], 2)
        self.assertEqual(created["base_revision"], 1)
        self.assertEqual(created["source_label"], "自定义案例 · 模板演示")
        self.assertEqual(created["spec"]["input"], payload)
        self.assertEqual(count_table("visualizations", self.cid), 2)
        # 同请求同输入重放返回原版本，不新增行
        replay = learning.create_revision(vid, 1, payload, "rev-1", owner=self.owner)
        self.assertEqual(replay["revision"], 2)
        self.assertEqual(count_table("visualizations", self.cid), 2)
        # 同请求编号不同输入 / 不同基线冲突
        with self.assertRaises(learning.ArtifactConflict):
            learning.create_revision(vid, 1, {"nums": [1, 2], "target": 2}, "rev-1", owner=self.owner)
        with self.assertRaises(learning.ArtifactConflict):
            learning.create_revision(vid, 2, payload, "rev-1", owner=self.owner)
        # 旧基线新请求冲突
        with self.assertRaises(learning.ArtifactConflict):
            learning.create_revision(vid, 1, {"nums": [1, 2, 3], "target": 3}, "rev-old", owner=self.owner)
        # 最新基线继续创建新版本
        third = learning.create_revision(vid, 2, {"nums": [1, 2, 3], "target": 3}, "rev-2", owner=self.owner)
        self.assertEqual(third["revision"], 3)
        self.assertEqual(third["latest_revision"], 3)
        self.assertEqual(len(third["revisions"]), 3)
        # 非法输入、越权与不存在
        with self.assertRaises(learning.ArtifactInvalid):
            learning.create_revision(vid, 3, {"nums": [3, 1], "target": 1}, "bad-input", owner=self.owner)
        with self.assertRaises(learning.ArtifactInvalid):
            learning.create_revision(vid, 3, {"nums": [True], "target": 1}, "bool-input", owner=self.owner)
        self.assertEqual(count_table("visualizations", self.cid), 3)
        other = owner_of(ChatService.open(uuid4().hex, "其他人").conversation_id)
        with self.assertRaises(learning.ArtifactMissing):
            learning.create_revision(vid, 3, {"nums": [1], "target": 1}, "x", owner=other)
        with self.assertRaises(learning.ArtifactMissing):
            learning.create_revision(str(uuid4()), 1, {"nums": [1], "target": 1}, "x", owner=self.owner)
        with self.assertRaises(learning.ArtifactInvalid):
            learning.create_revision(vid, 0, payload, "x", owner=self.owner)
        with self.assertRaises(learning.ArtifactInvalid):
            learning.create_revision(vid, 3, payload, "", owner=self.owner)

    def test_concurrent_revisions_on_same_base_only_one_wins(self):
        store = MemoryStore(self.cid)
        turn = store.save(None, "生成", "好", [], drafts=[visualization_draft()])
        vid = learning.drafts_from_artifacts(self._message_artifacts(turn))[0]["id"]

        def attempt(pair):
            request_id, target = pair
            try:
                detail = learning.create_revision(
                    vid, 1, {"nums": [1, 3, 5, 7], "target": target}, request_id, owner=self.owner
                )
                return ("ok", detail["revision"])
            except learning.ArtifactConflict:
                return ("conflict", None)

        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(attempt, [("c-1", 3), ("c-2", 7)]))
        self.assertEqual(sorted(item[0] for item in results), ["conflict", "ok"])
        self.assertEqual(count_table("visualizations", self.cid), 2)

    def test_clear_removes_only_this_conversations_artifacts(self):
        other = ChatService.open(uuid4().hex, "保留")
        other_store = MemoryStore(other.conversation_id)
        other_store.save(None, "另一个", "回答", [], drafts=[visualization_draft(), note_draft()])
        store = MemoryStore(self.cid)
        store.save(None, "问", "答", [{"start_ms": 0, "end_ms": 10}], drafts=[visualization_draft(), note_draft()])
        self.assertEqual(count_table("visualizations", self.cid), 1)
        self.assertEqual(count_table("learning_notes", self.cid), 1)
        self.assertEqual(count_table("algorithm_examples", other.conversation_id), 0)
        store.clear(*store.clear_snapshot())
        self.assertEqual(count_table("visualizations", self.cid), 0)
        self.assertEqual(count_table("learning_notes", self.cid), 0)
        self.assertEqual(count_table("algorithm_examples", self.cid), 0)
        # 另一个会话的产物不受影响
        self.assertEqual(count_table("visualizations", other.conversation_id), 1)
        self.assertEqual(count_table("learning_notes", other.conversation_id), 1)

    def test_schema_upgrade_preserves_old_data_and_is_idempotent(self):
        # 模拟旧库：移除三张新表后保留既有业务数据，再执行初始化（与增量迁移同效）
        with connection() as db:
            db.execute("DROP TABLE learning_notes, visualizations, algorithm_examples CASCADE")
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
            self.assertTrue({"algorithm_examples", "visualizations", "learning_notes"} <= tables)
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
            self.assertTrue({"visualizations_first_slot", "visualizations_request", "learning_notes_first_slot"} <= indexes)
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
        row = SessionVideo(video_id, "回溯", 60000, task_id, "READY", "READY", 1, 1, None,
                           [[0, 60000]], "LOCAL", True)
        ctx = ToolContext(self.cid, row.id, model=Mock())
        ctx.videos = lambda: [row]
        ctx.learning = True
        ctx.record(row, "S0001", "SUBTITLE", 0, 6000)
        ctx.seen["S0001"] = Cue("S0001", 0, 6, "数组为 [1, 2, 3]，目标值是 2。left <= right，right = mid - 1。")
        tools = {tool.name: tool for tool in build_tools(ctx)}
        verified = json.loads(tools["extract_example"].invoke({
            "algorithm": "binary_search", "variant": "closed",
            "nums": [1, 2, 3], "target": 2, "source_ids": ["S0001"],
        }))
        self.assertEqual(verified["status"], "verified")
        created = json.loads(tools["create_visualization"].invoke({"candidate_id": verified["candidate_id"]}))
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
        self.assertEqual(detail["revision"], 1)
        self.assertEqual(detail["title"], "704 二分查找 · 闭区间")
        self.assertEqual(detail["source_label"], "原片案例 · 模板演示")
        self.assertEqual(detail["spec"]["input"], {"nums": [1, 2, 3], "target": 2})
        self.assertEqual(detail["result"], 1)
        self.assertEqual(len(detail["frames"]), len(ctx.learning_drafts[0]["trace"]["frames"]))
        self.assertEqual(detail["source_refs"][0]["video_id"], str(row.id))
        self.assertEqual(detail["source_refs"][0]["start_ms"], 0)


if __name__ == "__main__":
    unittest.main()
