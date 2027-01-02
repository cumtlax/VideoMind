"""S4 学习产物接口：引用、详情、改例、笔记与签名兼容。"""

from __future__ import annotations

import os
import secrets
import unittest
from hashlib import sha256
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pathlib import Path
import json
from videomind.service import ChatService
from videomind.storage import learning
from videomind.storage.conversation import MemoryStore
from videomind.storage.database import connection, initialize

from backend.main import create_app


def sample_trace():
    path = Path(__file__).resolve().parents[2] / "agent/tests/fixtures/visualization/tree.json"
    return json.loads(path.read_text(encoding="utf8"))


def artifacts_of(conversation_id):
    with connection() as db:
        rows = db.execute(
            "SELECT artifacts FROM messages WHERE conversation_id=%s AND role='ASSISTANT'",
            (conversation_id,),
        ).fetchall()
    return [row[0] for row in rows]


@unittest.skipUnless(os.getenv("VIDEOMIND_TEST_DSN"), "需要独立测试库")
class LearningApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.secret = secrets.token_urlsafe(48)
        cls.enterClassContext(
            patch.dict(
                os.environ,
                VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"],
                VIDEOMIND_SCHEMA="learning_web_" + uuid4().hex,
                VIDEOMIND_JWT_SECRET=cls.secret,
                VIDEOMIND_JWT_TTL_MINUTES="30",
            )
        )
        initialize()
        cls.client = cls.enterClassContext(TestClient(create_app(env_file=None)))
        cls.password = secrets.token_urlsafe(18)
        cls.alice, cls.a = cls.signup("alice")
        cls.bob, cls.b = cls.signup("bob")

    @classmethod
    def signup(cls, name):
        body = {"username": name, "password": cls.password}
        result = cls.client.post("/api/auth/register", json=body)
        assert result.status_code == 201, result.text
        login = cls.client.post("/api/auth/login", json=body)
        assert login.status_code == 200, login.text
        return result.json(), {"Authorization": "Bearer " + login.json()["access_token"]}

    def setUp(self):
        from backend.core.admission import Admission

        self.enterContext(patch.object(self.client.app.state, "admission", Admission()))

    def create(self, headers):
        result = self.client.post("/api/conversations", headers=headers, json={"title": "学习"})
        self.assertEqual(result.status_code, 201)
        return result.json()["id"]

    def seed(self, cid, note=True):
        drafts = [
            {
                "type": "visualization",
                "slot": "demo",
                "title": "环形链表 II · 快慢指针",
                "source_label": "原片案例 · AI 动画",
                "request_id": "seed",
                "trace": sample_trace(),
            }
        ]
        if note:
            drafts.append(
                {
                    "type": "note",
                    "slot": "note",
                    "title": "二分笔记",
                    "content": "# 思路\n排除一半。",
                    "references": [{"type": "video", "start_ms": 1000, "end_ms": 2000}],
                    "source_label": "原片案例",
                }
            )
        turn = MemoryStore(UUID(cid)).save(None, "演示", "已生成", [], drafts=drafts)
        refs = []
        for artifacts in artifacts_of(UUID(cid)):
            refs.extend(learning.drafts_from_artifacts(artifacts))
        visual = next(item for item in refs if item["type"] == "visualization")
        note_ref = next((item for item in refs if item["type"] == "note"), None)
        return turn, visual, note_ref

    def test_message_references_and_detail_endpoints(self):
        cid = self.create(self.a)
        _, visual, note_ref = self.seed(cid)
        route = f"/api/conversations/{cid}/messages"
        history = self.client.get(route, headers=self.a).json()
        assistant = next(row for row in history if row["role"] == "ASSISTANT")
        self.assertEqual(len(assistant["learning_artifacts"]), 2)
        self.assertEqual(
            {item["type"] for item in assistant["learning_artifacts"]}, {"visualization", "note"}
        )
        self.assertEqual(assistant["learning_artifacts"][0]["id"], visual["id"])

        detail = self.client.get(f"/api/visualizations/{visual['id']}", headers=self.a)
        self.assertEqual(detail.status_code, 200, detail.text)
        body = detail.json()
        self.assertEqual(body["visualization_id"], visual["id"])
        self.assertEqual(body["schema_version"], 2)
        self.assertEqual(body["spec"]["input"], sample_trace()["spec"]["input"])
        self.assertEqual(len(body["frames"]), len(sample_trace()["frames"]))
        self.assertEqual(body["source_label"], "原片案例 · AI 动画")
        self.assertNotIn("conversation_id", body)
        # 他人的演示和不存在的演示
        self.assertEqual(
            self.client.get(f"/api/visualizations/{visual['id']}", headers=self.b).status_code, 404
        )
        self.assertEqual(
            self.client.get(f"/api/visualizations/{uuid4()}", headers=self.a).status_code, 404
        )
        self.assertEqual(self.client.get(f"/api/visualizations/{visual['id']}").status_code, 401)

        note = self.client.get(f"/api/notes/{note_ref['id']}", headers=self.a)
        self.assertEqual(note.status_code, 200, note.text)
        self.assertEqual(note.json()["title"], "二分笔记")
        self.assertEqual(note.json()["references"][0]["start_ms"], 1000)
        self.assertEqual(self.client.get(f"/api/notes/{note_ref['id']}", headers=self.b).status_code, 404)
        self.assertEqual(self.client.get(f"/api/notes/{uuid4()}", headers=self.a).status_code, 404)

    def test_run_preview_never_changes_original(self):
        cid = self.create(self.a)
        _, visual, _ = self.seed(cid, note=False)
        url = f"/api/visualizations/{visual['id']}"
        original = self.client.get(url, headers=self.a).json()
        payload = {"example": "[4,2,6]"}
        self.assertEqual(self.client.post(url+"/run", json=payload).status_code, 401)
        self.assertEqual(self.client.post(url+"/run", headers=self.b, json=payload).status_code, 404)
        for bad in ({}, {"example":" "}, {"example":"x"*4097}, {"example":"[]","trace":{}}):
            self.assertEqual(self.client.post(url+"/run", headers=self.a, json=bad).status_code, 422)
        for _ in range(2):
            response = self.client.post(url+"/run", headers=self.a, json=payload)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["spec"]["input"], payload)
            self.assertNotIn("revision", response.json())
        self.assertEqual(self.client.get(url, headers=self.a).json(), original)

    def test_problem_selection_is_scoped_and_reuses_siblings(self):
        from backend.schemas.chat import AskRequest
        from backend.services.chat import bind_request
        from backend.core.exceptions import ServiceError

        cid, video, task = UUID(self.create(self.a)), uuid4(), uuid4()
        ids = [uuid4(), uuid4()]
        chat = ChatService(cid)
        row = Mock(id=video, task_id=task)
        chat.videos = lambda: [row]
        request = AskRequest(content="演示乙", video_id=video, problem={"visualization_id": ids[0], "index": 1})
        for i, vid in enumerate(ids):
            trace = sample_trace()
            trace["spec"]["problems"] = dict(group=str(ids[0]), index=i, items=[{"title":"甲"}, {"title":"乙"}])
            draft = dict(id=str(vid), type="visualization", slot="demo", trace=trace,
                         source_refs=[dict(video_id=str(video), task_id=str(task))])
            chat.store.save(None, "案例", "已生成", [], drafts=[draft])
            detail = learning.visualization_detail(ids[0], conversation_id=cid)
            self.assertEqual(len(detail["spec"]["problems"]["ids"]), i+1)
            if i == 0:
                bind_request(chat, request)
                self.assertEqual(chat.problem["index"], 1)
                row.task_id = uuid4()
                with self.assertRaises(ServiceError):
                    bind_request(chat, request)
                row.task_id = task
            else:
                with self.assertRaises(ServiceError):
                    bind_request(chat, request)
            with self.assertRaises(learning.ArtifactMissing):
                learning.visualization_detail(vid, conversation_id=uuid4())

    def test_context_validation_and_signature_compatibility(self):
        from backend.schemas.chat import AskRequest
        from backend.services.chat import request_signature

        # 旧请求签名字节保持不变（缺省可视化上下文时排除新增字段）
        old = AskRequest(
            content="你好",
            request_id=UUID("12345678-1234-5678-1234-567812345678"),
        )
        literal = '{"content":"你好","vision":false,"request_id":"12345678-1234-5678-1234-567812345678","video_id":null,"submitted_task_id":null}'
        self.assertEqual(request_signature(old), sha256(literal.encode()).hexdigest())
        with_context = AskRequest(
            content="你好",
            request_id=old.request_id,
            visualization_context={"visualization_id": str(uuid4()), "step": 2},
        )
        self.assertNotEqual(request_signature(with_context), request_signature(old))
        self.assertEqual(AskRequest(content="hi", visualization_context=None).visualization_context, None)

        cid = self.create(self.a)
        _, visual, _ = self.seed(cid, note=False)
        route = f"/api/conversations/{cid}/messages"
        total = self.client.get(f"/api/visualizations/{visual['id']}", headers=self.a).json()["total_steps"]
        base = {"content": "这一步为什么？", "vision": True, "request_id": str(uuid4())}
        # 步骤越界 422
        bad_step = self.client.post(
            route,
            headers=self.a,
            json=base | {
                "visualization_context": {
                    "visualization_id": visual["id"], "step": total + 1
                }
            },
        )
        self.assertEqual(bad_step.status_code, 422, bad_step.text)
        # 不存在或越权 404
        unknown = self.client.post(
            route,
            headers=self.a,
            json=base | {
                "visualization_context": {"visualization_id": str(uuid4()), "step": 0}
            },
        )
        self.assertEqual(unknown.status_code, 404)
        # 其他会话的演示不可引用
        other_cid = self.create(self.a)
        _, other_visual, _ = self.seed(other_cid, note=False)
        cross = self.client.post(
            route,
            headers=self.a,
            json=base | {
                "visualization_context": {
                    "visualization_id": other_visual["id"], "step": 0
                }
            },
        )
        self.assertEqual(cross.status_code, 404)
        # 额外字段仍被拒绝
        extra = self.client.post(
            route, headers=self.a, json=base | {"visualization_context": {"x": 1}}
        )
        self.assertEqual(extra.status_code, 422)

        # 从真实提问入口读取引用，重放不得再次调用模型。
        model = Mock()
        model.invoke.return_value = AIMessage(content='{"mode":"standard","playback":"explain"}')
        model.bind_tools.return_value.invoke.side_effect = [
            AIMessage(content="已读取当前步骤。"),
        ]
        payload = base | {
            "visualization_context": {"visualization_id": visual["id"], "step": 2}
        }
        from videomind.storage import learning
        with patch.object(ChatService, "_ensure_model", return_value=model), patch.object(
            learning, "visualization_detail", wraps=learning.visualization_detail
        ) as read_trace:
            first = self.client.post(route, headers=self.a, json=payload)
            self.assertEqual(first.status_code, 200, first.text)
            replay = self.client.post(route, headers=self.a, json=payload)
            self.assertEqual(replay.json(), first.json())
            read_trace.assert_called_once()
            model.bind_tools.return_value.invoke.assert_called_once()
            sent = model.bind_tools.return_value.invoke.call_args.args[0]
            self.assertTrue(any('"step": 2' in msg.content for msg in sent))
        # 定位指令只经当前前台请求的结果交付
        from backend.services.chat import ask_response
        from videomind.runtime.model import Usage
        from videomind.service import ChatReply

        command = {
            "type": "locate", "command_id": str(uuid4()), "visualization_id": visual["id"],
            "step": 1, "event": "compare", "occurrence": 1,
        }
        reply = ChatReply(
            uuid4(), "已定位。", Usage(), [], [{"steps": []}, {"visualization_command": command}]
        )
        response = ask_response(reply)
        self.assertEqual(response.visualization_command, command)
        empty = ask_response(ChatReply(uuid4(), "普通回答", Usage(), [], [{"steps": []}]))
        self.assertIsNone(empty.visualization_command)

        # 同请求编号换步骤 → 409
        changed = self.client.post(
            route,
            headers=self.a,
            json=payload | {
                "visualization_context": {
                    "visualization_id": visual["id"], "step": 1
                }
            },
        )
        self.assertEqual(changed.status_code, 409)


if __name__ == "__main__":
    unittest.main()
