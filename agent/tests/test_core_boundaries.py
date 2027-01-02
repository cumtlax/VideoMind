"""验证工具调用边界。"""

import unittest
from unittest.mock import Mock
from uuid import uuid4

from videomind.context.session import ToolContext
from videomind.core.executor import ToolExecutor


class CoreBoundaryTests(unittest.TestCase):
    def test_duplicate_calls_never_reinvoke_tool(self):
        ctx = ToolContext(uuid4())
        tool = Mock()
        tool.name = "search_video"
        tool.invoke.return_value = "资料"
        log, messages = [], []
        executor = ToolExecutor(ctx, [tool], log, None)
        call = {"id": "one", "name": "search_video", "args": {"query": "问题"}}
        executor.execute([call], messages)
        executor.execute([dict(call, id="two")], messages)
        tool.invoke.assert_called_once_with(call["args"])
        self.assertEqual(len(log), 1)
        self.assertEqual([m.tool_call_id for m in messages], ["one", "two"])
        self.assertNotIn("资料", messages[1].content)
