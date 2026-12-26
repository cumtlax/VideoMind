"""RabbitMQ 消息协议和 Worker 边界的无服务单元测试。"""

import unittest
from unittest.mock import patch
from uuid import uuid4

from videomind.workflow.queue import TaskMessage, rabbit_url


class V24QueueTests(unittest.TestCase):
    def test_local_credentials_and_custom_url(self):
        with patch.dict(
            "os.environ",
            {"RABBITMQ_DEFAULT_USER": "worker", "RABBITMQ_DEFAULT_PASS": "a:b#c", "RABBITMQ_URL": ""},
        ):
            self.assertEqual(rabbit_url(), "amqp://worker:a%3Ab%23c@127.0.0.1:5672/%2F")
            with patch.dict("os.environ", {"RABBITMQ_URL": "amqp://custom/"}):
                self.assertEqual(rabbit_url(), "amqp://custom/")

    def test_task_message_round_trip(self):
        message = TaskMessage(uuid4(), 3)
        self.assertEqual(TaskMessage.parse(message.body()), message)

    def test_task_message_rejects_invalid_body(self):
        for body in (
            b"{}",
            b"not-json",
            b'{"task_id":"bad","generation":1}',
            b'{"task_id":"00000000-0000-0000-0000-000000000001","generation":0}',
        ):
            with self.assertRaises(ValueError):
                TaskMessage.parse(body)


if __name__ == "__main__":
    unittest.main()
