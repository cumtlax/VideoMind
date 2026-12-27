"""临时题库环境。每个视频只经过一次实际 Worker，每题复制独立的可读资料。"""

import os
from contextlib import contextmanager
from uuid import uuid4

import psycopg
from psycopg.conninfo import make_conninfo
from videomind.config import database_dsn
from videomind.service import ChatService
from videomind.storage.database import connection, initialize, pool, use_database
from videomind.storage.repositories import TaskRepository
from videomind.workflow import queue as mq
from videomind.workflow.worker import VideoWorker


@contextmanager
def isolated_database():
    base = os.getenv("VIDEOMIND_TEST_DSN") or database_dsn()
    if not base:
        raise ValueError("缺少 PostgreSQL 连接配置")
    name = "vm_exam_" + uuid4().hex
    dsn = make_conninfo(base, dbname=name)
    with psycopg.connect(base, autocommit=True, connect_timeout=6) as admin:
        admin.execute("CREATE DATABASE " + name)
        try:
            with psycopg.connect(dsn, autocommit=True) as db:
                db.execute("CREATE EXTENSION vector")
            with use_database(dsn):
                initialize()
                try:
                    yield dsn
                finally:
                    pool().close()
        finally:
            admin.execute("DROP DATABASE " + name + " WITH (FORCE)")


@contextmanager
def isolated_queue():
    # 入口仅在独立评测进程中运行。答题线程启动前恢复路由配置。
    prefix = "vm_exam_" + uuid4().hex
    old = mq.EXCHANGE, mq.QUEUE, mq.DLQ
    mq.EXCHANGE, mq.QUEUE, mq.DLQ = prefix, prefix + ".jobs", prefix + ".dead"
    try:
        q = mq.TaskQueue().open()
        try:
            yield q
        finally:
            try:
                q.open()
                q.channel.queue_delete(queue=mq.QUEUE)
                q.channel.queue_delete(queue=mq.DLQ)
                q.channel.exchange_delete(exchange=mq.EXCHANGE)
            finally:
                q.close()
    finally:
        mq.EXCHANGE, mq.QUEUE, mq.DLQ = old


def prepare(videos):
    chat = ChatService.open("evaluation", "sources")
    ready = {}
    with isolated_queue() as queue:
        worker = VideoWorker(queue=queue)
        for key, video in videos.items():
            chat.register(str(video.path))
            method, _, body = queue.channel.basic_get(queue=mq.QUEUE, auto_ack=False)
            if not method or not worker.process(body):
                raise RuntimeError(f"{key} Worker 未能处理任务")
            queue.channel.basic_ack(method.delivery_tag)
            row = chat.context().select()
            if row.status != "READY" or row.id != chat.current_video_id:
                raise RuntimeError(f"{key} 任务未就绪")
            ready[key] = row
            print(f"{key} 已就绪，{row.completed_parts} 段", flush=True)
    return ready


def attach(chat, video, row):
    """复制 READY 任务快照，不共享问答、模型写入的画面和记忆。"""
    vid, task, reused = TaskRepository().register(
        chat.conversation_id, str(video.path), "LOCAL", row.title, str(row.task_id)
    )
    if reused or vid != row.id:
        raise ValueError("题目会话或视频不匹配")
    with connection() as db, db.transaction():
        db.execute(
            """
            INSERT INTO video_parts(id,task_id,video_id,part_number,start_ms,end_ms,status,metadata)
            SELECT gen_random_uuid(),%s,video_id,part_number,start_ms,end_ms,status,metadata
            FROM video_parts WHERE task_id=%s AND status='READY'
        """,
            (task, row.task_id),
        )
        db.execute(
            """
            WITH mapping AS MATERIALIZED (
                SELECT s.id AS old_id,gen_random_uuid() AS new_id,p2.id AS new_part
                FROM video_segments s JOIN video_parts p ON p.id=s.part_id
                JOIN video_parts p2 ON p2.task_id=%s AND p2.part_number=p.part_number
                WHERE p.task_id=%s
            ), inserted AS (
                INSERT INTO video_segments(id,video_id,part_id,segment_type,source_start_ms,source_end_ms,
                    content,frame_path,confidence,is_generated,metadata)
                SELECT m.new_id,s.video_id,m.new_part,s.segment_type,s.source_start_ms,s.source_end_ms,
                    s.content,s.frame_path,s.confidence,s.is_generated,s.metadata
                FROM mapping m JOIN video_segments s ON s.id=m.old_id RETURNING id
            )
            INSERT INTO video_vectors(id,segment_id,model,dimensions,content_hash,embedding)
            SELECT gen_random_uuid(),i.id,v.model,v.dimensions,v.content_hash,v.embedding
            FROM inserted i JOIN mapping m ON m.new_id=i.id JOIN video_vectors v ON v.segment_id=m.old_id
        """,
            (task, row.task_id),
        )
        db.execute(
            """UPDATE video_tasks SET status='READY',current_stage='READY',delivery_state='CONFIRMED',
                   completed_parts=%s,total_parts=%s,finished_at=now() WHERE id=%s""",
            (row.completed_parts, row.total_parts, task),
        )
    chat.current_video_id = vid
