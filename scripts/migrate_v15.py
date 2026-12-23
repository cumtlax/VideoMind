"""一次性离线导入。仅此独立脚本读取旧文件，Agent 不依赖旧引擎。"""
import argparse
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from videomind.config import configure_memory, load_environment
from videomind.storage.database import connection, use_database


def legacy(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def dialogs(path, conn):
    # 全量导入到没有同名会话的目标库，拒绝合并或覆盖已有历史。
    with legacy(path) as old:
        old.execute("BEGIN")
        tables = {r[0] for r in old.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "turns" not in tables:
            raise ValueError("未找到旧会话表")
        counts = {}
        conn.execute("LOCK TABLE turns,notes,study,profiles,pending IN SHARE ROW EXCLUSIVE MODE")
        for table, columns in [
            ("turns", "media,session,question,answer"), ("notes", "media,session,note"),
            ("study", "media,session,field,data"), ("profiles", "session,note"),
            ("pending", "media,session,job,state")]:
            if table not in tables:
                continue
            if table == "profiles":
                conflicts = conn.execute("SELECT session FROM profiles")
            else:
                conflicts = conn.execute(f"SELECT DISTINCT media,session FROM {table}")
            existing = set(conflicts)
            order = " ORDER BY id" if table == "turns" else ""
            count = 0
            with conn.cursor().copy(f"COPY {table}({columns}) FROM STDIN") as copy:
                for row in old.execute(f"SELECT {columns} FROM {table}" + order):
                    if row[:1 if table == "profiles" else 2] in existing:
                        raise ValueError("存在同名数据，已取消导入。请使用空库或仅迁移向量。")
                    copy.write_row(row)
                    count += 1
            counts[table] = count
        return counts


def blocks(path, conn):
    with legacy(path) as old, conn.cursor() as cur:
        stream = old.execute("SELECT key,vector FROM blocks ORDER BY key")
        count = 0
        while rows := stream.fetchmany(400):
            batch = []
            for key, blob in rows:
                vector = np.frombuffer(blob, dtype="<f4")
                if not (re.fullmatch("[0-9a-f]{64}", key) and len(vector) in (384, 512)
                        and np.isfinite(vector).all()):
                    raise ValueError("旧向量格式不正确，已取消导入")
                batch.append((key, vector))
            cur.executemany("INSERT INTO subtitle_vectors VALUES(%s,%s) ON CONFLICT DO NOTHING", batch)
            count += cur.rowcount
        return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialogs", type=Path)
    parser.add_argument("--blocks", type=Path)
    parser.add_argument("--apply", action="store_true", help="提交事务，默认只试运行")
    args = parser.parse_args()
    if not args.dialogs and not args.blocks:
        parser.error("请指定 --dialogs 或 --blocks")
    args.session = None
    load_environment()
    configure_memory(args)
    with use_database(args.memory_dsn), connection() as conn, conn.transaction(force_rollback=not args.apply):
        counts = dialogs(args.dialogs, conn) if args.dialogs else {}
        if args.blocks:
            counts["subtitle_vectors"] = blocks(args.blocks, conn)
    print("已提交" if args.apply else "试运行，数据未提交", counts)


if __name__ == "__main__":
    main()
