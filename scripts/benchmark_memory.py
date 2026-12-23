"""在独立测试库中评测注入上下文与归档检索，不调用聊天模型。"""

import argparse
import json
import os
from contextlib import closing
from pathlib import Path

from videomind.core.decision import video_task
from videomind.memory import Memory
from videomind.rag.embedding import Encoder
from videomind.storage.database import use_database
from videomind.video.media import read_srt


def benchmark(m, encoder=None):
    # 固定模型的结构化输出，仅测量记忆的写入和召回。
    def history(query, **kwargs):
        return "\n".join(x.content for x in m.context(query, encoder=encoder, decision=video_task(**kwargs)))

    def declare(text, field, value):
        m.record_declaration(text, video_task(learning=[dict(quote=text, field=field, value=value)]))

    results = {}
    m.save("列出解决办法", "第一种是加锁。" + "具体说明。" * 200 + "第二种是逻辑过期。")
    results["ordinal"] = "逻辑过期" in history("第二种有什么缺点？", recall="reference", ordinal=2)
    m.save("缓存多长时间", "旧答案是30秒。")
    m.save("你刚才说错了，其实是60秒", "核对后，正确值是60秒。", decision=video_task(correction=0))
    reply = history("到底多久")
    results["correction"] = "60秒" in reply and "30秒" not in reply
    m.save("解释原理", "使用临时互斥锁。但是成本无法确认。")
    results["partial"] = "临时互斥锁" in history("刚才的原理是什么？")
    declare("我更习惯看 Java 的例子", "示例语言", "Java")
    results["preference"] = "Java" in m.learning()
    declare("以后请用 Java 举例", "示例语言", "Java")
    declare("以后不要再用 Java 举例了", "撤销示例语言", "Java")
    results["revocation"] = "Java" not in m.learning()
    declare("缓存穿透我已经懂了", "已掌握", "缓存穿透")
    results["progress"] = "已掌握 缓存穿透" in m.learning()
    m.command("/clear")

    # 三个类别，每类四条相同主题的相关记录。其余轮次为干扰项。
    topics = ["互斥锁", "布隆过滤器", "逻辑过期"]
    for topic in topics:
        for n in range(4):
            m.save(f"练习{topic}{n}", f"{topic}有应用场景。")
    m.save("补充内容", "开头。" + "示例。" * 2100 + "具体阈值是98765。")
    for n in range(104):
        m.save(f"第{n}课", "讲解数组排序。")
    results["detail"] = "98765" in history("具体阈值98765")
    hits = 0
    for topic in topics:
        rows = m.recall(topic, encoder, limit=3)
        hits += sum(topic in q for _, q, _ in rows)
    results["precision@3"] = hits / 9
    results["recall@3"] = hits / 12
    turn = m.archive.find("互斥锁")[0][0]
    m.command(f"/forget-turn {turn}")
    results["forget"] = turn not in [i for i, *_ in m.recall("互斥锁", encoder)]
    return results


def lecture(m, name, encoder):
    """用真实字幕模拟学习历史，每五条字幕构成一轮，按已有时间标注评测。"""
    cues = read_srt(Path(".videomind/dataset") / (name + ".srt"))
    labels = json.loads((Path("evaluation") / (name + ".json")).read_text(encoding="utf8"))
    chunks = {}
    for i in range(0, len(cues), 5):
        group = cues[i : i + 5]
        key = f"Review section {i // 5}"
        chunks[key] = group
        m.save(key, " ".join(c.text for c in group))
    m.save("结束一", "收尾")
    m.save("结束二", "收尾")
    recall, precision, negatives = [], [], []
    for item in labels:
        expected = {
            k
            for k, group in chunks.items()
            if any(c.start < b and c.end > a for a, b in item["windows"] for c in group)
        }
        found = {q for _, q, _ in m.recall(item["query"], encoder, limit=3)}
        if expected:
            recall.append(len(found & expected) / len(expected))
            precision.append(len(found & expected) / 3)
        elif not item["windows"]:
            negatives.append(int(not found))
        else:
            raise ValueError("标注与字幕不匹配")
    return {
        "turns": len(chunks),
        "recall@3": sum(recall) / len(recall),
        "precision@3": sum(precision) / len(precision),
        "empty_negative": negatives,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lectures", action="store_true")
    args = parser.parse_args()
    with use_database(os.environ["VIDEOMIND_TEST_DSN"]):
        for mode, encoder in (("keyword", None), ("bge", Encoder())):
            with closing(Memory(None, (), media_id="benchmark")) as memory:
                print(mode, json.dumps(benchmark(memory, encoder)))
        if args.lectures:
            encoder = Encoder(multilingual=True)
            for name in ("postgres", "redisjson"):
                with closing(Memory(None, (), media_id=name)) as memory:
                    print(name, json.dumps(lecture(memory, name, encoder)))
