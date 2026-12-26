# v24 阶段 5 检索评测

> 本文记录阶段 5 的历史数据。阶段 8 更新了语义过滤与排序，见[短视频系统评测](short-v24.md)。

在独立 PostgreSQL 测试库中使用 demo、RedisJSON 和 PostgreSQL 三份字幕。共 20 道有答案问题，另有 7 道无答案问题。中文跨语言组与对应英文组共用视频。仅评测检索，未调用聊天模型。

按标注时间区间与前五条候选是否有交集计算 Hit@5，不计后续相邻扩展。MRR@5 使用首个正确结果的倒数名次，前五未命中记 0。pgvector 列为系统经过相似度过滤的语义候选，过滤阈值参考关键词命中情况。

| 标注集 | BM25 | pgvector | RRF | 重排序 | 重排序 MRR@5 |
|---|---:|---:|---:|---:|---:|
| demo | 3/3 | 3/3 | 3/3 | 3/3 | 1.000 |
| redisjson | 3/4 | 3/4 | 3/4 | 3/4 | 0.750 |
| redisjson_zh | 0/5 | 2/5 | 1/5 | 2/5 | 0.140 |
| postgres | 4/4 | 4/4 | 4/4 | 4/4 | 1.000 |
| postgres_zh | 2/4 | 2/4 | 2/4 | 2/4 | 0.375 |
| 合计 | 12/20 | 14/20 | 13/20 | 14/20 | 0.610 |

7 道无答案问题各阶段均无返回。中文查英文的最终命中为 4/9。开发中参考了这些标注调整跨语言权重，样本较小，结果仅供回归。视觉资料通过构造的 OCR 和画面描述测试覆盖，未评估真实 OCR 或画面理解准确率。

## 复现

在仓库根目录设置 `VIDEOMIND_TEST_DSN` 指向独立的 pgvector 测试库，安装本地 E5 模型并准备[外部评测资料](../evaluation.md)。脚本仅使用测试库中的 `videomind_v24_bench` 模式。

~~~powershell
uv run --locked python scripts/benchmark_v24.py demo redisjson redisjson_zh postgres postgres_zh
~~~
