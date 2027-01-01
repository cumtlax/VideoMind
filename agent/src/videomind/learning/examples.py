"""算法案例候选校验：核对来源可见性、数值是否出现在引文与变体一致性。"""

from __future__ import annotations

import json
import re
from typing import Any

from videomind.algorithms import DemoInputError, DemoLimitError, run_demo
from videomind.algorithms.registry import REGISTRY

LEFT_BOUNDARY = re.compile(r"lower_bound|找最左|最左侧|第一个等于|第一个不小于|第一个满足|首个满足")
_HALF_ONLY = (
    re.compile(r"right\s*=\s*len\s*\(\s*nums\s*\)(?!\s*-)"),
    re.compile(r"left\s*<\s*right\b"),
    re.compile(r"right\s*=\s*mid\b(?!\s*[-+])"),
)
_CLOSED_ONLY = (
    re.compile(r"len\s*\(\s*nums\s*\)\s*-\s*1"),
    re.compile(r"left\s*<=\s*right\b"),
    re.compile(r"right\s*=\s*mid\s*-\s*1"),
)



_ARRAY = re.compile(r"[\[【]\s*([+-]?\d+(?:\s*[,，、]\s*[+-]?\d+)*)?\s*[\]】]")
_TARGET = re.compile(r"(?:\btarget\b|目标(?:值|数字)?|查找|寻找)\s*(?:为|是|[:：=])?\s*([+-]?\d+)(?![\d.])", re.I)
_SWAP = re.compile(r"\bswap\b|交换法|原地交换|交换位置|nums\s*\[.+?\]\s*,\s*nums\s*\[.+?\]\s*=", re.I)


def _has_int(text: str, value: int) -> bool:
    return bool(re.search(r"(?<![\d.+-])" + re.escape(str(value)) + r"(?![\d.])", text))


def _check_example(text, nums, target, algorithm):
    arrays = {
        tuple(int(x) for x in re.findall(r"[+-]?\d+", match[1] or ""))
        for match in _ARRAY.finditer(text)
    }
    if arrays != {tuple(nums)}:
        return "未能核实唯一、顺序一致的完整数组，请指定视频时间或补充输入。"
    if algorithm == "binary_search" and {int(x) for x in _TARGET.findall(text)} != {target}:
        return "请确认要查找的目标值，不能用数组元素代替目标值。"
    return None

def _result(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def extract_candidate(
    ctx,
    *,
    algorithm: str,
    variant: str,
    nums: list[int] | None = None,
    target: int | None = None,
    source_ids: list[str] | None = None,
    user_input: bool = False,
    language: str = "python",
    concept_only: bool = False,
) -> str:
    """校验模型填写的候选参数，通过后登记本轮短期 candidate_id。"""
    runner = REGISTRY.get((algorithm, variant))
    if runner is None:
        raise ValueError(
            f"暂不支持 {algorithm}.{variant}；只能解释思路或整理笔记，不能生成该变体的演示。"
        )
    clean_ids = [str(item).strip() for item in (source_ids or []) if str(item).strip()]
    row = ctx.select() if clean_ids else None
    seen = ctx.seen
    for key in clean_ids:
        ref = ctx.refs.get(key, {})
        if (key not in seen or (ctx.visible is not None and key not in ctx.visible)
                or ref.get("type") not in {"ASR", "SUBTITLE", "OCR", "FRAME"}
                or ref.get("video_id") != str(row.id) or ref.get("task_id") != str(row.task_id)):
            raise ValueError("来源不属于当前视频任务的可见证据，请重新取证")
    if nums is None or not isinstance(nums, list):
        return _result(
            {
                "status": "needs_input",
                "missing": ["nums"],
                "question": "视频资料里没有给出可核实的数组，能补充一下数组（nums）吗？",
            }
        )
    if not nums and not user_input and algorithm != "binary_search":
        return _result({"status": "needs_input", "missing": ["nums"], "question": "数组为空，能确认要演示的数组吗？"})
    payload: dict[str, Any] = {"nums": list(nums)}
    if algorithm == "binary_search":
        if target is None:
            return _result(
                {
                    "status": "needs_input",
                    "missing": ["target"],
                    "question": "视频资料里没有给出要查找的目标值（target），能补充一下目标值吗？",
                }
            )
        payload["target"] = target
    if not clean_ids and not user_input:
        return _result(
            {
                "status": "needs_input",
                "missing": ["source_ids"],
                "question": "还没有引用画面或字幕里的案例，能指定想演示的例子吗？",
            }
        )
    cited = "\n".join(seen[item].text for item in clean_ids)
    cited = cited.replace("−", "-").replace("－", "-").replace("≤", "<=")
    if algorithm == "permutations" and _SWAP.search(cited) and not concept_only:
        return _result({"status": "unsupported", "message": "原片使用交换法，无法按 used 数组法还原。"})
    if algorithm == "binary_search" and cited.strip():
        if LEFT_BOUNDARY.search(cited) and not user_input:
            return _result(
                {
                    "status": "unsupported",
                    "message": "资料讲的是找最左位置（lower_bound），与精确查找语义不同，"
                    "不能套用精确查找模板；可以解释差异并整理笔记。",
                }
            )
        half = any(pattern.search(cited) for pattern in _HALF_ONLY)
        closed = any(pattern.search(cited) for pattern in _CLOSED_ONLY)
        if variant == "closed" and half and not closed:
            return _result(
                {
                    "status": "conflict",
                    "message": "引文中出现 left < right 或 right = len(nums) 等写法，更接近左闭右开（half_open），"
                    "请核对视频中的区间写法。",
                }
            )
        if variant == "half_open" and closed and not half:
            return _result(
                {
                    "status": "conflict",
                    "message": "引文中出现 right = len(nums) - 1 或 left <= right 等写法，更接近闭区间（closed），"
                    "请核对视频中的区间写法。",
                }
            )
    if not user_input and not cited.strip():
        return _result({"status": "needs_input", "question": "请提供可读的案例或代码画面。"})
    if not user_input and not concept_only:
        variant_ok = (
            bool(re.search(r"\bused\b|使用标记|访问标记", cited, re.I))
            if algorithm == "permutations"
            else not (half and closed) and (
                sum(bool(p.search(cited)) for p in (_HALF_ONLY if variant == "half_open" else _CLOSED_ONLY)) >= 2
                or ("左闭右开" if variant == "half_open" else "闭区间") in cited
            )
        )
        if not variant_ok:
            return _result({"status": "conflict", "message": "当前资料无法唯一确认算法写法，请补读代码画面。"})
    missing: list[str] = []
    if not user_input and cited:
        for value in list(nums) + ([target] if target is not None else []):
            if not _has_int(cited, value):
                missing.append(str(value))
    if missing:
        return _result(
            {
                "status": "needs_input",
                "missing": sorted(set(missing), key=missing.index),
                "question": "引用的画面或字幕里核对不到这些数值："
                + "、".join(sorted(set(missing), key=missing.index))
                + "。能补一下数组或目标值吗？",
            }
        )
    if user_input:
        question = ctx.question or ""
        problem = _check_example(question, nums, target, algorithm)
        if problem and not (concept_only and re.search(r"自拟|自选|举个例子|举例|随便|标准示例", question)):
            return _result({"status": "needs_input", "question": problem})
    else:
        problem = _check_example(cited, nums, target, algorithm)
        if problem:
            return _result({"status": "needs_input", "question": problem})
    try:
        validated = runner.validate_input(payload)
    except DemoInputError as exc:
        raise ValueError(str(exc)) from None
    if user_input and clean_ids:
        input_source = "mixed"
    elif user_input:
        input_source = "user"
    else:
        input_source = "video"
    field_sources = {"input": input_source, "variant": "video" if clean_ids and not (concept_only or user_input) else "template"}
    candidate_id = f"C{len(ctx.learning_candidates) + 1}"
    sources = []
    for item in clean_ids:
        cue = seen[item]
        ref = ctx.refs.get(item, {})
        sources.append(
            {
                "id": item,
                "segment_id": ref.get("segment_id"),
                "type": ref.get("type"),
                "start_ms": round(cue.start * 1000),
                "end_ms": round(cue.end * 1000),
                "excerpt": cue.text[:140],
            }
        )
    candidate = {
        "id": candidate_id,
        "algorithm": algorithm,
        "variant": variant,
        "language": language or "python",
        "input": validated,
        "source_ids": clean_ids,
        "sources": sources,
        "field_sources": field_sources,
        "concept_only": bool(concept_only),
        "video_id": str(row.id) if row else None,
        "task_id": str(row.task_id) if row else None,
    }
    ctx.learning_candidates[candidate_id] = candidate
    return _result(
        {
            "status": "verified",
            "candidate_id": candidate_id,
            "algorithm": algorithm,
            "variant": variant,
            "input": validated,
            "source_ids": clean_ids,
            "field_sources": field_sources,
            "concept_only": bool(concept_only),
            "note": "候选已核验，可调用 create_visualization(candidate_id=...) 生成演示。",
        }
    )


def build_draft(ctx, candidate_id: str) -> dict[str, Any]:
    """按已核验候选生成后端演示草稿（不写数据库，由消息事务统一持久化）。"""
    from uuid import uuid4

    candidate = ctx.learning_candidates.get(candidate_id)
    if candidate is None:
        raise ValueError("候选案例不存在或已失效，请先调用 extract_example 核验输入")
    algorithm, variant = candidate["algorithm"], candidate["variant"]
    spec = REGISTRY.get((algorithm, variant))
    if spec is None:
        raise ValueError("暂不支持该算法变体")
    if candidate["video_id"]:
        row = ctx.select()
        if (str(row.id), str(row.task_id)) != (candidate["video_id"], candidate["task_id"]):
            raise ValueError("视频任务已变化，请重新取证")
    try:
        trace = run_demo(algorithm, variant, candidate["input"])
    except (DemoInputError, DemoLimitError) as exc:
        raise ValueError(str(exc)) from None
    result = trace.model_dump(mode="json")
    if candidate["concept_only"]:
        label = "等价示例 · 未逐行还原原片"
    elif candidate["field_sources"].get("input") in ("user", "mixed"):
        label = "自定义案例 · 模板演示"
    else:
        label = "原片案例 · 模板演示"
    source_refs = [
        {
            "type": "video_segment",
            "video_id": candidate.get("video_id"),
            "segment_id": item.get("segment_id"),
            "task_id": candidate.get("task_id"),
            "source_type": item.get("type"),
            "start_ms": item.get("start_ms"),
            "end_ms": item.get("end_ms"),
        }
        for item in candidate["sources"]
    ]
    if algorithm == "permutations":
        result_summary = {"type": "permutations", "count": len(result["result"])}
    else:
        result_summary = {"type": "index", "value": result["result"]}
    ctx.output_keys.update(candidate["source_ids"])
    draft = {
        "type": "visualization",
        "slot": "demo",
        "id": str(uuid4()),
        "title": spec.title,
        "source_label": label,
        "source_refs": source_refs,
        "trace": result,
        "video_id": candidate.get("video_id"),
        "task_id": candidate.get("task_id"),
        "example": {
            "algorithm": algorithm,
            "variant": variant,
            "language": candidate["language"],
            "input_data": {"input": candidate["input"]},
            "code": result["code"]["text"],
            "code_status": "template",
            "field_sources": candidate["field_sources"],
            "video_id": candidate.get("video_id"),
            "task_id": candidate.get("task_id"),
        },
    }
    summary = {
        "status": "created",
        "title": spec.title,
        "source_label": label,
        "algorithm": algorithm,
        "variant": variant,
        "input": candidate["input"],
        "total_steps": result["total_steps"],
        "result": result_summary,
    }
    return {"draft": draft, "summary": summary}
