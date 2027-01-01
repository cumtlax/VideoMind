"""按计划执行子题。仅并行明确独立的读取，依序合并焦点、预算和续答需求。"""

import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import copy

from openai import OpenAIError

from videomind.context.session import ToolContext
from videomind.core.assembly import ClipResult, combine_items, combine_videos
from videomind.core.executor import EVIDENCE_TOOLS, READ_TOOLS
from videomind.core.planner import initial_read, prepare_items
from videomind.core.tools import FrameMemo
from videomind.runtime.model import MeteredModel, supports_fast
from videomind.runtime.resources import turn_cache
from videomind.runtime.telemetry import item_scope, report
from videomind.storage.database import DatabaseError
from videomind.utils import english
from videomind.workflow.coverage import AwaitVideo


class BatchRunner:
    def __init__(self, agent, factory, prefix, items, history, memory, comparison):
        self.parent = agent.context
        self.model = agent.model
        self.trace = agent.trace
        self.max_steps = agent.max_steps
        self.tool_log = agent.tool_log
        self.evidence = agent.evidence
        self.factory = factory
        self.prefix = prefix
        self.items = items
        # 规划后只给单片问题，避免上个视频的数字通过共享历史进入本片。
        self.history = () if comparison else history
        self.memory = None if comparison else memory
        self.comparison = comparison
        self.numbers = tuple(comparison or ())
        self.videos = self.parent.videos()
        self.plan = prepare_items(self.model, self.parent, prefix, items, comparison)
        self.shared = turn_cache(self._lookup)
        self.compact = bool(comparison and not self.parent.compare_sources and not english(self.parent.question)
                            and not re.search(r"画面|截图|图中|屏幕上|可见|表格里|逐帧|字幕原文|\d+:\d+",self.parent.question))
        self.frames = FrameMemo(spatial=agent.limits.spatial)
        self.focus = self.parent.current_video_id
        self.wait = None
        self.results = []

    def _lookup(self, conversation, task, start, end, kind, query, whole=False):
        return self.parent.lookup(conversation, task, start, end, kind, query, whole=whole)

    def _target(self, i):
        return self.plan[i].target(self.parent, self.videos)

    def _child(self, i, current, supplement):
        parent = self.parent
        spec = self.plan[i]
        options = spec.options
        row = self._target(i)
        text = supplement or spec.question
        if supplement and self.comparison:
            text += " 只保留能直接核实的要点，每项单独引用；缺乏依据的部分明确说明。"
        allowance = min(1, parent.batch_frames) if supplement else spec.frames
        hint = spec.instructions(parent, row, self.comparison, allowance)
        if spec.options.get("shared_query"):
            hint += "同一事件合并取证。逐项回答数量、原因或后续等实际问题，不重复同一结论。每个事实单独引用。"
        compact = self.compact and not supplement
        if self.comparison and parent.compare_sources:
            hint += "按本片时间顺序提取开场、主体、结尾各阶段要点，最多六条。只写有依据的部分，避免附加解释。"
        if row:
            current = row.id
        else:
            named = [r.id for r in self.videos if r.title and r.title.casefold() in text.casefold()]
            if len(named) == 1:
                current = named[0]
        child = ToolContext(
            parent.conversation_id,
            current,
            vision=parent.vision,
            output_dir=parent.output_dir,
            frames_left=allowance,
            subtask=True,
            pinned={str(row.id): str(row.task_id)} if row else parent.pinned,
            limits=parent.limits,
            task_ids=parent.task_ids.copy(),
            resume_hint=hint,
            cached_search=self.shared,
            review_cache=parent.review_cache,
            compare_sources=bool(compact or (self.comparison and parent.compare_sources and not supplement)),
            comparison_request=parent.question if compact else "",
            parent_request=parent.request,
            rewrite=parent.rewrite,
            frame_memo=self.frames,
        )
        child.videos = parent.videos
        child.dimensions = parent.dimensions
        model = self.model
        local = self.memory
        if row and isinstance(model, MeteredModel):
            model = MeteredModel(model.model, model.usage, model.context)
            # 每个子题共享同一计数器，在锁内保护最终归纳与独立复核的调用名额。
            if self.comparison:
                model.reserve = 2
            # 规划器明确标记为自包含的题目不反复注入整轮历史。追问和串行分支仍走原有记忆。
            if options.get("standalone") is True:
                local = None
            elif self.memory:
                local = copy(self.memory)
                local.model = model
                local.visible = set()
                local.auto_attempted = True
        agent = self.factory(model, child, max_steps=self.max_steps, trace=self.trace)
        agent.facts_only = bool(self.comparison)
        agent.show_times = options.get("times") is True
        if row:
            agent.scoped = True
            if row.status == "READY" and not parent.limits:
                opts = dict(options, query=text[:160]) if self.comparison else options
                agent.prefetch = initial_read(opts, self.items[i], vision=child.vision and allowance > 0)
            if isinstance(model, MeteredModel) and agent.prefetch:
                # 快速模式用于直接取证。复杂画面定位和跨片综合仍保留默认推理。
                direct = agent.prefetch["name"] == "get_frames" or options.get("visual") is False
                model.fast = direct and supports_fast(model.model)
            allowed = READ_TOOLS if supplement and not allowance else EVIDENCE_TOOLS
            agent.tools = [t for t in agent.tools if t.name in allowed]
            agent.by_name = {t.name: t for t in agent.tools}
        if not self.comparison:
            agent.prior_items = " ".join(self.items[:i])[-300:]

        return agent, text, local

    def _run(self, i, current, supplement=None):
        agent, text, local = self._child(i, current, supplement)
        pending = None
        with item_scope(self.plan[i].number):
            report("subtask", batch=i + 1, total=len(self.items))
            try:
                answer = agent.ask(text, self.history, memory=local)
            except AwaitVideo as exc:
                pending = exc
                agent.context.touched.add(exc.row.id)
                answer = ""
            except DatabaseError:
                raise
            except (ValueError, OpenAIError, OSError):
                answer = "Unable to verify this item." if english(text) else "这一项暂时无法核实。"
        return agent, answer, pending

    def _merge(self, result):
        parent = self.parent
        agent, answer, pending = result
        child = agent.context
        self.wait = self.wait or pending
        for key, task in child.task_ids.items():
            if parent.task_ids.setdefault(key, task) != task:
                raise ValueError("视频任务已变化，请重试")
        for key, needs in child.needs.items():
            dest = parent.needs.setdefault(key, [])
            dest.extend(n for n in needs if n not in dest)
        parent.touched.update(child.touched)
        parent.batch_frames -= self.plan[len(self.results)].frames - child.frames_left
        self.tool_log.extend(agent.tool_log)
        if len(child.touched) == 1:
            self.focus = next(iter(child.touched))
        elif child.current_video_id:
            self.focus = child.current_video_id
        if self.comparison:
            n = self.numbers[len(self.results)]
            self.results.append(ClipResult.collect(self.videos[n-1],agent,answer))
        else:
            self.results.append((agent,answer))

    def _supplement(self, i, current, question):
        result = self._run(i, current, question)
        agent = result[0]
        self.parent.batch_frames -= min(1, self.parent.batch_frames) - agent.context.frames_left
        self.tool_log.extend(agent.tool_log)
        return result

    def execute(self):
        if len(self.plan) == 1 and self.plan[0].options.get("shared_query"):
            agent, answer, pending = self._run(0, self.focus)
            self._merge((agent, answer, pending))
            if pending:
                raise pending
            self.evidence.extend(agent.evidence)
            return answer
        i = 0
        with ThreadPoolExecutor(max_workers=3) as pool:
            while i < len(self.items):
                if not self._target(i):
                    self._merge(self._run(i, self.focus))
                    i += 1
                    continue
                if isinstance(self.model, MeteredModel):
                    _ = self.model.model
                futures = deque()
                while i < len(self.items) and self._target(i):
                    futures.append(pool.submit(copy_context().run, self._run, i, self.focus))
                    i += 1
                while futures:
                    self._merge(futures.popleft().result())
        if self.wait:
            raise self.wait

        if self.comparison:
            answer = combine_videos(
                self.model,
                self.parent,
                self.videos,
                self.comparison,
                self.results,
                self._supplement,
                self.evidence,
            )
            # 补查和综合期间任务可能被替换。旧证据不可写入新任务的历史。
            latest = {row.id: row.task_id for row in self.parent.videos()}
            if any(latest.get(self.videos[n-1].id) != self.videos[n-1].task_id for n in self.comparison):
                self.evidence.clear()
                self.parent.comparison_notes.clear()
                raise ValueError("比较期间视频任务已变化，请重新提问。")
            return answer
        text = combine_items(
            self.model,
            self.parent.question,
            self.prefix,
            self.items,
            self.plan[0].number,
            self.results,
            self.evidence,
        )
        for agent, _ in self.results:
            self.parent.visualizations.extend(agent.context.visualizations)
        return text
