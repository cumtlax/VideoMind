"""按计划执行子题。仅并行明确独立的读取，依序合并焦点、预算和续答需求。"""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import copy
from functools import lru_cache

from openai import OpenAIError

from videomind.context.session import ToolContext
from videomind.core.assembly import combine_items, combine_videos
from videomind.core.executor import EVIDENCE_TOOLS, READ_TOOLS
from videomind.core.planner import initial_read, prepare_items
from videomind.core.runtime import MeteredModel, supports_fast
from videomind.core.telemetry import item_scope, report
from videomind.core.tools import FrameMemo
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
        self.history = history
        self.memory = memory
        self.comparison = comparison
        self.videos = self.parent.videos()
        self.plan = prepare_items(self.model, self.parent, prefix, items, comparison)
        self.shared = lru_cache(maxsize=24)(self.parent.lookup)
        self.frames = FrameMemo()
        self.focus = self.parent.current_video_id
        self.wait = None
        self.results = []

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
        allowance = 0 if supplement else spec.frames
        hint = spec.instructions(parent, row, self.comparison, allowance)
        if spec.options.get("shared_query"):
            hint += "同一事件合并取证。逐项回答数量、原因或后续等实际问题，不重复同一结论。每个事实单独引用。"
        if self.comparison:
            hint += "只陈述本片明示事实，不做跨片推论、推荐或比较。"
            if parent.compare_sources:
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
            compare_sources=bool(self.comparison) and self.parent.compare_sources and not supplement,
            rewrite=parent.rewrite,
            frame_memo=self.frames,
        )
        child.videos = parent.videos
        model = self.model
        local = self.memory
        if row and isinstance(model, MeteredModel):
            model = MeteredModel(model.model, model.usage, model.context)
            # 规划器明确标记为自包含的题目不反复注入整轮历史。追问和串行分支仍走原有记忆。
            if options.get("standalone") is True:
                local = None
            elif self.memory:
                local = copy(self.memory)
                local.model = model
                local.visible = set()
                local.auto_attempted = True
        agent = self.factory(model, child, max_steps=self.max_steps, trace=self.trace)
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
            allowed = READ_TOOLS if supplement else EVIDENCE_TOOLS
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
        parent.files.extend(child.files)
        parent.batch_frames -= self.plan[len(self.results)].frames - child.frames_left
        self.tool_log.extend(agent.tool_log)
        if len(child.touched) == 1:
            self.focus = next(iter(child.touched))
        elif child.current_video_id:
            self.focus = child.current_video_id
        self.results.append((agent, answer))

    def _supplement(self, i, current, question):
        result = self._run(i, current, question)
        self.tool_log.extend(result[0].tool_log)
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
                futures = []
                while i < len(self.items) and self._target(i):
                    futures.append(pool.submit(copy_context().run, self._run, i, self.focus))
                    i += 1
                for job in futures:
                    self._merge(job.result())
        if self.wait:
            raise self.wait

        if self.comparison:
            return combine_videos(
                self.model,
                self.parent,
                self.videos,
                self.comparison,
                self.results,
                self._supplement,
                self.evidence,
            )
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
