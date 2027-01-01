"""按原顺序整合已核实的结果，不从其他子题借用证据。"""

import json
import re
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage
from openai import OpenAIError

from videomind.core import prompts
from videomind.core.claims import quantities, values
from videomind.core.constraints import limits_for, table_only_request
from videomind.core.facts import measurements as _measurements
from videomind.core.facts import requested_units
from videomind.core.planner import explicit_targets, indexed_facts, missing_facts
from videomind.runtime.model import MeteredModel, invoke_at
from videomind.runtime.telemetry import item_scope, report
from videomind.utils import english, parse


def integrate_answers(answers, first, count, en=False, uncertain=()):
    """按题号装配已核验正文，缺项显式标注，不让二次生成引入额外事实。"""
    slots = {}
    for number, text in answers:
        if not first <= number < first + count:
            raise ValueError("回答编号超出范围")
        text = text.strip()
        if text:
            slots.setdefault(number, set()).add(text)
    lines = []
    for number in range(first, first + count):
        choices = slots.get(number, set())
        if number in uncertain:
            text = "Could not reconcile this answer." if en else "这一项未通过一致性检查，暂时无法确认。"
        elif len(choices) == 1:
            text = next(iter(choices))
        elif not choices:
            text = "Insufficient evidence." if en else "这一项暂无可核实的答案。"
        else:
            text = "Conflicting results." if en else "这一项的结果不一致，暂时无法确认。"
        lines.append(f"{number}. {text}")
    return "\n".join(lines)


def review_items(model, prefix, items, answers, cache=None):
    """每批只审查遗漏和相互矛盾。失败时保留已独立验证的结果。"""
    flagged = set()
    prompt = SystemMessage(content=prompts.CONSISTENCY)
    for start in range(0, len(answers), 8):
        if isinstance(model, MeteredModel) and not model.remaining:
            break
        batch = answers[start : start + 8]
        rows = [
            {"id": n, "question": items[start + i], "answer": text} for i, (n, text) in enumerate(batch)
        ]
        payload = json.dumps({"instruction": prefix, "pairs": rows}, ensure_ascii=False)
        if len(payload) > 12000:
            continue
        if cache is not None and payload in cache:
            flagged.update(cache[payload])
            continue
        report("verify")
        try:
            result = parse(
                invoke_at(model, "consistency", [prompt, HumanMessage(content=payload)]).content
            )
        except (ValueError, OpenAIError, OSError):
            continue
        ids = result.get("issues")
        if isinstance(ids, list) and all(type(n) is int and n in dict(batch) for n in ids):
            flagged.update(ids)
            if cache is not None:
                cache[payload] = tuple(ids)
    return flagged


_OBJECT = re.compile(r"《([^》\n]+)》")
_ADVICE = re.compile(r"建议|推荐|选择|优先|更适合|取决于|怎么选|首选|取舍")


def _attributed(answer, excerpts):
    """同句延续片号与明确对象，值和单位必须出自该对象所在的事实行。"""
    for sentence in re.split(r"[。；;\n]|(?<!\d)\.\s+", answer):
        scope, objects = (), set()
        for clause in re.split(r"，|,(?!\d)", sentence):
            named = explicit_targets(clause)
            if set(named) - excerpts.keys():
                return False
            if named:
                scope, objects = named, set()
            current = set(_OBJECT.findall(clause))
            if current:
                objects = current
            rows = [line for n in (scope or excerpts) for line in excerpts[n].splitlines()
                    if not objects or any(obj in line for obj in objects)]
            if len(named) > 1:
                clause = re.sub(r"(?:视频|\bvideos?)\s*#?\d+(?:\s*(?:和|与|、|及|and|&)\s*\d+)+",
                                "", clause, flags=re.IGNORECASE)
            # 多片/多对象带指标的混合断言要求拆句，避免把集合里出现的数值任意分配。
            if (len(scope) > 1 or len(objects) > 1) and (_measurements(clause) or values(clause)):
                if not all(_measurements(clause) <= _measurements(excerpts[n])
                           and values(clause) <= values(excerpts[n]) for n in scope):
                    return False
                if len(objects) > 1 and not all(
                    any(obj in line and _measurements(clause) <= _measurements(line)
                        and values(clause) <= values(line) for line in rows) for obj in objects
                ):
                    return False
            # 编号已经校验过归属，不是测量值。
            if named:
                clause = re.sub(r"(?:视频|\bvideos?)\s*#?\d+(?![\d.:])|第\d+[段部](?:视频)?", "",
                                clause, flags=re.IGNORECASE)
            quotes = "\n".join(rows)
            if (quantities(clause) - quantities(quotes) or values(clause) - values(quotes)
                    or _measurements(clause) - _measurements(quotes)):
                return False
    return True


def _grounded_comparison(answer, basis, facts, indexed=None):
    if not isinstance(basis, dict) or set(basis) != {str(n) for n in facts}:
        return False
    excerpts = {}
    for n, rows in (indexed or indexed_facts(facts)).items():
        ref = basis[str(n)]
        if isinstance(ref, str) and ref.strip() and ref in facts[n]:
            excerpts[n] = ref
        elif (isinstance(ref, list) and ref and all(type(i) is int and i in rows for i in ref)
              and len(set(ref)) == len(ref)):
            excerpts[n] = "\n".join(rows[i] for i in ref)
        else:
            return False
    return _attributed(answer, excerpts)


_UNCERTAIN = re.compile(
    r"未(?:能|查到|检出|核实|提及|说明|提供|见|测)|无法|不确定|没有提|不能确认|unverified|not found", re.IGNORECASE
)


def evidence_conclusion(question, facts, dimensions):
    """核验失败只复用已通过的原句。没有匹配不能推断整片未提。"""
    if english(question):
        return ""
    rows = [(n, line) for n, text in facts.items() for line in text.splitlines()
            if line.strip() and not _UNCERTAIN.search(line)]
    targets = explicit_targets(question)
    if len(targets) == 1:
        # 要求数值和单位整体出现；不把播放时间或视频编号当作检索锚点。
        def compact(text):
            return re.sub(r"\s+", "", text.casefold())
        anchors = _measurements(question)
        if anchors:
            names = re.findall(r"《([^》]+)》|[“「]([^”」]+)[”」]",question)
            names = [compact(next(filter(None,parts))) for parts in names]
            names.extend(re.findall(r"(?<![a-z0-9])[a-z]+[a-z-]*\d+[a-z0-9-]*", question.casefold()))
            matches = [(n,line) for n,line in rows if anchors <= _measurements(line)
                       and all(name in compact(line) for name in names)]
            if matches and all(n != targets[0] for n, _ in matches):
                n, line = matches[0]
                return (f"数值线索：视频 {n} 出现了相同数值。视频 {targets[0]} 尚未核实该说法，"
                        f"仅凭数值不能认定对象相同。\n视频 {n} · {line}")
    if rows and _ADVICE.search(question) and dimensions:
        priority = dimensions[0]
        supporting = [f"视频 {n} · {line}" for n,line in rows if priority in line]
        return (f"建议（推断）：先核对同等条件下的{priority}表现，"
                + (f"满足要求后再比较{dimensions[1]}。" if len(dimensions)>1 else "先不做绝对排名。")
                + ("\n首要依据：" + supporting[0] if supporting else "现有信息不足以据此选出最优项。"))
    if dimensions and len({n for n,_ in rows}) >= 2 and not re.search("都说|都提|是否都|是不是都", question):
        for label in dimensions:
            matched = {}
            for n,line in rows:
                if label in line:
                    matched.setdefault(n, line)
            if len(matched) >= 2:
                return f"按{label}对照（仅列已核实内容）：" + "\n".join(
                    f"视频 {n} · {line}" for n,line in matched.items())
    if len({n for n, _ in rows}) >= 2 and not re.search("都说|都提|是否都|是不是都", question):
        # 只复用同一指标、同一单位的原句，不从数值相等推出产品相同。
        for unit in sorted(requested_units(question)):
            by_video = {}
            for n,line in rows:
                if any(u == unit for _,u in _measurements(line)):
                    by_video.setdefault(n,line)
            if len(by_video) >= 2:
                return "可核实的数值对照（各片条件见原句）：\n" + "\n".join(
                    f"视频 {n} · {line}" for n,line in by_video.items())
    if rows and re.search("都说|都提|是否都|是不是都", question):
        return "根据上述逐片结果，暂不能确认所有视频都支持这一说法。"
    return ""


def _fallback(en):
    return ("Only the per-video evidence was verified. No reliable combined conclusion."
            if en else "已列出逐片核实结果，综合结论未通过核验。")


def synthesize(model, question, facts, *, draft=None, excluded=(), dimensions=()):
    """复用缺口检查中的草稿。归纳必须通过片号、指标归属和独立语义核验。"""
    en = english(question)
    if len(facts) < 2:
        return "Insufficient sources to compare." if en else "可核实的视频不足两段，暂时无法比较。"
    indexed = indexed_facts(facts)
    payload = {"question": question, "verified": indexed, "excluded": list(excluded),
               "priorities": list(dimensions), "unconfirmed_labels": coverage_gaps(dimensions, facts)}
    source = HumanMessage(content=json.dumps(payload, ensure_ascii=False, separators=(",",":")))

    def candidate(raw):
        if not isinstance(raw, dict) or not isinstance(raw.get("analysis"),str):
            return None
        text = raw["analysis"].strip()
        basis = raw.get("basis")
        if basis is None and _ADVICE.search(text) and not re.search(r"\d", text):
            basis = {str(n):list(rows) for n,rows in indexed.items()}
        if text and _grounded_comparison(text, basis, facts, indexed):
            return {"analysis":text,"basis":basis}
        return None

    metered = isinstance(model, MeteredModel)
    proposal = candidate(draft)
    previous = None
    try:
        for attempt in range(2):
            if metered and model.remaining < (1 if proposal else 2):
                break
            if not proposal:
                report("respond")
                rules = prompts.SYNTHESIS + (prompts.RETRY_SYNTHESIS if attempt else "")
                raw = invoke_at(model, "synthesis", [SystemMessage(content=rules), source])
                try:
                    proposal = candidate(parse(raw.content))
                except ValueError:
                    proposal = None
            if proposal:
                if proposal == previous or (metered and not model.remaining):
                    break
                report("verify")
                reply = invoke_at(model, "synthesis_review", [
                    SystemMessage(content=prompts.CHECK_SYNTHESIS), source,
                    HumanMessage(content=json.dumps(proposal, ensure_ascii=False,separators=(",",":"))),
                ])
                check = parse(reply.content)
                if set(check) == {"supported"} and check["supported"] is True:
                    return ("Synthesis\n" if en else "综合分析（归纳）\n") + proposal["analysis"]
                previous = proposal
            if not metered:
                break
            proposal = None
    except (ValueError, OpenAIError, OSError):
        pass
    return evidence_conclusion(question, facts, dimensions) or _fallback(en)


def render_outputs(ctx, question):
    extras = []
    for item in ctx.visualizations:
        label = "Illustrative example" if english(question) else "动态示例"
        title = " ".join(item["title"].split())
        extras.append(f"{label} · {title}")
    if ctx.summary_slots:
        lines = []
        en = english(question)
        for i, row in enumerate(ctx.videos(), 1):
            if row.id not in ctx.summary_slots:
                continue
            body = ctx.summary_slots[row.id] or ("Summary unavailable." if en else "暂时无法概括。")
            label = f"Video {i}" if en else f"视频 {i}"
            title = " ".join(row.title.split())
            heading = f"{label} · {title[:36]}{'…' if len(title) > 36 else ''}"
            lines.append(f"## {heading}\n\n{body}" if "\n\n" in body else f"{heading}\n{body}")
        if lines:
            return "\n\n".join([*lines, *extras])
    return (
        "\n".join([*ctx.summaries, *extras])
        or ctx.notice
        or (
            "Unable to verify this item."
            if english(question)
            else "现有资料未能核实这一项。"
            if ctx.subtask
            else "本轮未取得可核实的回答，请缩小问题范围。"
        )
    )


def _compatible(model, question, first, extra):
    """补查只能添加不冲突的事实，不能借补查静默覆盖原有结果。"""
    try:
        raw = invoke_at(model, "consistency", [
            SystemMessage(content=prompts.CHECK_SUPPLEMENT),
            HumanMessage(content=json.dumps({"question": question, "first": first, "extra": extra},
                                            ensure_ascii=False)),
        ])
        decision = parse(raw.content)
        if set(decision) == {"compatible"} and type(decision["compatible"]) is bool:
            return decision["compatible"]
    except (OpenAIError, ValueError, OSError):
        pass
    return None


def _comparison_table(titles, bodies, question, en, requested=(), *, cells=None):
    """只按原题中出现的明确标签对齐。未分类的原句单列，缺失项不填推测。"""
    def cell(text):
        return " ".join(text.split()).replace("\\", "\\\\").replace("|", "\\|")

    label = "Video" if en else "视频"
    groups = {key: {} for key in requested}
    for n, body in bodies.items():
        verified = (cells or {}).get(n, {})
        for key, value in verified.items():
            if key in groups:
                groups[key][n] = [value]
        for line in body.splitlines():
            line = line.strip()
            if not line or any(k in groups and value == line for k,value in verified.items()):
                continue
            if requested and line in {"本片所问内容暂未核实。","Insufficient evidence."}:
                continue
            key = ""
            match = re.match(r"^(?:（部分核实）\s*)?([^，。:：|]{2,16}?)(?:方面[，,:：]|[:：])", line)
            if match and match[1].strip() in question:
                key = match[1].strip()
            groups.setdefault(key, {}).setdefault(n, []).append(line)

    for longer in list(groups):
        shorter = next((key for key in groups if key and longer == key + "表现"), None)
        if shorter:
            for n, lines_for_video in groups.pop(longer).items():
                groups[shorter].setdefault(n, []).extend(lines_for_video)
    dimensions = sorted(filter(None, groups), key=lambda k: question.index(k) if k in question else len(question))
    if "" in groups:
        dimensions.append("")
    other = ("Other" if en else "其他") if len(dimensions) > 1 else ("Findings" if en else "分片结果")
    missing = "Unverified" if en else "未核实"
    header = [label, *(cell(k) if k else other for k in dimensions)]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for n, title in titles.items():
        fields = [cell(" ".join(groups[k].get(n, [missing]))) for k in dimensions]
        lines.append("| " + " | ".join([f"{label} {n} · {cell(title)}", *fields]) + " |")
    return "\n".join(lines)


def coverage_gaps(dimensions, facts):
    """仅将明确命中的有效事实算作覆盖，未命中用于补查，不能断言原片没有。"""
    missing = {}
    for n, text in facts.items():
        lines = [line for line in text.splitlines()
                 if not _UNCERTAIN.search(line)]
        absent = [key for key in dimensions if not any(key.casefold() in line.casefold() for line in lines)]
        if absent:
            missing[n] = absent
    return missing


@dataclass
class ClipResult:
    """单片只保留已通过来源检查的结论、表格字段和证据。"""
    body: str = ""
    refs: dict = field(default_factory=dict)
    cells: dict = field(default_factory=dict)
    coverage: dict | None = None
    conflict: bool = False

    @classmethod
    def collect(cls, row, agent, answer):
        """退出子任务前只保留验证所需结果，避免将模型、历史、原始转写传入合并层。"""
        clip = cls()
        context = getattr(agent,"context",None)
        if getattr(agent, "compact_comparison", False) is True:
            states = getattr(context, "field_status", None)
            clip.coverage = dict(states) if isinstance(states, dict) else {}
        refs = agent.evidence
        if not answer.strip() or not refs or any(
            r.get("video_id") != str(row.id) or r.get("task_id") != str(row.task_id) for r in refs
        ):
            return clip
        clip.body = "\n".join(dict.fromkeys(line.strip() for line in answer.splitlines() if line.strip()))
        cells = getattr(context,"verified_cells",None)
        if isinstance(cells,dict):
            clip.cells = {k:v for k,v in cells.items() if v in clip.body.splitlines()}
        for ref in refs:
            key = tuple(ref.get(k) for k in ("video_id","task_id","segment_id","type","start_ms","end_ms"))
            clip.refs.setdefault(key,ref)
        return clip

    def validate_scope(self, row):
        if self.body and (not self.refs or any(
            ref["video_id"] != str(row.id) or ref["task_id"] != str(row.task_id)
            for ref in self.refs.values()
        )):
            raise ValueError("视频与证据来源不一致，请重新取证")

    def supplement(self, model, query, other):
        answer = other.body
        lines = dict.fromkeys(line.strip() for line in answer.splitlines() if line.strip())
        if self.body:
            known = set(self.body.splitlines())
            lines = {line:None for line in lines if line not in known and not _NO_RESULT.search(line)}
            if not lines:
                return
            compatible = _compatible(model, query, self.body, "\n".join(lines))
            if compatible is not True:
                if compatible is False:
                    self.conflict = True
                    self.body = ""
                    self.refs.clear()
                    self.cells.clear()
                return
        self.body = "\n".join(filter(None,(self.body,*lines)))
        self.refs.update(other.refs)
        self.cells.update({k:v for k,v in other.cells.items() if v in lines})


_NO_RESULT = re.compile(r"未(?:能|查到|检出|核实)|无法(?:核实|确认)|未取得|not (?:found|verified)|could not verify",re.IGNORECASE)


def _supplements(model, parent, comparison, titles, facts, compact, table_only):
    """只为有新线索的字段补查。全片已读的片段不再走通用缺口规划。"""
    pending_titles = {n:title for n,title in titles.items() if n not in compact}
    ordinary = {n:body for n,body in facts.items() if n in pending_titles}
    missing = coverage_gaps(parent.dimensions, ordinary)
    draft, gaps = {}, {}
    covered = parent.dimensions and not missing and len(ordinary)==len(pending_titles)
    if pending_titles and not (table_only and covered):
        # 只有全部参与比较的资料都送达时才能复用归纳草稿。
        gaps = missing_facts(model, parent.question, pending_titles, ordinary,
                             draft=None if table_only or compact else draft)
    for n, statuses in compact.items():
        pending = [key for key,status in statuses.items() if status=="visual_pending"]
        if pending:
            gaps[n] = "、".join(pending) + "。仅核对这些字段的画面文字或抽帧依据。"
    for n, labels in missing.items():
        gaps[n] = "、".join(labels) + "。只补充本片可核实的依据。" + gaps.get(n,"")
    if isinstance(model, MeteredModel):
        for n in pending_titles.keys() - ordinary.keys():
            gaps.setdefault(n,comparison[n])
    return gaps, draft


def combine_videos(model, parent, videos, comparison, results, supplement, evidence):
    limits = limits_for(parent, parent.question)
    as_table = limits.table or bool(re.search(r"\btable\b",parent.question,re.IGNORECASE))
    table_only = as_table and table_only_request(parent.question)
    titles = {n: videos[n-1].title for n in comparison}
    clips = {}
    for n,result in zip(comparison, results, strict=True):
        row = videos[n-1]
        clip = result if isinstance(result,ClipResult) else ClipResult.collect(row,*result)
        clip.validate_scope(row)
        clips[n] = clip
    compact = {n:c.coverage for n,c in clips.items() if c.coverage is not None}

    facts = {n:c.body for n,c in clips.items() if c.body}
    gaps,draft = _supplements(model,parent,comparison,titles,facts,compact,table_only)
    todo = [(i,n) for i,n in enumerate(comparison) if n in gaps]
    for i,n in sorted(todo,key=lambda pair:pair[1] in facts):
        row = videos[n-1]
        reserve = 2 if len(facts)>=2 and not table_only else 0
        if row.status!="READY" or (isinstance(model,MeteredModel) and model.remaining<5+reserve):
            continue
        agent,answer,pending = supplement(i,row.id,gaps[n])
        if not pending:
            clips[n].supplement(model,comparison[n],ClipResult.collect(row,agent,answer))

    en = english(parent.question)
    bodies = {}
    for n,clip in clips.items():
        row = videos[n-1]
        parent.touched.add(row.id)
        if clip.body:
            evidence.extend(dict(r,item=n) for r in clip.refs.values())
            parent.comparison_notes[str(row.id)] = {"task":str(row.task_id),"answer":clip.body[:1600]}
            bodies[n] = clip.body
        elif clip.conflict:
            bodies[n] = "Could not reconcile the evidence." if en else "两次取证未能确认一致，暂不采用这部分结论。"
        else:
            bodies[n] = "Insufficient evidence." if en else "本片所问内容暂未核实。"
    verified = {n:c.body for n,c in clips.items() if c.body}
    label = "Video" if en else "视频"
    if as_table:
        lines = [_comparison_table(titles,bodies,parent.question,en,parent.dimensions,
                                   cells={n:c.cells for n,c in clips.items()})]
        if table_only:
            return lines[0]
    else:
        lines = [f"{label} {n} · {titles[n]}\n{body}" for n,body in bodies.items()]
    conclusion = _conclusion(model, parent, titles, verified, draft if facts==verified else None, as_table)
    return "\n\n".join([*lines,*conclusion])


def _conclusion(model, parent, titles, facts, draft, as_table):
    en = english(parent.question)
    label = "Video" if en else "视频"
    lines = []
    if len(facts) >= 2:
        excluded = [n for n in titles if n not in facts]
        if excluded:
            ids = ", ".join(f"{label} {n}" for n in titles if n in facts)
            lines.append(f"Comparison limited to {ids}." if en else f"仅比较已核实的 {ids}，其余视频不参与推断。")
        conclusion = synthesize(
                                model, parent.question, facts, draft=None if excluded else draft,
                                excluded=excluded, dimensions=parent.dimensions)
        if not (as_table and (conclusion.strip()==_fallback(en) or re.search(r"(?m)^\s*\|.+\|",conclusion))):
            lines.append(conclusion)
        if parent.dimensions and not as_table:
            unresolved = coverage_gaps(parent.dimensions, facts)
            if unresolved:
                details = "；".join(f"{label} {n} · {', '.join(keys)}" for n, keys in unresolved.items())
                lines.append(("Labels not confirmed in the retrieved facts: " if en else
                              "本轮取证尚未明确覆盖的维度：" ) + details)
    else:
        lines.append(evidence_conclusion(parent.question, facts, parent.dimensions) or (
                     "Incomplete coverage. Only verified results are shown." if en
                     else "部分视频缺少可核实的资料，仅列出逐片结果，暂不做跨片归纳。"))
    return lines


def combine_items(model, question, prefix, items, first, results, evidence):
    answers = [(first + i, text) for i, (_, text) in enumerate(results)]
    cache = {}
    uncertain = review_items(model, prefix, items, answers, cache)
    revised = set()
    for partial in (False, True):
        changed = set()
        for number in sorted(uncertain):
            idx = number - first
            agent, draft = results[idx]
            if partial and not agent.evidence:
                continue
            with item_scope(number):
                if partial:
                    repaired = agent._repair(agent.context.question, partial=True)
                    if repaired:
                        label = "Partial answer" if english(question) else "部分核实"
                        repaired = f"（{label}）{repaired}"
                else:
                    peers = [t[:250] for n, t in answers if n != number]
                    repaired = agent._repair(agent.context.question, draft, peers)
            if repaired:
                answers[idx] = (number, repaired)
                changed.add(number)
        if changed:
            revised.update(changed)
            uncertain -= changed
            uncertain.update(review_items(model, prefix, items, answers, cache))
    for i, (agent, _) in enumerate(results, first):
        if i in uncertain or i in revised:
            agent.context.visualizations.clear()
        if i not in uncertain:
            evidence.extend(dict(ref, item=i) for ref in agent.evidence)
    return integrate_answers(answers, first, len(items), english(question), uncertain)
