import argparse
from pathlib import Path
import subprocess
import sys

from media import extract, read_srt
from retrieval import Retriever
from embedding import ensure_model
from prepare import cache_dir, sample, scene_times, subtitles


def main():
    parser = argparse.ArgumentParser(description="VideoMind · 本地视频问答")
    parser.add_argument("source", type=Path, help="视频文件或 UTF-8 SRT")
    parser.add_argument("--srt", type=Path, help="另行指定字幕，默认与视频同名")
    parser.add_argument("--vision", action="store_true", help="允许将截图发给支持图片的模型")
    parser.add_argument("--trace", action="store_true", help="显示工具调用与结果")
    parser.add_argument("--strategy", choices=["auto", "fast", "deep"], default="auto",
                        help="自动判断、快速问答或规划后逐项核验")
    parser.add_argument("--retrieval", choices=["auto", "keyword", "hybrid"], default="auto",
                        help="自动选择、仅 BM25 或强制混合检索")
    parser.add_argument("--download-model", action="store_true", help="安装本地中文向量模型")
    parser.add_argument("--asr-model", choices=["tiny", "base", "small"], default="tiny")
    parser.add_argument("--refresh", action="store_true", help="重新生成本次使用的缓存")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="本地生成字幕和场景索引，导出最多12张预览")
    mode.add_argument("--search", help="仅在本机搜索字幕")
    mode.add_argument("--frame", type=float, help="仅在本机提取指定秒数的截图")
    mode.add_argument("--ask", help="在线单次提问，省略则连续提问")
    args = parser.parse_args()
    video = None if args.source.suffix.lower() == ".srt" else args.source
    if not args.source.is_file():
        parser.error("找不到输入文件")
    if (args.vision or args.frame is not None) and not video:
        parser.error("查看画面需要传入视频文件")
    if args.frame is not None:
        target = Path(".frames")
        target.mkdir(exist_ok=True)
        path = target / f"{video.stem}-{args.frame}.jpg"
        path.write_bytes(extract(video, args.frame))
        print(path.resolve())
        return
    if video:
        cues, subtitle = subtitles(video, args.srt, args.asr_model, args.refresh)
    else:
        cues, subtitle = read_srt(args.source), args.source
    if args.prepare or args.trace:
        print(f"字幕 {subtitle} · {len(cues)} 段")
    if args.download_model:
        ensure_model(download=True)
    index = Retriever(cues, args.retrieval, args.refresh, args.trace or args.prepare)
    scenes = []
    if video and (args.prepare or (args.vision and args.search is None)):
        try:
            scenes = scene_times(video, args.refresh)
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            print(f"场景索引不可用，保留字幕和手动抽帧。{exc}", file=sys.stderr)
    if args.prepare:
        if scenes:
            folder = cache_dir(video)
            print(f"候选画面 {len(scenes)} 个，预览目录 {folder}")
            for t in sample(scenes, 12):
                path = folder / f"frame-{t}.jpg"
                if args.refresh or not path.exists():
                    path.write_bytes(extract(video, t))
        return
    if args.search is not None:
        print("\n".join(c.render() for c in index.search(args.search)) or "没有匹配字幕")
        return

    from agent import ask, model_from_env
    from langchain_core.messages import HumanMessage, AIMessage
    from openai import APIError

    model = model_from_env()
    history = []
    while True:
        question = args.ask if args.ask is not None else input("提问（/exit 退出）> ").strip()
        if not question or question == "/exit":
            return
        try:
            answer = ask(model, cues, question, video if args.vision else None,
                         history[-4:], args.trace, scenes, index=index, strategy=args.strategy)
        except APIError as exc:
            raise ValueError(f"模型请求失败 {type(exc).__name__}，检查服务地址、鉴权、工具和图片支持。") from None
        print(answer)
        if args.ask is not None:
            return
        history = [*history[-2:], HumanMessage(content=question), AIMessage(content=answer)]


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        main()
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        sys.exit(str(exc))
    except (EOFError, KeyboardInterrupt):
        pass
