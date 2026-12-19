import argparse
from pathlib import Path
import subprocess
import sys

from media import extract, read_srt, search


def main():
    parser = argparse.ArgumentParser(description="VideoMind · 本地视频问答")
    parser.add_argument("source", type=Path, help="视频文件或 UTF-8 SRT")
    parser.add_argument("--srt", type=Path, help="另行指定字幕，默认与视频同名")
    parser.add_argument("--vision", action="store_true", help="允许将截图发给支持图片的模型")
    parser.add_argument("--trace", action="store_true", help="显示工具调用与结果")
    mode = parser.add_mutually_exclusive_group()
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
    subtitle = (args.srt or args.source.with_suffix(".srt")) if video else args.source
    if not subtitle.is_file():
        parser.error("找不到同名 .srt，请用 --srt 指定字幕")
    cues = read_srt(subtitle)
    if args.search is not None:
        print("\n".join(c.render() for c in search(cues, args.search)) or "没有匹配字幕")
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
            answer = ask(model, cues, question, video if args.vision else None, history[-4:], args.trace)
        except APIError as exc:
            raise ValueError(f"模型请求失败 {type(exc).__name__}，检查服务地址、鉴权、工具和图片支持。") from None
        print(answer)
        if args.ask is not None:
            return
        history = [*history[-2:], HumanMessage(content=question), AIMessage(content=answer)]


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        sys.exit(str(exc))
    except (EOFError, KeyboardInterrupt):
        pass
