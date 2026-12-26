"""终端提问输入。仅补全行首命令，不改动自然语言、链接和命令参数。"""

import sys

from prompt_toolkit import PromptSession
from prompt_toolkit.buffer import CompletionState
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.filters import has_completions
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import is_dumb_terminal

from videomind.cli.commands import COMMANDS

PROMPT = "提问（/ 命令，/exit 退出）> "


class SlashCompleter(Completer):
    def __init__(self, commands=COMMANDS):
        self.commands = commands

    def get_completions(self, document, complete_event):
        prefix = document.text.lower()
        if not document.is_cursor_at_the_end or not prefix.startswith("/"):
            return
        matches = [cmd for cmd in self.commands if cmd.name.startswith(prefix)]
        # 优先展示完整匹配，避免回车误选同前缀的其他命令。
        for cmd in sorted(matches, key=lambda c: c.name != prefix):
            meta = "  ".join(filter(None, (cmd.description, cmd.args)))
            yield Completion(cmd.name, start_position=-len(prefix), display_meta=meta)


def create_session(commands=COMMANDS, **options):
    completer = SlashCompleter(commands)
    by_name = {command.name: command for command in commands}
    keys = KeyBindings()

    def refresh(buffer):
        # 在同一按键事件内刷新，退格和粘贴也能更新菜单，无需等待异步补全。
        doc = buffer.document
        choices = list(completer.get_completions(doc, None))
        buffer.complete_state = CompletionState(doc, choices, 0) if choices else None

    @keys.add("down", filter=has_completions)
    @keys.add("up", filter=has_completions)
    def move(event):
        state = event.current_buffer.complete_state
        step = 1 if event.key_sequence[-1].key == "down" else -1
        state.go_to_index(((state.complete_index or 0) + step) % len(state.completions))

    @keys.add("escape", filter=has_completions, eager=True)
    def cancel(event):
        event.current_buffer.complete_state = None

    def accept(buffer, submit):
        choice = buffer.complete_state.current_completion
        if choice is None:
            return
        command = by_name[choice.text]
        explicit = buffer.text == command.name
        needs_space = command.requires_args or (command.args and not submit)
        buffer.document = Document(command.name + (" " if needs_space else ""))
        buffer.complete_state = None
        if submit and not command.requires_args and (explicit or not command.destructive):
            buffer.validate_and_handle()

    @keys.add("tab")
    def complete(event):
        buffer = event.current_buffer
        if not buffer.complete_state:
            refresh(buffer)
        if buffer.complete_state:
            accept(buffer, submit=False)

    @keys.add("enter", filter=has_completions)
    def confirm(event):
        accept(event.current_buffer, submit=True)

    def hints():
        if has_completions():
            return "↑↓ 选择  Tab 补全  Enter 确认  Esc 取消"
        return ""

    session = PromptSession(
        PROMPT,
        completer=completer,
        complete_while_typing=False,
        key_bindings=keys,
        reserve_space_for_menu=10,
        rprompt=hints,
        style=Style.from_dict(
            {
                "rprompt": "italic",
                "completion-menu.completion.current": "bg:#145b59 #ffffff bold",
                "completion-menu.meta.completion.current": "bg:#145b59 #ffffff",
            }
        ),
        **options,
    )
    # 仅缩短裸 Esc 与方向键转义序列之间的判定等待。
    session.app.ttimeoutlen = 0.1
    session.default_buffer.on_text_changed += refresh
    session.default_buffer.on_cursor_position_changed += refresh
    return session


def question_reader(commands=None, *, on_idle=None):
    """每个交互会话复用同一编辑器。管道、重定向与简易终端保留逐行输入。"""

    options = {} if commands is None else {"commands": commands}

    def plain():
        return input(PROMPT)

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return plain
    if sys.platform == "win32":
        # Windows 控制台可支持菜单，即使父进程设置了 TERM=dumb。
        from prompt_toolkit.output.defaults import create_output
        from prompt_toolkit.output.win32 import NoConsoleScreenBufferError

        try:
            session = create_session(output=create_output(), **options)
        except (NoConsoleScreenBufferError, OSError):
            return plain
    elif is_dumb_terminal():
        return plain
    else:
        session = create_session(**options)

    def read():
        # 后台转写进度输出后重绘当前输入。
        with patch_stdout():
            if on_idle is None:
                return session.prompt()
            from threading import Event, Thread

            stop = Event()

            def monitor():
                while not stop.wait(2):
                    try:
                        on_idle()
                    except (ValueError, OSError):
                        continue

            thread = Thread(target=monitor, name="videomind-notices", daemon=True)
            thread.start()
            try:
                return session.prompt()
            finally:
                stop.set()
                thread.join()

    return read
