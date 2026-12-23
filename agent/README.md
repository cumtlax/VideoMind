# Python Agent

核心代码位于 src/videomind/，测试位于 tests/。请在仓库根目录运行命令，便于复用 .videomind/ 模型、缓存和 PostgreSQL 连接配置。

~~~powershell
uv sync --locked
uv run videomind examples/demo.srt --search "空值缓存"
uv run --locked python -m unittest discover -s agent/tests -t agent -v
~~~

环境和依赖统一由根目录的 [pyproject.toml](../pyproject.toml) 和 [uv.lock](../uv.lock) 管理。请先[配置数据库](../docs/guide.md#记忆与上下文)，测试时设置指向独立测试库的 VIDEOMIND_TEST_DSN。
