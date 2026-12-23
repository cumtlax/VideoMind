# Python Agent

核心代码位于 src/videomind/，测试位于 tests/。请在仓库根目录运行命令，便于复用 .videomind/ 模型、缓存和 PostgreSQL 连接配置。

~~~powershell
python -m pip install -r requirements.txt
python -m videomind examples/demo.srt --search "空值缓存"
python -m unittest discover -s agent/tests -t agent -v
~~~

根目录 requirements.txt 会以可编辑方式安装本项目，依赖列表由 agent/requirements.txt 维护。也可以 python -m pip install -e ./agent。
