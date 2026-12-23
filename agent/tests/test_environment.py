import os
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from videomind.config import configure_memory, load_environment


class EnvironmentTests(unittest.TestCase):
    def test_file_priority_blank_values_and_literal_secrets(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"API_KEY": "system", "MODEL": "system-model"}),
        ):
            path = Path(tmp) / ".env"
            path.write_text(
                '\ufeffAPI_KEY="file-$key-{literal}"\nMODEL=\nDASHSCOPE_API_KEY="dummy"\n'.replace(
                    "{literal}", "$" + "{literal}"
                ),
                encoding="utf8",
            )
            with redirect_stdout(StringIO()) as output:
                load_environment(path)
            self.assertEqual(os.environ["API_KEY"], "file-$key-" + "$" + "{literal}")
            self.assertEqual(os.environ["MODEL"], "system-model")
            self.assertEqual(output.getvalue(), "")

    def test_database_and_default_session_come_from_env(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            path = Path(tmp) / ".env"
            path.write_text(
                'VIDEOMIND_POSTGRES_DSN="dbname=isolated password=example"\nVIDEOMIND_SESSION=study\n',
                encoding="utf8",
            )
            load_environment(path)
            args = Namespace(session=None)
            configure_memory(args)
            self.assertEqual(args.session, "study")
            self.assertEqual(args.memory_dsn, "dbname=isolated password=example")
            args = Namespace(session="override")
            configure_memory(args)
            self.assertEqual(args.session, "override")

    def test_missing_file_keeps_environment(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"API_KEY": "system"}):
            load_environment(Path(tmp) / "missing")
            self.assertEqual(os.environ["API_KEY"], "system")
