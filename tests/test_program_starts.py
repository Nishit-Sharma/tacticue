"""Each program starts by itself. The other tests share processes in which every module is already loaded."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def programs():
    """The files that a person or a web server starts."""

    for folder in ("backend", "tools", "wayfinder"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if 'if __name__ == "__main__":' in text or "= FastAPI(" in text:
                yield ".".join(path.relative_to(ROOT).with_suffix("").parts)


class ProgramStartsTests(unittest.TestCase):
    def test_each_program_starts_in_a_process_of_its_own(self):
        names = list(programs())
        self.assertIn("backend.main", names)
        with tempfile.TemporaryDirectory() as directory:
            # The web server opens its database while it is imported.
            environment = {**os.environ, "WAYFINDER_DB_PATH": str(Path(directory) / "test.sqlite3")}
            for name in names:
                with self.subTest(program=name):
                    done = subprocess.run(
                        [sys.executable, "-c", f"import {name}"],
                        cwd=ROOT, env=environment, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(0, done.returncode, done.stderr)


if __name__ == "__main__":
    unittest.main()
