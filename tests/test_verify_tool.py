"""The release checks must not pass when a backend test is broken or never ran."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


VERIFY = Path(__file__).resolve().parents[1] / "tools" / "verify.py"
GOOD = "import unittest\nclass A(unittest.TestCase):\n    def test_1(self): pass\n"
FAILING = GOOD.replace("pass", "self.fail('a real fault')")


def verify(files, *arguments):
    """Run the backend tests of a small repository that holds these test files."""

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        for path, text in {"tests/__init__.py": "", "tests/test_aa_good.py": GOOD, **files}.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text, encoding="utf-8")
        (root / "tools").mkdir()
        shutil.copy(VERIFY, root / "tools" / "verify.py")
        done = subprocess.run(
            [sys.executable, "tools/verify.py", "--only", "python_tests", *arguments],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
        )
    return done.returncode, done.stdout


class VerifyToolTest(unittest.TestCase):
    def test_good_tests_pass(self):
        asynchronous = GOOD.replace("TestCase", "IsolatedAsyncioTestCase").replace("def", "async def")
        code, output = verify({"tests/test_b.py": asynchronous, "tests/deeper/test_c.py": GOOD})
        self.assertEqual(0, code, output)
        self.assertIn('"ran": 3', output)

    def test_a_file_that_cannot_be_imported_fails_every_part(self):
        # The first file is split into single tests, the second is not.
        for file in ("test_end_to_end", "test_b"):
            for part in ("1/2", "2/2"):
                with self.subTest(file=file, part=part):
                    code, output = verify({f"tests/{file}.py": "import no_such_module"}, "--part", part)
                    self.assertNotEqual(0, code, output)
                    self.assertIn("No module named 'no_such_module'", output)

    def test_a_test_that_never_runs_fails(self):
        for reason, path, text, said in (
            ("no TestCase", "tests/test_b.py", FAILING.replace("(unittest.TestCase)", ""), "tests.test_b has no tests in it"),
            ("in a subfolder", "tests/deeper/test_b.py", FAILING, "a real fault"),
            ("plain async def", "tests/test_b.py", FAILING.replace("def", "async def"), "FAILED tests.test_b"),
        ):
            with self.subTest(reason):
                code, output = verify({path: text})
                self.assertNotEqual(0, code, output)
                self.assertIn(said, output)


if __name__ == "__main__":
    unittest.main()
