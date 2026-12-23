"""The release checks must not pass when a backend test is broken or never ran."""

from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


VERIFY = Path(__file__).resolve().parents[1] / "tools" / "verify.py"
CHECKS = VERIFY.parents[1] / ".github" / "workflows" / "checks.yml"
GOOD = "import unittest\nclass A(unittest.TestCase):\n    def test_1(self): pass\n"
FAILING = GOOD.replace("pass", "self.fail('a real fault')")


def verify(files, *arguments, noted_from=None):
    """Run the backend tests of a small repository that holds these test files."""

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        for path, text in {"tests/__init__.py": "", "tests/test_aa_good.py": GOOD, **files}.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text, encoding="utf-8")
        (root / "tools").mkdir(exist_ok=True)
        shutil.copy(VERIFY, root / "tools" / "verify.py")
        if noted_from is not None:
            text = VERIFY.read_text(encoding="utf-8")
            assert text.count("NOTED_FROM_SECONDS = 5\n") == 1
            (root / "tools" / "verify.py").write_text(text.replace("NOTED_FROM_SECONDS = 5\n", f"NOTED_FROM_SECONDS = {noted_from}\n"))
        done = subprocess.run(
            [sys.executable, "tools/verify.py", "--only", "python_tests", *arguments],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
        )
    return done.returncode, done.stdout


def report(output):
    return json.loads(output[output.index("\n{\n"):])["checks"][0]["tests"]


class RequiredCheckTest(unittest.TestCase):
    def test_only_two_good_jobs_with_the_same_complete_shares_are_green(self):
        # GitHub runs a step with "bash -e", which does not stop at every command that fails.
        text = CHECKS.read_text(encoding="utf-8").split("\n  checks:\n")[1]
        step = textwrap.dedent(text.split("- run: |\n")[1].split("        env:\n")[0])
        complete = {f"shares-{part}": "3 same" for part in (1, 2, 3)}
        lists = {
            "complete": complete,
            "one missing": {**complete, "shares-2": ""},
            "one different": {**complete, "shares-2": "3 other"},
            "none": {},
        }
        results = ("success", "failure", "cancelled", "skipped", "")
        for backend, website, (name, shares) in itertools.product(results, results, lists.items()):
            with self.subTest(backend=backend, website=website, shares=name):
                done = subprocess.run(
                    ["bash", "-e", "-c", step], capture_output=True, check=False,
                    env={**os.environ, "BACKEND": backend, "WEBSITE": website, "SHARES": json.dumps(shares)},
                )
                self.assertEqual((backend, website, name) == ("success", "success", "complete"), done.returncode == 0)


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
                    self.assertIn("requirements-dev.txt", output)

    def test_a_file_that_ends_the_process_while_it_is_loaded_fails_every_part(self):
        # The failing test comes after that file, so a list that stops there would not name it.
        for ending in ("import sys; sys.exit(0)", "import os; os._exit(0)"):
            for part in ("1/2", "2/2"):
                with self.subTest(ending=ending, part=part):
                    code, output = verify({"tests/test_b.py": ending, "tests/test_zz.py": FAILING}, "--part", part)
                    self.assertNotEqual(0, code, output)
                    self.assertIn("loading tests.test_b\n", output)
                    self.assertIn("could not be listed, exit code 0", output)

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

    def test_a_test_process_that_dies_fails_and_the_other_tests_still_run(self):
        for reason, text, said in (
            ("killed in a test", GOOD.replace("pass", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"), "exit code -9"),
            ("ends in a test", GOOD.replace("pass", "import os; os._exit(0)"), "exit code 0"),
            ("asks to end in a test", GOOD.replace("pass", "raise SystemExit(0)"), "ran 1 of 1"),
            ("ends while it prepares its tests", GOOD.replace("    def", "    @classmethod\n    def setUpClass(cls): raise SystemExit(0)\n    def"), "exit code 0"),
            ("dies after its last test", GOOD.replace("pass", "import atexit, os; atexit.register(os._exit, 7)"), "exit code 7"),
        ):
            with self.subTest(reason):
                code, output = verify({"tests/test_a_first.py": text}, "--jobs", "1")
                self.assertNotEqual(0, code, output)
                self.assertIn(said, output)
                self.assertIn("ok     tests.test_aa_good.A.test_1", output)

    def test_a_test_that_hangs_fails_and_is_named(self):
        for reason, text, said in (
            ("in a test", GOOD.replace("pass", "import threading; threading.Event().wait()"), "FAILED tests.test_a_first.A.test_1"),
            ("after its last test", GOOD.replace("pass", "import threading; threading.Thread(target=threading.Event().wait).start()"), "FAILED a test process"),
        ):
            with self.subTest(reason):
                code, output = verify({"tests/test_a_first.py": text}, "--jobs", "1", "--time-limit", "3")
                self.assertNotEqual(0, code, output)
                self.assertIn(said, output)
                self.assertIn("Timeout (0:00:03)!", output)
                self.assertIn("ok     tests.test_aa_good.A.test_1", output)

    def test_a_program_that_a_test_leaves_behind_takes_no_test(self):
        leaves = GOOD.replace("pass", "import subprocess; subprocess.Popen(['cat'], stdout=subprocess.DEVNULL)")
        code, output = verify({"tests/test_a_first.py": leaves, "tests/test_b.py": GOOD, "tests/test_c.py": GOOD}, "--jobs", "1", "--time-limit", "5")
        self.assertEqual(0, code, output)
        self.assertIn('"ran": 4', output)

    def test_a_new_skip_fails(self):
        skipped = {"tests/test_b.py": GOOD.replace("pass", "self.skipTest('no tesseract')")}
        self.assertEqual(0, verify(skipped)[0])
        code, output = verify(skipped, "--fail-on-new-skips")
        self.assertNotEqual(0, code, output)
        self.assertIn("FAILED tests.test_b.A.test_1 was skipped: no tesseract", output)

    def test_a_slow_test_without_a_noted_time_is_named(self):
        slow = GOOD.replace("pass", "import time; time.sleep(0.3)")
        files = {"tests/test_b.py": slow, "tests/test_c.py": slow, "tools/test_seconds.json": '{"tests.test_c.A.test_1": 1}'}
        code, output = verify(files, noted_from=0.2)
        self.assertEqual(0, code, output)
        self.assertEqual(["tests.test_b.A.test_1"], list(report(output)["slow_without_noted_seconds"]))
        self.assertIn("NOTE   tests.test_b.A.test_1 took 0.", output)

    def test_the_parts_together_run_every_test_once(self):
        many = "import unittest\n" + "".join(
            f"class {name}(unittest.TestCase):\n{setup}" + "".join(f"    def test_{number}(self): pass\n" for number in range(5))
            for name, setup in (("A", ""), ("Shared", "    @classmethod\n    def setUpClass(cls): print('made once')\n"))
        )
        files = {"tests/test_b.py": many, "tools/test_seconds.json": '{"tests.test_b.Shared": 3, "tests.gone": 9}'}
        reports = [report(verify(files, "--part", f"{part}/3")[1]) for part in (1, 2, 3)]
        ran = sorted(unit for tests in reports for unit in tests["seconds"])
        self.assertEqual(sorted(["tests.test_aa_good.A.test_1", "tests.test_b.Shared", *(f"tests.test_b.A.test_{n}" for n in range(5))]), ran)
        self.assertEqual(11, sum(tests["ran"] for tests in reports))
        self.assertEqual(1, len({tests["shares_sha256"] for tests in reports}))
        # A part that knows other tests or other times shares them out differently, and has to say so.
        for other in ({**files, "tests/test_c.py": GOOD}, {**files, "tools/test_seconds.json": '{"tests.test_b.A.test_4": 9}'}):
            self.assertNotEqual(reports[0]["shares_sha256"], report(verify(other, "--part", "1/3")[1])["shares_sha256"])


if __name__ == "__main__":
    unittest.main()
