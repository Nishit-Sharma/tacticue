import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class LocalLauncherTests(unittest.TestCase):
    def test_the_launcher_starts_and_serves_only_this_computer(self):
        completed = subprocess.run(
            [sys.executable, "tools/dev.py", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("local Wayfinder API and UI", completed.stdout)
        package = json.loads((ROOT / "website" / "package.json").read_text(encoding="utf-8"))
        for script in ("dev", "start"):
            self.assertIn("--hostname 127.0.0.1", package["scripts"][script])
        launcher = (ROOT / "tools" / "dev.py").read_text(encoding="utf-8")
        self.assertIn('"--host",\n        "127.0.0.1"', launcher)


if __name__ == "__main__":
    unittest.main()
