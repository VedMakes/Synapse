from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from racing_event import portable


class PortableTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def test_only_one_holder_of_a_lock(self) -> None:
        path = self.folder / "lock"
        with path.open("a+b") as first, path.open("a+b") as second:
            portable.lock(first)
            with self.assertRaises(BlockingIOError):
                portable.lock(second)
            portable.unlock(first)
            portable.lock(second)
            portable.unlock(second)

    def test_a_file_that_is_open_for_a_moment_is_still_replaced(self) -> None:
        new, old = self.folder / "new", self.folder / "old"
        new.write_text("new"), old.write_text("old")
        real, attempts = portable.os.replace, []

        def busy_once(*paths) -> None:
            attempts.append(paths)
            if len(attempts) == 1:
                raise PermissionError("in use")
            real(*paths)

        with patch.object(portable, "WINDOWS", True), patch.object(portable.os, "replace", busy_once):
            portable.replace(new, old)
        self.assertEqual((old.read_text(), len(attempts)), ("new", 2))


if __name__ == "__main__":
    unittest.main()
