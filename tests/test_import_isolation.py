import asyncio
import logging
import subprocess
import sys
import tempfile
import unittest.mock as mock
from pathlib import Path

from tests.support import TEST_ROOT, BaseTest, db

import app.main as main

ROOT = str(Path(__file__).resolve().parent.parent)


class ImportIsolationTest(BaseTest):
    def test_import_attempts_no_io(self):
        code = (
            "import sqlite3, logging\n"
            "def boom(*a, **k):\n"
            "    raise AssertionError('io attempted during import')\n"
            "sqlite3.connect = boom\n"
            "logging.FileHandler = boom\n"
            "logging.basicConfig = boom\n"
            "import app.main\n"
            "print('IMPORT_CLEAN')\n")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("IMPORT_CLEAN", r.stdout)

    def test_lifespan_inits_temp_db_only(self):
        async def go():
            with tempfile.TemporaryDirectory(dir=TEST_ROOT) as td:
                tmp = Path(td) / "life.db"
                with mock.patch.object(db, "DB_PATH", tmp), \
                     mock.patch.object(logging, "FileHandler",
                                       lambda *a, **k: logging.NullHandler()):
                    async with main.lifespan(main.app):
                        pass
                    self.assertTrue(tmp.exists())
                    with db.conn() as c:
                        names = {r[0] for r in c.execute(
                            "SELECT name FROM sqlite_master"
                            " WHERE type='table'")}
                    self.assertIn("experiments", names)
                    self.assertIn("sessions", names)
        asyncio.run(go())


if __name__ == "__main__":
    unittest.main()
