"""Protect startup against duplicate GPU processes and misleading readiness checks."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import demo_readiness
import demo_support
import start_demo


class LauncherTests(unittest.TestCase):
    def test_two_launchers_cannot_hold_the_same_port_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            with demo_support.launcher_lock(7860, folder) as first:
                self.assertTrue(first)
                with demo_support.launcher_lock(7860, folder) as second:
                    self.assertFalse(second)
                with demo_support.launcher_lock(7861, folder) as other_port:
                    self.assertTrue(other_port)
            with demo_support.launcher_lock(7860, folder) as after_exit:
                self.assertTrue(after_exit)

    def test_existing_checker_does_not_load_another_model(self):
        with patch.object(sys, "argv", ["start_demo.py", "--open-browser"]), \
             patch.object(start_demo, "existing_checker", return_value=True), \
             patch.object(start_demo, "serve") as serve, \
             patch.object(start_demo, "open_when_ready") as open_ready, \
             contextlib.redirect_stdout(io.StringIO()):
            start_demo.main()
        serve.assert_not_called()
        open_ready.assert_called_once_with(7860)

    def test_port_collision_fails_before_model_loading(self):
        with patch.object(sys, "argv", ["start_demo.py"]), \
             patch.object(start_demo, "existing_checker", side_effect=RuntimeError("another application")), \
             patch.object(start_demo, "serve") as serve, \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            start_demo.main()
        self.assertEqual(raised.exception.code, 2)
        serve.assert_not_called()

    def test_second_launcher_waits_without_loading_another_model(self):
        with patch.object(sys, "argv", ["start_demo.py"]), \
             patch.object(start_demo, "existing_checker", return_value=False), \
             patch.object(start_demo, "launcher_lock", return_value=contextlib.nullcontext(False)), \
             patch.object(start_demo, "wait_ready") as wait, \
             patch.object(start_demo, "serve") as serve, \
             contextlib.redirect_stdout(io.StringIO()):
            start_demo.main()
        wait.assert_called_once_with(7860)
        serve.assert_not_called()

    def test_failed_reused_checker_reports_error_exit(self):
        with patch.object(sys, "argv", ["start_demo.py", "--open-browser"]), \
             patch.object(start_demo, "existing_checker", return_value=True), \
             patch.object(start_demo, "open_when_ready", return_value=False), \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            start_demo.main()
        self.assertEqual(raised.exception.code, 2)

    def test_browser_waits_for_ready_and_opens_only_once(self):
        with patch.object(demo_support, "local_json", side_effect=[{"status": "loading"}, {"status": "ready"}]), \
             patch.object(demo_support.time, "sleep"), \
             patch.object(demo_support.webbrowser, "open", return_value=True) as browser, \
             contextlib.redirect_stdout(io.StringIO()):
            demo_support.open_when_ready(7860)
        browser.assert_called_once_with("http://127.0.0.1:7860/demo/")

    def test_failed_model_does_not_open_browser(self):
        with patch.object(demo_support, "local_json", return_value={"status": "error", "error": "missing model"}), \
             patch.object(demo_support.webbrowser, "open") as browser, \
             contextlib.redirect_stdout(io.StringIO()):
            demo_support.open_when_ready(7860)
        browser.assert_not_called()

    def test_busy_checker_is_not_presentation_ready(self):
        with patch.object(sys, "argv", ["demo_readiness.py"]), \
             patch.object(demo_readiness, "existing_checker", return_value=True), \
             patch.object(demo_readiness, "local_json", return_value={"status": "ready", "queue": 1}), \
             patch.object(demo_readiness.urllib.request, "urlopen", return_value=io.BytesIO(b'<div id="root"></div>')), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(demo_readiness.main(), 1)
        self.assertIn("BUSY", output.getvalue())


if __name__ == "__main__":
    unittest.main()
