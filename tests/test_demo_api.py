"""Exercise the local upload contract without downloading/loading neural networks."""
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


class DemoApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = patch.dict("os.environ", {"UPLOAD_DIR": self.tmp.name})
        self.env.start()
        self.addCleanup(self.env.stop)
        spec = importlib.util.spec_from_file_location("demo_api", ROOT / "service/app/main.py")
        self.api = importlib.util.module_from_spec(spec)
        with patch("threading.Thread.start"):
            spec.loader.exec_module(self.api)
        self.client = TestClient(self.api.app)

    def upload(self, data=b"video", name="test.mp4", **kwargs):
        return self.client.post("/api/analyze", files={"file": (name, io.BytesIO(data), "video/mp4")}, **kwargs)

    def test_loading_or_failed_model_rejects_instead_of_hanging(self):
        self.assertEqual(self.upload().status_code, 503)
        self.api.state["error"] = "load failure"
        self.assertEqual(self.upload().status_code, 503)
        self.assertTrue(self.api.work.empty())

    def test_empty_file_is_rejected_and_removed(self):
        self.api.state["ready"] = True
        self.assertEqual(self.upload(b"").status_code, 422)
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    def test_oversize_file_is_removed(self):
        self.api.state["ready"] = True
        self.api.MAX_MB = 0
        self.assertEqual(self.upload().status_code, 413)
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    def test_upload_is_queued_and_pollable(self):
        self.api.state["ready"] = True
        response = self.upload()
        self.assertEqual(response.status_code, 200)
        jid = response.json()["job"]
        self.assertEqual(self.client.get(f"/api/jobs/{jid}").json()["status"], "queued")
        queued_id, path, degrade = self.api.work.get_nowait()
        self.assertEqual(queued_id, jid)
        self.assertEqual(Path(path).read_bytes(), b"video")
        self.assertIsNone(degrade)

    def test_invalid_extension_and_degradation_rejected(self):
        self.api.state["ready"] = True
        self.assertEqual(self.upload(name="test.txt").status_code, 415)
        self.assertEqual(self.client.post("/api/analyze", files={"file": ("x.mp4", b"x")},
                                         data={"degrade": "bad"}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
