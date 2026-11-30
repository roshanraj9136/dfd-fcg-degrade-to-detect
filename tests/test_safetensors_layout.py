"""CPU-only checks of fallback bounds validation; no Torch/models required."""
import ast
import io
import json
import struct
import unittest

from test_reliability import ROOT, source_objects


class SafetensorsLayoutTests(unittest.TestCase):
    def setUp(self):
        ns = source_objects("service/app/gend_live.py", names=("_safetensors_layout",))
        tree = ast.parse((ROOT / "service/app/gend_live.py").read_text(encoding="utf-8"))
        ns["_SAFE_DTYPES"] = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
                                                 and any(isinstance(t, ast.Name) and t.id == "_SAFE_DTYPES" for t in n.targets)))
        ns["struct"] = struct
        self.parse = ns["_safetensors_layout"]

    def file(self, header, payload=b"\0" * 8):
        h = json.dumps(header).encode()
        return io.BytesIO(struct.pack("<Q", len(h)) + h + payload)

    def test_valid_scalar_and_empty_tensor(self):
        f = self.file({"a": {"dtype": "F64", "shape": [], "data_offsets": [0, 8]},
                       "empty": {"dtype": "F32", "shape": [0], "data_offsets": [8, 8]}})
        _, tensors = self.parse(f)
        self.assertEqual(tensors, [("a", "float64", [], 0, 8), ("empty", "float32", [0], 8, 8)])

    def test_rejects_truncated_header_and_out_of_bounds_before_allocation(self):
        files = [io.BytesIO(b"short"), io.BytesIO(struct.pack("<Q", 2**63)),
                 self.file({"w": {"dtype": "F32", "shape": [3], "data_offsets": [0, 12]}}),
                 self.file({"w": {"dtype": "F32", "shape": [2], "data_offsets": [-4, 4]}}),
                 self.file({"w": {"dtype": "F32", "shape": [-2], "data_offsets": [0, 8]}})]
        for f in files:
            with self.assertRaises(ValueError):
                self.parse(f)

    def test_rejects_mismatched_shape_and_overlapping_or_unused_bytes(self):
        for header in ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 8]}},
                       {"a": {"dtype": "F64", "shape": [1], "data_offsets": [0, 8]},
                        "b": {"dtype": "F64", "shape": [1], "data_offsets": [0, 8]}},
                       {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}):
            with self.assertRaises(ValueError):
                self.parse(self.file(header))


if __name__ == "__main__":
    unittest.main()
