"""Exercise the Ref2VA worker without starting Studio, ComfyUI or CUDA."""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


SOURCE = Path(__file__).with_name("h3_studio_3.py")
NAMES = {"_configure_reference_follow", "_set_reference_opening", "_ref_guides",
         "_load_reference_video", "_snap_frames", "resolve_length"}
TREE = ast.parse(SOURCE.read_text(encoding="utf-8-sig"))
WORKER = compile(ast.Module(body=[
    node for node in ast.walk(TREE)
    if isinstance(node, ast.FunctionDef) and node.name in NAMES
], type_ignores=[]), str(SOURCE), "exec")


class ReferenceFollowTest(unittest.TestCase):
    def setUp(self):
        self.worker = dict(MODEL_FPS=24, MIN_FRAMES=5, MAX_FRAMES=3592,
                           av=MagicMock(), torch=torch, np=globals().get("np"))
        exec(WORKER, self.worker)

    def test_follow_mode_needs_both_inputs_and_a_new_shot(self):
        configure = self.worker["_configure_reference_follow"]
        normal = dict(ref_first_guide="2", ref_last_guide="1")
        configure(normal, 2, 0)
        self.assertEqual(normal, dict(ref_first_guide="2", ref_last_guide="1"))
        for images, videos, mode in [(0, 1, "frame"), (1, 0, "frame"), (1, 1, "motion")]:
            with self.assertRaises(ValueError):
                configure(dict(ref_follow="1", continuation_mode=mode), images, videos)
        params = dict(normal, ref_follow="1", duration=6.98, playback_speed=1.5)
        configure(params, 2, 1)
        self.assertEqual(self.worker["_ref_guides"](params, 2), [(1, 0)])
        self.assertEqual(params["image_fit"], "contain")
        self.assertEqual(self.worker["resolve_length"](params), (175, 175/24, 6.98))

    @unittest.skipIf(torch is None, "Requires PyTorch and NumPy")
    def test_preserves_endpoints_and_only_replaces_opening_frame(self):
        container = self.worker["av"].open.return_value.__enter__.return_value
        container.streams = [SimpleNamespace(type="video", average_rate=24)]
        container.decode.return_value = [
            SimpleNamespace(time=i/24, to_ndarray=lambda format, n=i: np.full((2, 3, 3), n, dtype=np.uint8))
            for i in range(168)
        ]
        frames, _ = self.worker["_load_reference_video"]("sample", include_audio=False, match_frames=175)
        self.assertEqual(len(frames), 175)
        self.assertEqual(round(frames[0, 0, 0, 0].item()*255), 0)
        self.assertEqual(round(frames[-1, 0, 0, 0].item()*255), 167)
        self.assertTrue(torch.all(frames[1:] >= frames[:-1]))
        original = frames.clone()
        opening = torch.ones_like(frames[:1])
        self.worker["_set_reference_opening"](frames, None)
        self.assertTrue(torch.equal(frames, original))
        self.worker["_set_reference_opening"](frames, opening)
        self.assertTrue(torch.equal(frames[:1], opening))
        self.assertTrue(torch.equal(frames[1:], original[1:]))


if __name__ == "__main__":
    unittest.main()
