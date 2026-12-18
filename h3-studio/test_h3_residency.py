"""Exercise the Studio worker's VRAM and retry decisions without loading CUDA."""
import ast
import threading
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


GIB = 1024**3
SOURCE = Path(__file__).with_name("h3_studio_3.py")
NAMES = {
    "_patcher_from_obj", "_same_patcher", "_stack_weight_gib", "_sampling_headroom_gib",
    "_can_keep_stack", "_resident_free_gib", "_pin_persistent_stack", "_prepare_sampler_memory",
    "GenerationRestart", "_generate", "generate",
}
TREE = ast.parse(SOURCE.read_text(encoding="utf-8-sig"))
WORKER = compile(ast.Module(body=[
    n for n in ast.walk(TREE)
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in NAMES
], type_ignores=[]), str(SOURCE), "exec")


def patcher(gib):
    return SimpleNamespace(model=object(), load_device="cuda", offload_device="cpu",
                           model_size=lambda: int(gib * GIB), unpatch_model=Mock())


class ResidencyTests(unittest.TestCase):
    def setUp(self):
        self.free = 28.0
        self.job = {}
        self.stack = [patcher(gib) for gib in (19.55, 25.24, 4.85, 0.57)]
        self.mm = Mock(current_loaded_models=[])
        self.load(self.stack)
        self.mm.load_models_gpu.side_effect = self.load
        cuda = Mock(OutOfMemoryError=MemoryError)
        cuda.mem_get_info.side_effect = lambda: (int(self.free * GIB), int(79.25 * GIB))
        self.scope = dict(
            FULL_STACK_RESIDENCY=True, _physical_vram_gib=79.25, A100_80_PROFILE=True,
            FULL_RESIDENCY_WORKING_HEADROOM_GIB=18, RESERVE_VRAM=8, ZERO_RELOAD_PARTITIONED=False,
            TEXT_ENCODER_GIB=25.24, VIDEO_VAE_GIB=4.85, AUDIO_VAE_GIB=0.57,
            JOBS={"test": self.job}, mm=self.mm, torch=SimpleNamespace(cuda=cuda, no_grad=nullcontext),
            log=Mock(), _set_job_stage=Mock(), _selective_te_evict_keep_dit=Mock(side_effect=self.evict),
        )
        exec(WORKER, self.scope)

    def load(self, models, **kwargs):
        self.mm.current_loaded_models = [
            SimpleNamespace(model=m, model_memory=m.model_size, model_loaded_memory=m.model_size)
            for m in models
        ]

    def evict(self, model):
        self.free = 39.4
        return 1.2

    def prepare(self, frames=362):
        return self.scope["_prepare_sampler_memory"]("test", {}, *self.stack, 768, 1024, frames)

    def test_switch_to_heavier_checkpoint_skips_forced_load(self):
        self.assertTrue(self.prepare())
        self.stack[0] = patcher(39)
        self.assertFalse(self.prepare())
        self.mm.load_models_gpu.assert_not_called()
        self.assertEqual(self.job["pre_sample_free_gib"], 39.4)

    def test_longer_clip_changes_workspace_decision(self):
        self.free = 20
        self.assertTrue(self.prepare(175))
        self.assertFalse(self.prepare(362))
        self.assertEqual(self.job["residency_mode"], "te_only_evict")

    def test_failed_pin_does_not_report_success(self):
        self.mm.current_loaded_models.pop()
        self.mm.load_models_gpu.side_effect = MemoryError("pin failed")
        self.assertFalse(self.prepare())
        self.mm.load_models_gpu.assert_called_once()
        self.assertEqual(self.job["pre_sample_free_gib"], 39.4)

    def test_low_free_memory_after_load_evicts_before_sampling(self):
        self.mm.current_loaded_models.pop()

        def load_under_pressure(models, **kwargs):
            self.load(models)
            self.free = 0.07

        self.mm.load_models_gpu.side_effect = load_under_pressure
        self.assertFalse(self.prepare())
        self.assertIn("39.40 GiB free", self.job["memlog"])

    def test_a100_refuses_to_sample_below_reserve_even_after_eviction(self):
        self.free = 2.89
        self.scope["_selective_te_evict_keep_dit"] = Mock(return_value=0)
        with self.assertRaisesRegex(RuntimeError, "reserve required"):
            self.prepare()
        self.assertEqual(self.job["pre_sample_free_gib"], 2.89)

    def test_partitioned_profile_keeps_its_sequential_handoff(self):
        self.scope.update(FULL_STACK_RESIDENCY=False, A100_80_PROFILE=False)
        self.assertFalse(self.prepare())
        self.mm.load_models_gpu.assert_not_called()
        self.scope["_selective_te_evict_keep_dit"].assert_called_once()

    def test_sparse_oom_rebuilds_then_stops_after_one_dense_attempt(self):
        attempts, latents = [], []

        def node(name, **kwargs):
            if name == "MiniMaxH3SigmaShift":
                return (kwargs["model"],)
            if name == "MiniMaxH3ImageToVideo":
                latents.append(object())
                return object(), latents[-1]
            if name == "SamplerCustomAdvanced":
                attempts.append((self.job["residency_mode"], self.job["sampling_label"]))
                raise MemoryError("CUDA out of memory")
            return (object(),)

        self.scope.update(
            PROG={}, CUDA_CONTEXT_POISONED=False, GPU_LOCK=threading.Lock(), gc=Mock(), time=time,
            _check_job_cancel=Mock(), JobCancelled=type("Cancelled", (Exception,), {}),
            traceback=Mock(format_exc=lambda: "CUDA out of memory"), DIT_FILE="test",
            ACTION_STRENGTH=1, LIGHTNING_STRENGTH=1, MEDIUM8_STRENGTH=1, TAOMATE_STRENGTH=1,
            LOWVRAM_T4_PROFILE=False, LOWVRAM=False, ATTN_BACKEND="pytorch-sdpa",
            get_models=lambda *a, **kw: (*self.stack, "none"), call=node,
            resolve_length=lambda p: (362, 15.08, 15), _apply_sparse_attention=lambda m, pct: (m, pct),
        )
        params = dict(weight_dtype="default", sparse_percent="5", width=768, height=1024, prompt="",
                      steps=4, sampler_name="euler", scheduler="simple", denoise=1, seed=123)
        self.scope["generate"]("test", params)
        self.assertEqual(attempts, [("full_resident", "SPARSE"), ("te_only_evict_forced", "SPARSE"),
                                    ("te_only_evict_forced", "DENSE")])
        self.assertEqual(len(set(latents)), 3)
        self.assertEqual(self.job["status"], "error")
        self.assertEqual(self.job["restart_count"], 2)
        self.assertEqual(params["sparse_percent"], "5")


if __name__ == "__main__":
    unittest.main()
