"""Check the L4 projection policy without importing ComfyUI or running CUDA."""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class ModulationTests(unittest.TestCase):
    def test_qkv_defers_but_mlp_can_split_and_update_its_tensor(self):
        source = Path(__file__).with_name("h3_studio_l40s.py")
        tree = ast.parse(source.read_text(encoding="utf-8-sig"))
        policy = [n for n in ast.walk(tree) if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                  and n.name in {"_V72DeferredMod", "_v73_install_policy"}]
        block = Mock()
        dit = SimpleNamespace(blocks=[block])
        scope = dict(_resolve_compile_target=lambda model: (None, None, dit, None),
                     _v73_supported=lambda *args: True)
        exec(compile(ast.Module(body=policy, type_ignores=[]), str(source), "exec"), scope)

        original_mod = Mock(side_effect=lambda h, *args: h)
        model = SimpleNamespace(_mod_scale_shift=original_mod)
        minimax = SimpleNamespace(model=model)
        ldm = SimpleNamespace(minimax=minimax)
        comfy = SimpleNamespace(ops=Mock(), ldm=ldm)
        original_qkv = block.attn.qkv_proj.forward
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.ops": comfy.ops, "comfy.ldm": ldm,
                                      "comfy.ldm.minimax": minimax, "comfy.ldm.minimax.model": model}):
            _, restore = scope["_v73_install_policy"](dit)
        try:
            hook = block.norm1.register_forward_hook.call_args.args[0]
            qkv = Mock()
            hook(block.norm1, (), qkv)
            deferred = model._mod_scale_shift(qkv, None, None, [])
            self.assertIsInstance(deferred, scope["_V72DeferredMod"])
            self.assertIs(deferred.normed, qkv)
            original_mod.assert_not_called()

            mlp = Mock()
            halves = [Mock(), Mock()]
            mlp.tensor_split.return_value = halves
            result = model._mod_scale_shift(mlp, None, None, [])
            original_mod.assert_called_once_with(mlp, None, None, [])
            self.assertIs(result, mlp)
            for chunk in result.tensor_split(2):
                chunk.copy_(block.mlp(chunk))
            for chunk in halves:
                chunk.copy_.assert_called_once()
        finally:
            restore()
        self.assertIs(model._mod_scale_shift, original_mod)
        self.assertIs(block.attn.qkv_proj.forward, original_qkv)
        block.norm1.register_forward_hook.return_value.remove.assert_called_once()
