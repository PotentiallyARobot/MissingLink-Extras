"""Exercise the Colab Studio model cache without loading ComfyUI or CUDA."""
import ast
from pathlib import Path
import unittest
from unittest.mock import Mock


class GGUFLoaderTests(unittest.TestCase):
    def test_model_output_is_cached_and_cloned_per_job(self):
        for filename in ("h3_studio_3.py", "h3_studio_l40s.py"):
            path = Path(__file__).with_name(filename)
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            node = next(n for n in ast.walk(tree)
                        if isinstance(n, ast.FunctionDef) and n.name == "get_models")
            scope = dict(ACTION_STRENGTH=1, LIGHTNING_STRENGTH=1, MEDIUM8_STRENGTH=1,
                         TAOMATE_STRENGTH=1, MOTION8_FILE="motion", TEXT_ENCODER_FILE="text",
                         PROG={}, log=Mock(), _l40s_cache_encoder=Mock(),
                         _apply_lora_checked=lambda model, *args: (model, None))
            exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), scope)
            for loader in ("UnetLoaderGGUFDynamicVRAM", "UnetLoaderGGUF"):
                for with_name in (False, True):
                    with self.subTest(script=filename, loader=loader, with_name=with_name):
                        base = Mock()
                        base.clone.side_effect = [object(), object()]
                        outputs = (base, "h3.gguf") if with_name else (base,)
                        call = Mock(side_effect=[outputs, ("clip",), ("vae",), ("audio",)])
                        scope.update(N={loader: object()}, CACHE={}, call=call)
                        first, second = [scope["get_models"]("default", None, 0, unet="h3.gguf")
                                         for _ in range(2)]
                        self.assertEqual(call.call_args_list[0].args, (loader,))
                        self.assertEqual(call.call_count, 4)
                        self.assertIs(scope["CACHE"]["base"], base)
                        self.assertIsNot(first[0], second[0])
                        self.assertEqual(first[1:], ("clip", "vae", "audio", "none"))


if __name__ == "__main__":
    unittest.main()
