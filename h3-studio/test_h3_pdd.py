"""Checkpoint metadata and bank reload tests. No CUDA or ComfyUI installation needed."""
import json
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from h3_pdd import _pdd_layout, load_h3_unet

try:
    import torch
except ImportError:
    torch = None


def header(steps=32, prefix="", hidden=5376):
    data = {"__metadata__": {
        "config": json.dumps({"transformer": {"latents_dim": 24, "audio_latents_dim": 32}}),
        "source_inference_contract": json.dumps({"num_inference_steps": 8, "pdd_steps": steps}),
    }}
    for stream, width in (("video", 96), ("audio", 32)):
        data[prefix + stream + "_patch_proj.weight"] = {"shape": [hidden, width]}
        key = prefix + "final_layer." + stream + "_out."
        data[key + "weight"] = {"shape": [steps * width, hidden]}
        data[key + "bias"] = {"shape": [steps * width]}
    return data


class LayoutTests(unittest.TestCase):
    def test_beta7_fix1_contract_is_independent_of_sampler_steps(self):
        self.assertEqual(_pdd_layout(header()), ("", 32))

    def test_native_count_takes_priority_over_source_contract(self):
        data = header(4, "model.diffusion_model.")
        data["__metadata__"].update(config='{"transformer":{"pdd_steps":4}}',
                                    source_inference_contract='{"pdd_steps":32}')
        self.assertEqual(_pdd_layout(data), ("model.diffusion_model.", 4))

    def test_ordinary_and_image_only_checkpoints_are_ignored(self):
        data = header(1)
        data["__metadata__"]["source_inference_contract"] = '{"pdd_steps":32}'
        self.assertIsNone(_pdd_layout(data))
        data = header()
        del data["audio_patch_proj.weight"]
        self.assertIsNone(_pdd_layout(data))

    def test_conflicting_shapes_fail_before_loading(self):
        for stream in ("video", "audio"):
            for param in ("weight", "bias"):
                data = header()
                data[f"final_layer.{stream}_out.{param}"]["shape"][0] -= 1
                with self.assertRaisesRegex(ValueError, stream):
                    _pdd_layout(data)


@unittest.skipIf(torch is None, "requires PyTorch CPU")
class LoaderTests(unittest.TestCase):
    def test_load_and_recreate_all_heads_on_both_comfy_versions(self):
        class Native:
            def __init__(self, pdd_steps=1):
                pass

        data = header(32, hidden=2)
        original = {k: torch.arange(v["shape"][0] * (2 if k.endswith(".weight") else 1),
                                    dtype=torch.bfloat16).reshape(v["shape"])
                    for k, v in data.items() if k.startswith("final_layer.")}
        meta = data["__metadata__"]
        utils = NS(safetensors_header=lambda path: json.dumps(data).encode(),
                   load_torch_file=lambda path, return_metadata: (original.copy(), meta),
                   set_attr_param=lambda obj, name, val: setattr(obj, name, torch.nn.Parameter(val)))
        dynamic_flags = []

        def load(weights, model_options, metadata, disable_dynamic):
            dynamic_flags.append(disable_dynamic)
            self.assertEqual(model_options, {"dtype": torch.float8_e4m3fn, "fp8_optimizations": True})
            config = json.loads(metadata["config"])["transformer"]
            self.assertEqual(config["pdd_steps"], 32)
            self.assertEqual(config["latents_dim"], 24)
            count = config["pdd_steps"] if native else 1
            layer = torch.nn.Module()
            layer.video_out = torch.nn.Linear(2, 96 * count)
            layer.audio_out = torch.nn.Linear(2, 32 * count)
            layer.load_state_dict({k.split(".", 1)[1]: v for k, v in weights.items()})
            return NS(model=NS(diffusion_model=NS(final_layer=layer)))

        sd = NS(load_diffusion_model_state_dict=load)
        h3 = NS(_pdd_head=object())
        modules = {"comfy": NS(utils=utils, sd=sd), "comfy.utils": utils, "comfy.sd": sd,
                   "comfy.ldm.minimax": NS(model=h3),
                   "folder_paths": NS(get_full_path_or_raise=lambda _, name: name)}
        with patch.dict(sys.modules, modules):
            call = Mock(return_value=("standard",))
            for native in (False, True):
                h3.MiniMaxH3Model = Native if native else object
                model = load_h3_unet("test.safetensors", "fp8_e4m3fn_fast", call, Mock())
                factory, args = model.cached_patcher_init
                for loaded in (model, factory(*args, disable_dynamic=True)):
                    layer = loaded.model.diffusion_model.final_layer
                    self.assertEqual(layer.video_out.out_features, 3072 if native else 96)
                    for k, v in layer.state_dict().items():
                        self.assertTrue(torch.equal(v, original["final_layer." + k].float()))
            call.assert_not_called()
            self.assertEqual(dynamic_flags, [False, True, False, True])
            self.assertNotIn("pdd_steps", meta["config"])
            utils.safetensors_header = lambda path: b'{}'
            self.assertEqual(load_h3_unet("stock.safetensors", "default", call, Mock()), "standard")
            call.assert_called_once_with("UNETLoader", unet_name="stock.safetensors", weight_dtype="default")


if __name__ == "__main__":
    unittest.main()
