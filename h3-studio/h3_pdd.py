"""Load MiniMax H3 checkpoints with baked video/audio PDD heads in Studio."""
import inspect
import json


def _pdd_layout(header):
    """Check the declared head count against both projections before loading weights."""
    suffix = "video_patch_proj.weight"
    prefix = next((k[:-len(suffix)] for k in header if k.endswith(suffix)), None)
    if prefix is None or prefix + "audio_patch_proj.weight" not in header:
        return None  # Image-only models have a different PDD layout.
    meta = header.get("__metadata__") or {}
    config = json.loads(meta.get("config", "{}"))
    transformer = config.get("transformer", {})
    steps = transformer.get("pdd_steps")
    if steps is None:
        # A headless export can still carry its original inference contract.
        if all(header.get(prefix + f"final_layer.{s}_out.weight", {}).get("shape") ==
               header[prefix + s + "_patch_proj.weight"]["shape"][::-1]
               for s in ("video", "audio")):
            return None
        contract = json.loads(meta.get("source_inference_contract", "{}"))
        steps = contract.get("pdd_steps")
    if type(steps) is not int or steps <= 1:
        return None

    for stream in ("video", "audio"):
        hidden, width = header[prefix + stream + "_patch_proj.weight"]["shape"]
        key = prefix + "final_layer." + stream + "_out."
        rows = width * steps
        if (header.get(key + "weight", {}).get("shape") != [rows, hidden]
                or header.get(key + "bias", {}).get("shape") != [rows]):
            raise ValueError(f"H3 {stream} output does not match {steps} PDD heads "
                             f"(expected weight [{rows}, {hidden}] and bias [{rows}]).")
    return prefix, steps


def _load_pdd(path, options, prefix, steps, disable_dynamic=False):
    import comfy.sd
    import comfy.utils
    from comfy.ldm.minimax import model as h3

    native = "pdd_steps" in inspect.signature(h3.MiniMaxH3Model.__init__).parameters
    if not native and not hasattr(h3, "_pdd_head"):
        raise RuntimeError("This ComfyUI build lacks H3 PDD sampling. Update ComfyUI and restart Studio.")

    weights, meta = comfy.utils.load_torch_file(path, return_metadata=True)
    config = json.loads(meta.get("config", "{}"))
    config.setdefault("transformer", {})["pdd_steps"] = steps
    meta = dict(meta, config=json.dumps(config))

    # Older Colab builds support PDD at sampling time but construct single-head
    # Linear modules. Load head zero first, then attach the complete banks before
    # caching. Their forward computes the count as weight rows / out_features.
    banks = {}
    if not native:
        for stream in ("video_out", "audio_out"):
            for param in ("weight", "bias"):
                key = prefix + f"final_layer.{stream}.{param}"
                tensor = banks[stream, param] = weights[key]
                weights[key] = tensor[:tensor.shape[0] // steps]

    patcher = comfy.sd.load_diffusion_model_state_dict(
        weights, model_options=options, metadata=meta, disable_dynamic=disable_dynamic)
    if patcher is None:
        raise RuntimeError(f"ComfyUI could not detect the H3 PDD model in {path}")
    layer = patcher.model.diffusion_model.final_layer
    for (stream, param), tensor in banks.items():
        head = getattr(layer, stream)
        comfy.utils.set_attr_param(head, param, tensor.to(getattr(head, param)))
    if banks:
        patcher.size = 0  # Recalculate residency with all heads attached.
    # ComfyUI can recreate the patcher for device changes and deep clones.
    patcher.cached_patcher_init = (_load_pdd, (path, options, prefix, steps))
    return patcher


def load_h3_unet(unet, weight_dtype, call, log):
    import comfy.utils
    import folder_paths
    import torch

    if str(unet).lower().endswith(".safetensors"):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet)
        raw = comfy.utils.safetensors_header(path)
        if raw and b"pdd_steps" in raw:
            layout = _pdd_layout(json.loads(raw))
            if layout:
                prefix, steps = layout
                # Mirror UNETLoader's weight choices for the state-dict API.
                options = {}
                if weight_dtype in ("fp8_e4m3fn", "fp8_e4m3fn_fast"):
                    options["dtype"] = torch.float8_e4m3fn
                    if weight_dtype == "fp8_e4m3fn_fast":
                        options["fp8_optimizations"] = True
                elif weight_dtype == "fp8_e5m2":
                    options["dtype"] = torch.float8_e5m2
                patcher = _load_pdd(path, options, prefix, steps)
                log(f"  ✓ H3 PDD loaded {steps} video and audio heads")
                return patcher
    return call("UNETLoader", unet_name=unet, weight_dtype=weight_dtype)[0]
