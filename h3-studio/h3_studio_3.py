# ======================================================================
# MiniMax H3 · FAST-START UI · BLACKWELL SM120 + A100 80/40GB + T4/16GB LOW-VRAM
# One Colab cell. No prior app cell required.
# PERFORMANCE UPDATE v20:
# - Sage is the forced production attention backend and MUST come from the MissingLink prebuilt SM120 wheel.
# - Includes CUDA/comfy-kitchen ConvRot fast-path audit.
# - Does NOT replace PyTorch inside a live Comfy runtime. If this cell reports CUDA <13,
#   compare against a fresh cu130+ runtime rather than hot-swapping torch underneath Comfy.
# - User-provided Hugging Face base models are supported with live download progress.
# - Fast-start defers optional accelerator downloads, but the active base model is preloaded to GPU before the UI opens.
#
#
# Colab Secrets / optional integrations:
#   MISSING_LINK_TOKEN - required; accepts a free Google-verified Notebook code or paid MissingLink API key.
#                        New users can sign in at https://missinglink.build/notebook-signin — no card required.
#   HF_TOKEN           - optional; adds private/gated Hugging Face downloads. Public HF works without it.
#   CIVITAI_API_KEY    - optional; adds authenticated/gated CivitAI downloads. Public CivitAI works anonymously.
#   OPENAI_API_KEY     - optional; enables Auto Prompt plus GPT-powered Story Director / Next Scene features.
# Free Google-verified users get 15 H3 generation dispatches; Notebook Pro members are unlimited.
# SageAttention is never built from source in this UI cell; Blackwell requires the MissingLink wheel.
#
# It auto-detects the GPU. Blackwell keeps the existing CU130/Sage resident path;
# T4 / <=18.5 GiB cards use a Q4_0 GGUF DiT + LOW_VRAM / Dynamic VRAM path.
# A100 80GB uses the full-quality stack with full-card residency when budget permits.
# A100 40GB uses the same quality DiT with the smaller official Qwen3-VL encoder
# and an explicit TE→DiT→VAE handoff so the active stage stays below 40GB.
# It downloads the matching H3 stack and conditions with profile-specific residency,
# generates a native ~7.29 s H3 clip, and retimes only ~4.17% to an
# exact 7.00-second final MP4 so motion remains natural.
# ======================================================================

# ============================================================================
#  Standalone MiniMax Studio — one cell, pure Python.
#
#  ComfyUI is imported as a LIBRARY. No server, no graph JSON, no object_info,
#  no frontend. Node classes are called as ordinary Python functions:
#
#    UNETLoader -> MiniMaxH3SigmaShift -> MiniMaxH3ImageToVideo -> BasicGuider
#    -> SamplerCustomAdvanced -> VAEDecode + VAEDecodeAudio -> CreateVideo
#
#  Weights: Comfy-Org pruned int8 convrot (~44 GB).
#  Runtime: RTX PRO 6000 Blackwell 96GB + High-RAM. SM120 dense-attention autotune: SageAttention 2.2 vs SDPA.
#
#  LICENSE: MiniMax H3 Community License, territory clause.
#           https://platform.minimax.io/h3-license
# ============================================================================

COMFY_DIR = "/content/ComfyUI"
UI_PORT   = 7860

# Built-in checkpoint configuration. The official MiniMax H3 weights are the default
# built-in model profiles exposed by this studio. Optional acceleration LoRAs
# remain available and are downloaded lazily on first use.
FAST_STARTUP = os.environ.get("H3_FAST_STARTUP", "1").strip().lower() not in {"0", "false", "no", "off"} if "os" in globals() else True
DIT_CHOICE = "stock_quality"
FALLBACK_DIT_FILE = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
REF2VA_DIT_FILE = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
REF2VA_DIT_GIB = 19.53

# Automatic low-VRAM leg.
T4_LOWVRAM_MAX_GIB = 18.5
T4_RESERVE_VRAM_GIB = 2.0
T4_DIT_REPO = "molbal/MiniMax-H3-GGUF"
T4_DIT_FILE = "minimax_h3_fl2va_pruned_fp8_Q4_0.gguf"
T4_DIT_SHA256 = "50891b806d6d700f4f20931791ca42a083dd9148609838268ccdc782bf899c1c"
T4_DIT_GIB = 10.62
T4_TEXT_ENCODER_FILE = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
T4_TEXT_ENCODER_GIB = 14.61

# A100 profiles.
A100_80_MIN_GIB = 60.0
A100_80_RESERVE_VRAM_GIB = 8.0
A100_40_RESERVE_VRAM_GIB = 5.0
A100_40_TEXT_ENCODER_FILE = T4_TEXT_ENCODER_FILE
A100_40_TEXT_ENCODER_GIB = T4_TEXT_ENCODER_GIB

DITS = {
    "stock_quality": ("Comfy-Org/MiniMax-H3", "diffusion_models", FALLBACK_DIT_FILE),
}

# Compatibility sentinels for old saved payloads. They are never exposed or installed.
USING_EROS_MAX = False
USING_REDMIX = False
EROS_MAX_FILE = "__legacy_disabled_checkpoint__.safetensors"
EROS_MAX_REPO = ""
EROS_MAX_SHA256 = ""
EROS_MAX_GIB = 19.53
REDMIX_FILE = "__legacy_disabled_checkpoint_2__.safetensors"
REDMIX_FILE_ALIASES = [REDMIX_FILE]
REDMIX_GIB = 19.53
REDMIX_VERSION = 0
REDMIX_MODEL_ID = 0
REDMIX_SHA256 = ""
REDMIX_PAGE_URL = ""
REDMIX_DIRECT_URL_SECRET = ""
REDMIX_LOCAL_PATH_SECRET = ""
CIVITAI_COOKIE_SECRET = ""
REQUIRE_REDMIX = False
LEGACY_DISABLED_LORA_FILE = "__legacy_disabled_lora__.safetensors"
LEGACY_DISABLED_LORA_STRENGTH = 0.0
LEGACY_DISABLED_LORA_VERSION = 0
LEGACY_DISABLED_LORA_SHA256 = ""

# Optional acceleration LoRAs.
LIGHTNING_REPO = "drbaph/MiniMax-H3-Turbo-Lora-ComfyUI"
LIGHTNING_FILE = "minimax_h3_fl2v_turbo_4step_v1.1_768p_comfyui_resized_avg_rank_64_bf16.safetensors"
REF2VA_LIGHTNING_REPO = "Comfy-Org/MiniMax-H3"
REF2VA_LIGHTNING_FILE = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
LIGHTNING_STRENGTH = 1.0
LIGHTNING_DEFAULT = True
LIGHTNING_STEPS = 4
LIGHTNING_SHIFT_VIDEO = 6.0
LIGHTNING_SHIFT_AUDIO = 3.0

# Official LightX2V 8-step accelerators used by the MEDIUM quality preset.
# FL2V 768p recommendation: 8 steps, Euler/Simple, video shift 6, audio shift 3.
# Ref2V 768p recommendation: 8 steps, Euler/Simple, video shift 12, audio shift 3.
MEDIUM8_REPO = "lightx2v/Minimax-h3-Turbo"
MEDIUM8_FILE = "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
MEDIUM8_REF2VA_FILE = "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
MEDIUM8_STRENGTH = 1.0
MEDIUM8_STEPS = 8
MEDIUM8_SHIFT_VIDEO = 6.0
MEDIUM8_REF2VA_SHIFT_VIDEO = 12.0
MEDIUM8_SHIFT_AUDIO = 3.0

# Legacy TaoMate constants remain only for old saved payload compatibility.
TAOMATE_REPO = "Asirus/TaoMate_H3_3_Step_LoRA"
TAOMATE_FILE = "taomate_h3_3step_MAXQUALITY_bf16.safetensors"
TAOMATE_STRENGTH = 1.0
TAOMATE_STEPS = 3
TAOMATE_SHIFT_VIDEO = 10.0
TAOMATE_SHIFT_AUDIO = 3.0

# rzgar MiniMax-H3 FL2V 8-Step Motion Enhancer.
MOTION8_REPO = "rzgar/minimax-h3_fl2v_8Step_motion_enhancer"
MOTION8_FILE = "minimax-h3_fl2v_8Step_motion_enhancer.safetensors"
MOTION8_STRENGTH = 1.0

# rehan-fal MiniMax H3 360° equirectangular creative LoRA.
# It is intentionally OFF at startup and downloaded lazily only when enabled.
EQUIRECT360_REPO = "rehan-fal/minimax-h3-360-equirect-lora"
EQUIRECT360_FILE = "h3-360-equirect-lora-v1.safetensors"
EQUIRECT360_DEFAULT_STRENGTH = 0.0
EQUIRECT360_ON_STRENGTH = 0.75

# rehan-fal MiniMax H3 VR180 stereoscopic side-by-side creative LoRA.
# Like the 360 LoRA, it is OFF at startup and downloaded only on first enable.
VR180SBS_REPO = "rehan-fal/minimax-h3-vr180-sbs-lora"
VR180SBS_FILE = "h3-vr180-sbs-lora-v2.safetensors"
VR180SBS_DEFAULT_STRENGTH = 0.0
VR180SBS_ON_STRENGTH = 1.0

# Projection LoRAs render at H3's native 768P 21:9 bucket, then optionally ship
# 2K/4K delivery files through a post-export packaging step.
PROJECTION_DELIVERY_DEFAULT = "4k"
PROJECTION_DELIVERY_MODES = {"native", "2k", "4k"}
PROJECTION_DELIVERY_TARGETS = {
    "2k": (2048, 1024),
    "4k": (4096, 2048),
}

# No built-in specialty catalog is configured.
SPECIALTY_LORA_PRESETS = []
SPECIALTY_LORA_STATES = []
ACTION_LABEL = "Optional LoRA"
ACTION_MODEL_ID = 0
ACTION_REQUESTED_VERSION_ID = 0
ACTION_LINKED_VERSION = 0
ACTION_SOURCE_PAGE = ""
ACTION_STRENGTH = 1.0
ACTION_DEFAULT = False
ACTION_META = {}
ACTION_PATH = None
ACTION_FILE = None
ACTION_AVAILABLE = False

# H3 video is modeled at 24 fps and the latent/VAE length must be 17*n+5.
# The node accepts up to 3600 frames; the largest legal grid value <=3600 is 3592.
MODEL_FPS = 24.0
MIN_FRAMES = 5
MAX_FRAMES = 3592

# cloudflared is off by default — Cloudflare's quick-tunnel API has been
# refusing registrations. Colab's own iframe/window transport is used instead.
TUNNEL_FALLBACK = False

# Blackwell memory policy. The full RTX PRO 6000 has enough VRAM for the ~50 GiB
# active H3 stack plus large activation/workspace headroom. Keep a real reserve for
# decode and temporary carriers. Partitioned SM120 cards fall back to NORMAL_VRAM.
RESERVE_VRAM = 8.0
LOWVRAM      = False
BLACKWELL_FULL_CARD_MIN_GIB = 80.0

# Blackwell attention/runtime optimization. Dense/fallback attention is benchmarked
# on the actual SM120 GPU before ComfyUI imports its attention aliases. H3 sparse
# attention is separate and auto-prefers the shipped native Kitchen SM120 backend.
AUTO_OPTIMIZE_ATTENTION = True
SAGEATTN_VERSION = "2.2.0"
ATTN_BENCH_SEQ = 8192
ATTN_BENCH_HEADS = 24
ATTN_BENCH_DIM = 128

# V86 quality-first conditioning encoder. Use the official CUDA13-friendly
# INT8 ConvRot Qwen3-VL-32B instead of the much more aggressively quantized
# NVFP4/AWQ encoder. On a full 96GB Blackwell the INT8 TE + DiT + both VAEs remain warm.
TEXT_ENCODER_FILE = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
TEXT_ENCODER_GIB  = 25.24   # ~27.1 GB decimal published size
REDMIX_GIB        = 19.53   # ~20.97 GB decimal on disk
VIDEO_VAE_GIB     = 4.85
AUDIO_VAE_GIB     = 0.57
# ───────────────────────────────────────────────────────────────────────────

# ======================================================================
# CU130 BOOTSTRAP · V86-BW1 · BLACKWELL SM120 · NO VENV / NO ENSUREPIP
# ======================================================================
# Colab's current /usr/bin/python3 can have a broken ensurepip path, which makes
# `python -m venv` fail before the environment even exists. V86 avoids venv
# completely. It installs the cu130 stack into a private --target directory and
# launches a clean child interpreter with that directory first on PYTHONPATH.
import os as _os, sys as _sys, subprocess as _sp, pathlib as _pl, shutil as _shutil, re as _re, textwrap as _textwrap, threading as _threading
FAST_STARTUP = _os.environ.get("H3_FAST_STARTUP", "1").strip().lower() not in {"0", "false", "no", "off"}

# ======================================================================
# OUTPUT STORAGE BOOTSTRAP · UI CHOOSES PERSISTENCE
# ======================================================================
# The Studio no longer blocks notebook startup with an input() prompt. In Colab it
# starts on fast temporary /content storage, and the browser UI exposes the actual
# Local ↔ Google Drive choice. Automation can still force a mode with:
#   H3_OUTPUT_STORAGE=drive|local
#   H3_OUTPUT_DIR=/custom/path          (takes precedence over the default path)
# ======================================================================
def _configure_output_storage_parent():
    if _os.environ.get("H3_CU130_CHILD") == "1":
        return

    explicit_dir = (_os.environ.get("H3_OUTPUT_DIR") or "").strip()
    explicit_mode = (_os.environ.get("H3_OUTPUT_STORAGE") or "").strip().lower()
    if explicit_dir:
        target = _pl.Path(explicit_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        mode = explicit_mode if explicit_mode in {"drive", "local", "persistent"} else "persistent"
        _os.environ["H3_OUTPUT_STORAGE"] = mode
        _os.environ["H3_OUTPUT_PERSISTENT"] = "1" if mode in {"drive", "persistent"} else "0"
        _os.environ.setdefault("H3_OUTPUT_LABEL", str(target))
        print(f"✓ H3 output directory override -> {target}", flush=True)
        return

    try:
        import google.colab  # noqa: F401
        in_colab = True
    except Exception:
        in_colab = False

    if not in_colab:
        _os.environ["H3_OUTPUT_STORAGE"] = "local"
        _os.environ["H3_OUTPUT_PERSISTENT"] = "0"
        _os.environ["H3_OUTPUT_DIR"] = "/content/h3_out"
        _os.environ["H3_OUTPUT_LABEL"] = "local runtime · /content/h3_out"
        return

    # Explicit automation may still request Drive before the UI opens. Normal human
    # launches intentionally stay local until the user chooses storage in the Studio.
    if explicit_mode == "drive":
        try:
            from google.colab import drive as _gdrive
            _gdrive.mount("/content/drive", force_remount=False)
            drive_root = None
            for cand in (_pl.Path("/content/drive/MyDrive"), _pl.Path("/content/drive/My Drive")):
                if cand.is_dir():
                    drive_root = cand
                    break
            if drive_root is None:
                raise RuntimeError("Google Drive mounted, but MyDrive could not be located")
            target = drive_root / "MissingLink" / "MiniMax_H3_Studio" / "outputs"
            target.mkdir(parents=True, exist_ok=True)
            _os.environ["H3_OUTPUT_STORAGE"] = "drive"
            _os.environ["H3_OUTPUT_PERSISTENT"] = "1"
            _os.environ["H3_OUTPUT_DIR"] = str(target)
            _os.environ["H3_OUTPUT_LABEL"] = "Google Drive · MyDrive/MissingLink/MiniMax_H3_Studio/outputs"
            print(f"✓ Persistent H3 outputs enabled by H3_OUTPUT_STORAGE -> {target}", flush=True)
            return
        except Exception as exc:
            print(f"⚠ Explicit Google Drive output setup failed: {type(exc).__name__}: {exc}", flush=True)
            print("  Starting on temporary local storage; choose/fix Drive from the Studio UI.", flush=True)

    _os.environ["H3_OUTPUT_STORAGE"] = "local"
    _os.environ["H3_OUTPUT_PERSISTENT"] = "0"
    _os.environ["H3_OUTPUT_DIR"] = "/content/h3_out"
    _os.environ["H3_OUTPUT_LABEL"] = "temporary local runtime · /content/h3_out"

_configure_output_storage_parent()

# Parent-kernel bridge for UI-triggered Google Drive mounting. Blackwell runs the
# Flask Studio in an isolated child interpreter, but Drive authorization belongs to
# the actual Colab kernel. The child drops a tiny request file; this daemon performs
# the mount in the parent process and returns only success/error metadata.
H3_DRIVE_BRIDGE_REQUEST = "/content/.h3_drive_mount_request.json"
H3_DRIVE_BRIDGE_RESPONSE = "/content/.h3_drive_mount_response.json"

def _start_drive_mount_bridge_parent():
    if _os.environ.get("H3_CU130_CHILD") == "1":
        return
    try:
        import google.colab  # noqa: F401
    except Exception:
        return
    if _os.environ.get("H3_DRIVE_BRIDGE_PARENT_PID") == str(_os.getpid()):
        return
    _os.environ["H3_DRIVE_BRIDGE_PARENT_PID"] = str(_os.getpid())

    def _bridge_loop():
        import json as _bridge_json, time as _bridge_time
        req = _pl.Path(H3_DRIVE_BRIDGE_REQUEST)
        resp = _pl.Path(H3_DRIVE_BRIDGE_RESPONSE)
        while True:
            if not req.exists():
                _bridge_time.sleep(0.35)
                continue
            payload = {}
            try:
                payload = _bridge_json.loads(req.read_text())
            except Exception:
                payload = {}
            try:
                req.unlink(missing_ok=True)
            except Exception:
                pass
            rid = str(payload.get("id") or "")
            result = {"id": rid, "ok": False, "error": ""}
            try:
                from google.colab import drive as _gdrive
                _gdrive.mount("/content/drive", force_remount=False)
                roots = [x for x in ("/content/drive/MyDrive", "/content/drive/My Drive") if _pl.Path(x).is_dir()]
                if not roots:
                    raise RuntimeError("Google Drive mounted, but MyDrive could not be located")
                result["ok"] = True
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
            try:
                tmp = _pl.Path(str(resp) + ".tmp")
                tmp.write_text(_bridge_json.dumps(result))
                _os.replace(tmp, resp)
            except Exception:
                pass

    _threading.Thread(target=_bridge_loop, daemon=True, name="h3-drive-mount-bridge").start()

_start_drive_mount_bridge_parent()

# ======================================================================
# MISSINGLINK NOTEBOOK ACCESS · Google identity + 15 free H3 generations
# ======================================================================
# MISSING_LINK_TOKEN may be either:
#   1) an opaque `mls_...` starter code issued after MissingLink verifies a real
#      Gmail identity through Google OAuth, or
#   2) a paid/legacy MissingLink API key.
# The starter code can be rotated, but its free-generation ledger remains tied to
# the same verified MissingLink/Google user id.
#
# Free H3 usage is counted server-side against a stable MissingLink/Google user id
# through /api/notebook/render. Reopening Colab does not reset it. H3 has its own
# fifteen-generation allowance; the older Wan/LTX notebook allowance remains separate.
#
# Rich UI telemetry is sent to /api/activity. Arbitrary prompt text is NOT sent to
# product_activity; generation telemetry records prompt length plus settings/results.
MISSING_LINK_BASE_URL = (_os.environ.get("MISSING_LINK_BASE_URL") or
                         "https://missinglink.build").rstrip("/")
MISSING_LINK_NOTEBOOK_ME_URL = MISSING_LINK_BASE_URL + "/api/notebook/me?engine=h3"
MISSING_LINK_NOTEBOOK_RENDER_URL = MISSING_LINK_BASE_URL + "/api/notebook/render"
MISSING_LINK_ACTIVITY_URL = MISSING_LINK_BASE_URL + "/api/activity"
MISSING_LINK_AUTH_URL = (_os.environ.get("MISSING_LINK_AUTH_URL") or
                         MISSING_LINK_BASE_URL + "/api/cache-token").strip()
MISSING_LINK_SIGNIN_URL = (
    MISSING_LINK_BASE_URL +
    "/get-token?source=h3-studio&model=minimax-h3&placement=free-access"
)
MISSING_LINK_UPGRADE_URL = (
    MISSING_LINK_BASE_URL +
    "/notebook-pro/start?source=h3-studio&model=minimax-h3&placement=free-limit"
)
# Compatibility alias for older UI paths below.
MISSING_LINK_TRIAL_URL = MISSING_LINK_SIGNIN_URL
H3_FREE_RENDER_LIMIT = 15
MISSING_LINK_AUTH_TTL_SEC = 120.0
ML_DESIGN_VERSION = "h3-studio-2026-09-20-free15-subscribe-cta-v2"

import hashlib as _ml_hashlib
import json as _ml_json
import threading as _ml_threading
import time as _ml_time
import urllib.error as _ml_urlerr
import urllib.request as _ml_urlreq
import uuid as _ml_uuid

ML_TELEMETRY_SESSION_ID = "h3_" + _ml_uuid.uuid4().hex
_ML_AUTH_STATE = {
    "ok": False, "checked": 0.0, "error": "not checked",
    "member": False, "email": "", "used": 0,
    "free_limit": H3_FREE_RENDER_LIMIT, "server_free_limit": None,
    "remaining": H3_FREE_RENDER_LIMIT, "access_mode": "",
}
_ML_TELEMETRY_VISITOR_ID = None
_ML_AUTH_CHECK_LOCK = _ml_threading.Lock()

def _read_missinglink_token():
    token = (_os.environ.get("MISSING_LINK_TOKEN") or "").strip()
    if not token:
        try:
            from google.colab import userdata as _ml_userdata
            token = (_ml_userdata.get("MISSING_LINK_TOKEN") or "").strip()
        except Exception:
            token = ""
    if token:
        _os.environ["MISSING_LINK_TOKEN"] = token
    return token

def _ml_token_fingerprint(token=None):
    global _ML_TELEMETRY_VISITOR_ID
    if _ML_TELEMETRY_VISITOR_ID:
        return _ML_TELEMETRY_VISITOR_ID
    tok = token or _read_missinglink_token()
    if tok:
        _ML_TELEMETRY_VISITOR_ID = "h3tok_" + _ml_hashlib.sha256(
            tok.encode("utf-8", "ignore")
        ).hexdigest()[:20]
    else:
        _ML_TELEMETRY_VISITOR_ID = "h3anon_" + _ml_uuid.uuid4().hex[:20]
    return _ML_TELEMETRY_VISITOR_ID

def _ml_headers(token=None, *, json_body=False):
    tok = token or _read_missinglink_token()
    headers = {"Accept": "application/json", "User-Agent": "MissingLink-H3-Notebook/15free"}
    if tok:
        # Starter codes and paid API keys are accepted by the Notebook API.
        # Sending both headers preserves compatibility with existing paid tokens.
        headers["Authorization"] = "Bearer " + tok
        headers["x-api-key"] = tok
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers

def _ml_json_request(url, *, method="GET", body=None, timeout=15):
    data = None
    headers = _ml_headers(json_body=body is not None)
    if body is not None:
        data = _ml_json.dumps(body, separators=(",", ":")).encode("utf-8")
    req = _ml_urlreq.Request(url, data=data, headers=headers, method=method)
    with _ml_urlreq.urlopen(req, timeout=timeout) as resp:
        status = int(getattr(resp, "status", 200) or 200)
        raw = resp.read(262144)
    try:
        payload = _ml_json.loads(raw.decode("utf-8", "replace")) if raw else {}
    except Exception:
        payload = {}
    return status, payload

def _ml_public_access_state():
    return {
        "ok": bool(_ML_AUTH_STATE.get("ok")),
        "member": bool(_ML_AUTH_STATE.get("member")),
        "email": str(_ML_AUTH_STATE.get("email") or ""),
        "used": int(_ML_AUTH_STATE.get("used") or 0),
        "free_limit": H3_FREE_RENDER_LIMIT,
        "server_free_limit": _ML_AUTH_STATE.get("server_free_limit"),
        "remaining": int(_ML_AUTH_STATE.get("remaining") if _ML_AUTH_STATE.get("remaining") is not None else H3_FREE_RENDER_LIMIT),
        "access_mode": str(_ML_AUTH_STATE.get("access_mode") or ""),
        "upgrade_url": MISSING_LINK_UPGRADE_URL,
        "signin_url": MISSING_LINK_SIGNIN_URL,
        "telemetry_session_id": ML_TELEMETRY_SESSION_ID,
        "design_version": ML_DESIGN_VERSION,
    }

def _ml_apply_notebook_state(data):
    member = bool(data.get("member"))
    try:
        used = max(0, int(data.get("used") or 0))
    except Exception:
        used = 0
    try:
        server_limit = int(data.get("free_limit")) if data.get("free_limit") is not None else None
    except Exception:
        server_limit = None
    _ML_AUTH_STATE.update(
        ok=True, checked=_ml_time.monotonic(), error="", member=member,
        email=str(data.get("email") or ""), used=used,
        free_limit=H3_FREE_RENDER_LIMIT, server_free_limit=server_limit,
        remaining=(-1 if member else max(0, H3_FREE_RENDER_LIMIT - used)),
        access_mode=("gmail_starter" if data.get("starter") else ("notebook_google" if data.get("email") else "notebook_token")),
    )

def _validate_missinglink_token(*, force=False):
    # Coalesce concurrent panel polls; cache failures briefly without granting access.
    with _ML_AUTH_CHECK_LOCK:
        age = _ml_time.monotonic() - float(_ML_AUTH_STATE.get("checked") or 0.0)
        if not force and _ML_AUTH_STATE.get("checked") and age < 10:
            return bool(_ML_AUTH_STATE.get("ok")), str(_ML_AUTH_STATE.get("error") or "")
        result = _validate_missinglink_token_uncached(force=force)
        if not result[0]:
            _ML_AUTH_STATE["checked"] = _ml_time.monotonic()
        return result

def _validate_missinglink_token_uncached(*, force=False):
    """Validate Notebook identity/API key without consuming a generation."""
    now = _ml_time.monotonic()
    if (not force and _ML_AUTH_STATE.get("ok") and
            now - float(_ML_AUTH_STATE.get("checked") or 0.0) < MISSING_LINK_AUTH_TTL_SEC):
        return True, ""
    token = _read_missinglink_token()
    if not token:
        msg = (
            "MISSING_LINK_TOKEN is not set. Get your free MissingLink starter code at " + MISSING_LINK_SIGNIN_URL +
            ", then copy that code into Colab Secrets as MISSING_LINK_TOKEN, "
            "enable notebook access, then rerun this cell."
        )
        _ML_AUTH_STATE.update(ok=False, checked=now, error=msg)
        return False, msg
    notebook_error = ""
    try:
        status, data = _ml_json_request(MISSING_LINK_NOTEBOOK_ME_URL, timeout=15)
        if 200 <= status < 300 and data.get("ok") is True:
            _ml_apply_notebook_state(data)
            _ml_token_fingerprint(token)
            return True, ""
        notebook_error = "Notebook identity was rejected."
    except _ml_urlerr.HTTPError as e:
        try:
            _body = e.read(4096).decode("utf-8", "replace")
            try:
                _err = _ml_json.loads(_body)
                _detail = str(_err.get("detail") or _err.get("error") or "").strip()
            except Exception:
                _detail = _body.strip()
        except Exception:
            _detail = ""
        notebook_error = f"Notebook identity was rejected (HTTP {e.code})"
        if _detail:
            notebook_error += f": {_detail[:240]}"
        notebook_error += "."
    except Exception as e:
        notebook_error = f"Notebook identity check failed: {type(e).__name__}: {e}"
    # Compatibility for paid API keys on older deployments.
    try:
        status, data = _ml_json_request(MISSING_LINK_AUTH_URL, timeout=15)
        if 200 <= status < 300 and data.get("ok") is True:
            _ML_AUTH_STATE.update(
                ok=True, checked=now, error="", member=True, email="", used=0,
                free_limit=H3_FREE_RENDER_LIMIT, server_free_limit=None,
                remaining=-1, access_mode="legacy_paid_api_key",
            )
            _ml_token_fingerprint(token)
            return True, ""
    except Exception:
        pass
    _ML_AUTH_STATE.update(ok=False, checked=now, error=notebook_error)
    return False, notebook_error

def _ml_generation_meta(p=None, *, origin="generate", jid=None, extra=None):
    p = dict(p or {})
    def _num(name, cast=float):
        try:
            v = p.get(name)
            return cast(v) if v is not None and str(v) != "" else None
        except Exception:
            return None
    raw_loras = p.get("extra_loras") or []
    loras = []
    for item in raw_loras[:12] if isinstance(raw_loras, (list, tuple)) else []:
        try:
            name, strength = item
            loras.append({"name": _os.path.basename(str(name))[:160], "strength": round(float(strength), 4)})
        except Exception:
            continue
    meta = {
        "runtime_session_id": ML_TELEMETRY_SESSION_ID, "origin": origin, "job_id": jid,
        "gpu_profile": str(_os.environ.get("H3_GPU_PROFILE") or "")[:80],
        "member": bool(_ML_AUTH_STATE.get("member")),
        "free_used": int(_ML_AUTH_STATE.get("used") or 0),
        "free_limit": H3_FREE_RENDER_LIMIT,
        "free_remaining": int(_ML_AUTH_STATE.get("remaining") if _ML_AUTH_STATE.get("remaining") is not None else H3_FREE_RENDER_LIMIT),
        "prompt_chars": len(str(p.get("prompt") or "")),
        "input_mode": str(p.get("input_mode") or "")[:40],
        "model_profile": str(p.get("model_profile") or "")[:100],
        "unet": _os.path.basename(str(p.get("unet") or ""))[:180],
        "performance_preset": str(p.get("performance_preset") or "")[:40],
        "width": _num("width", int), "height": _num("height", int),
        "duration": _num("duration", float), "frames": _num("frames", int),
        "playback_speed": _num("playback_speed", float), "steps": _num("steps", int),
        "seed": _num("seed", int), "denoise": _num("denoise", float),
        "sampler": str(p.get("sampler_name") or "")[:80],
        "scheduler": str(p.get("scheduler") or "")[:80],
        "weight_dtype": str(p.get("weight_dtype") or "")[:80],
        "sparse_percent": _num("sparse_percent", float),
        "shift_video": _num("shift_video", float), "shift_audio": _num("shift_audio", float),
        "timeline_action": str(p.get("timeline_action") or "")[:40],
        "use_previous_last_frame": str(p.get("use_stage_last") or "0") == "1",
        "has_first_frame": bool(p.get("first_frame")), "has_last_frame": bool(p.get("last_frame")),
        "ref_images": len(p.get("ref_images") or []), "ref_videos": len(p.get("ref_videos") or []),
        "ref_audios": len(p.get("ref_audios") or []), "loras": loras,
    }
    if isinstance(extra, dict):
        for k, v in extra.items():
            if len(meta) >= 60:
                break
            meta[str(k)[:80]] = v
    return meta

def _ml_post_activity(events):
    token = _read_missinglink_token()
    if not token:
        return False
    if isinstance(events, dict):
        events = [events]
    clean = []
    for raw in list(events or [])[:30]:
        if not isinstance(raw, dict) or not raw.get("event"):
            continue
        try:
            active_ms = max(0, min(300000, int(raw.get("active_ms") or 0)))
        except Exception:
            active_ms = 0
        meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
        row = {
            "event": str(raw.get("event") or "")[:64],
            "surface": str(raw.get("surface") or "notebook:h3")[:80],
            "action": str(raw.get("action") or "")[:100] or None,
            "target": str(raw.get("target") or "")[:220] or None,
            "path": "/h3-studio", "design_version": ML_DESIGN_VERSION,
            "active_ms": active_ms, "meta": meta,
        }
        row["meta"].setdefault("runtime_session_id", ML_TELEMETRY_SESSION_ID)
        row["meta"].setdefault("gpu_profile", str(_os.environ.get("H3_GPU_PROFILE") or "")[:80])
        row["meta"].setdefault("member", bool(_ML_AUTH_STATE.get("member")))
        row["meta"].setdefault("free_used", int(_ML_AUTH_STATE.get("used") or 0))
        row["meta"].setdefault("free_remaining", int(_ML_AUTH_STATE.get("remaining") if _ML_AUTH_STATE.get("remaining") is not None else H3_FREE_RENDER_LIMIT))
        clean.append(row)
    if not clean:
        return False
    payload = {
        "session_id": ML_TELEMETRY_SESSION_ID,
        "visitor_id": _ml_token_fingerprint(token),
        "path": "/h3-studio", "design_version": ML_DESIGN_VERSION, "events": clean,
    }
    try:
        status, _ = _ml_json_request(MISSING_LINK_ACTIVITY_URL, method="POST", body=payload, timeout=6)
        return 200 <= status < 300
    except Exception:
        return False

def _ml_telemetry_async(event, *, action="", target="", meta=None, active_ms=0):
    row = {"event": event, "surface": "notebook:h3", "action": action, "target": target,
           "meta": dict(meta or {}), "active_ms": active_ms}
    _ml_threading.Thread(target=lambda: _ml_post_activity([row]), daemon=True, name="h3-telemetry").start()

def _ml_observe(event, **kwargs):
    """New diagnostic hooks must never interrupt setup, generation or HTTP replies."""
    try:
        _ml_telemetry_async(event, **kwargs)
    except Exception:
        pass

def _ml_reserve_generation(p=None, *, origin="generate"):
    """Persist one H3 generation dispatch against this verified identity."""
    ok, error = _validate_missinglink_token(force=True)
    if not ok:
        return False, {"error": error or "MissingLink access required.",
                       "code": "missinglink_auth_required", "signin_url": MISSING_LINK_SIGNIN_URL}
    if not _ML_AUTH_STATE.get("member") and int(_ML_AUTH_STATE.get("used") or 0) >= H3_FREE_RENDER_LIMIT:
        _ml_telemetry_async("notebook_h3_free_limit_reached", action="block", target="generation",
                            meta=_ml_generation_meta(p, origin=origin))
        return False, {"error": f"Your {H3_FREE_RENDER_LIMIT} free H3 generations are used. Upgrade to keep generating.",
                       "code": "free_limit_reached", **_ml_public_access_state()}
    request_body = {
        "engine": "h3", "surface": "h3_studio", "model": "minimax-h3", "origin": origin,
        "runtime_session_id": ML_TELEMETRY_SESSION_ID,
        "settings": _ml_generation_meta(p, origin=origin),
    }
    try:
        status, data = _ml_json_request(MISSING_LINK_NOTEBOOK_RENDER_URL, method="POST", body=request_body, timeout=15)
        if 200 <= status < 300 and data.get("ok") is True:
            _ML_AUTH_STATE["member"] = bool(data.get("member", _ML_AUTH_STATE.get("member")))
            if not _ML_AUTH_STATE.get("member"):
                try:
                    used = max(int(_ML_AUTH_STATE.get("used") or 0) + 1, int(data.get("used") or 0))
                except Exception:
                    used = int(_ML_AUTH_STATE.get("used") or 0) + 1
                _ML_AUTH_STATE["used"] = used
                _ML_AUTH_STATE["remaining"] = max(0, H3_FREE_RENDER_LIMIT - used)
            else:
                _ML_AUTH_STATE["remaining"] = -1
            _ML_AUTH_STATE["checked"] = _ml_time.monotonic()
            return True, _ml_public_access_state()
        if data.get("error") == "free_limit_reached":
            _ML_AUTH_STATE["used"] = max(H3_FREE_RENDER_LIMIT, int(data.get("used") or H3_FREE_RENDER_LIMIT))
            _ML_AUTH_STATE["remaining"] = 0
            return False, {"error": f"Your {H3_FREE_RENDER_LIMIT} free H3 generations are used. Upgrade to keep generating.",
                           "code": "free_limit_reached", **_ml_public_access_state()}
        raise RuntimeError(str(data.get("error") or f"HTTP {status}"))
    except _ml_urlerr.HTTPError as e:
        try:
            payload = _ml_json.loads(e.read().decode("utf-8", "replace"))
        except Exception:
            payload = {}
        if e.code == 402 or payload.get("error") == "free_limit_reached":
            _ML_AUTH_STATE["used"] = max(H3_FREE_RENDER_LIMIT, int(payload.get("used") or H3_FREE_RENDER_LIMIT))
            _ML_AUTH_STATE["remaining"] = 0
            return False, {"error": f"Your {H3_FREE_RENDER_LIMIT} free H3 generations are used. Upgrade to keep generating.",
                           "code": "free_limit_reached", **_ml_public_access_state()}
        if _ML_AUTH_STATE.get("member"):
            # Paid users should not be stranded by a transient usage-ledger failure.
            return True, _ml_public_access_state()
        return False, {"error": f"Could not verify the free-generation allowance (HTTP {e.code}). Try again.",
                       "code": "quota_check_failed"}
    except Exception as e:
        if _ML_AUTH_STATE.get("member"):
            return True, _ml_public_access_state()
        return False, {"error": f"Could not verify the free-generation allowance: {type(e).__name__}. Try again.",
                       "code": "quota_check_failed"}

def _require_missinglink_access():
    ok, error = _validate_missinglink_token(force=True)
    if not ok:
        raise SystemExit(
            "\n✗ MissingLink notebook sign-in required.\n"
            f"  {error}\n"
            f"  Get 15 free H3 generations: {MISSING_LINK_SIGNIN_URL}\n"
            "  Google will verify your Gmail and issue a starter MissingLink code.\n"
            "  Copy that code into the Colab Secret MISSING_LINK_TOKEN, "
            "enable notebook access, then rerun this cell. No card is required.\n"
        )
    state = _ml_public_access_state()
    if state["member"]:
        print("✓ MissingLink Notebook Pro verified · unlimited H3 generations", flush=True)
    else:
        if int(state.get("remaining") or 0) <= 0:
            _ml_telemetry_async(
                "notebook_h3_free_limit_reached", action="startup_block", target="colab_runtime",
                meta={"free_used": state.get("used"), "free_remaining": 0},
            )
            raise SystemExit(
                f"\n✗ Your {H3_FREE_RENDER_LIMIT} free MiniMax H3 generations are complete.\n"
                "  Start the 7-day Notebook Pro trial to keep generating and unlock all MissingLink notebooks.\n"
                "  Then $20/month; cancel anytime.\n"
                f"  {MISSING_LINK_UPGRADE_URL}\n"
            )
        print(f"✓ MissingLink Gmail starter verified · {state['remaining']} of {H3_FREE_RENDER_LIMIT} free H3 generations remaining", flush=True)
    _ml_telemetry_async("notebook_h3_runtime_started", action="start", target="colab_runtime",
                        meta={"access_mode": state["access_mode"], "member": state["member"],
                              "free_used": state["used"], "free_remaining": state["remaining"]})

# Gate before CUDA builds, weight downloads, or Flask UI startup.
_require_missinglink_access()

def _probe_parent_gpu_no_torch():
    """Cheap GPU/profile probe before importing torch or entering the SM120 bootstrap."""
    try:
        p = _sp.run([
            "nvidia-smi", "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits", "-i", "0"
        ], stdout=_sp.PIPE, stderr=_sp.PIPE, text=True, timeout=8)
        if p.returncode != 0 or not p.stdout.strip():
            return "", 0.0
        row = p.stdout.strip().splitlines()[0]
        name, mem_mib = [x.strip() for x in row.rsplit(",", 1)]
        return name, float(mem_mib) / 1024.0
    except Exception:
        return "", 0.0

_PARENT_IS_CHILD = _os.environ.get("H3_CU130_CHILD") == "1"
_PARENT_GPU_NAME, _PARENT_GPU_GIB = _probe_parent_gpu_no_torch() if not _PARENT_IS_CHILD else ("", 0.0)
_PARENT_LOWVRAM = bool(
    not _PARENT_IS_CHILD
    and _PARENT_GPU_GIB > 0
    and (_PARENT_GPU_GIB <= T4_LOWVRAM_MAX_GIB or "T4" in _PARENT_GPU_NAME.upper())
)
_PARENT_A100 = bool(
    not _PARENT_IS_CHILD
    and _PARENT_GPU_GIB > 0
    and "A100" in _PARENT_GPU_NAME.upper()
)
if _PARENT_LOWVRAM:
    _os.environ["H3_GPU_PROFILE"] = "t4_16gb"
    print(
        f"✓ V89 AUTO: {_PARENT_GPU_NAME} · {_PARENT_GPU_GIB:.1f} GiB detected -> "
        "T4/LOW-VRAM Q4_0 GGUF profile (skip SM120 cu130 bootstrap).",
        flush=True,
    )
elif _PARENT_A100:
    _a100_profile = "a100_80gb" if _PARENT_GPU_GIB >= A100_80_MIN_GIB else "a100_40gb"
    _os.environ["H3_GPU_PROFILE"] = _a100_profile
    print(
        f"✓ V89 AUTO: {_PARENT_GPU_NAME} · {_PARENT_GPU_GIB:.1f} GiB detected -> "
        f"{_a100_profile.upper()} native-runtime profile (skip SM120-only bootstrap).",
        flush=True,
    )

# ======================================================================
# PREBUILT RUNTIME SNAPSHOT · HUGGING FACE STORAGE BUCKET
# ======================================================================
# A successfully-prepared Colab runtime can be snapshotted with the companion
# builder cell and stored in the MissingLinkBuilder/MissingLink_H3_Minimax bucket.
# On a fresh runtime we restore that snapshot before the normal bootstrap. The
# existing runtime probes below remain authoritative: if the restored binary
# environment is stale/incompatible, FAST-REUSE rejects it and the normal builder
# path takes over. Model weights are deliberately NOT part of the snapshot.
H3_RUNTIME_BUCKET = (_os.environ.get("H3_RUNTIME_BUCKET") or
                     "MissingLinkBuilder/MissingLink_H3_Minimax").strip()
H3_RUNTIME_BUNDLE_ENABLED = _os.environ.get("H3_RUNTIME_BUNDLE", "1").strip().lower() not in {"0","false","no","off"}
H3_RUNTIME_BUNDLE_REQUIRED = _os.environ.get("H3_RUNTIME_BUNDLE_REQUIRED", "0").strip().lower() in {"1","true","yes","on"}
H3_RUNTIME_CACHE_DIR = _pl.Path("/content/.missinglink_h3_runtime")
H3_RUNTIME_MARKER = _pl.Path("/content/.missinglink_h3_runtime_restored.json")

def _read_hf_token_parent():
    tok = (_os.environ.get("HF_TOKEN") or _os.environ.get("HUGGINGFACE_TOKEN") or "").strip()
    if not tok:
        try:
            from google.colab import userdata as _hf_userdata
            tok = (_hf_userdata.get("HF_TOKEN") or "").strip()
        except Exception:
            tok = ""
    if tok:
        _os.environ["HF_TOKEN"] = tok
    return tok

def _runtime_profile_key():
    if _PARENT_LOWVRAM:
        return "t4_16gb"
    if _PARENT_A100:
        return "a100_80gb" if _PARENT_GPU_GIB >= A100_80_MIN_GIB else "a100_40gb"
    return "blackwell_sm120"

def _ensure_runtime_bucket_deps():
    try:
        import huggingface_hub as _hfh
        from huggingface_hub import HfFileSystem as _HfFileSystem  # noqa: F401
        from huggingface_hub import get_bucket_file_metadata as _get_bucket_file_metadata  # noqa: F401
        import zstandard as _zstd  # noqa: F401
        return
    except Exception:
        pass
    print("  ↓ preparing HF Storage Bucket runtime client (one-time tiny dependency step)", flush=True)
    _sp.run([
        _sys.executable, "-m", "pip", "install", "-q", "--upgrade",
        "huggingface_hub>=1.5.0,<2", "zstandard>=0.22"
    ], check=True)

def _human_bytes(n):
    n = float(max(0, int(n or 0)))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024.0 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0


def _bucket_download_progress(remote_path, local_path, *, label,
                              expected_size=None, strict_size=False, resume=True):
    """Download one HF Storage Bucket object with visible progress.

    Bucket metadata is treated as a progress hint only. In practice `latest.json` can
    be replaced atomically while an edge/cache still reports the previous object's
    size for a short time. That must never make a valid runtime snapshot fall back to
    the multi-GB bootstrap. Immutable archives can pass `expected_size` from their
    manifest and are still verified by SHA256 after download.
    """
    from huggingface_hub import HfFileSystem, get_bucket_file_metadata
    import time as _time

    token = _read_hf_token_parent() or None
    local_path = _pl.Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    part = _pl.Path(str(local_path) + ".part")

    meta_size = 0
    try:
        meta = get_bucket_file_metadata(H3_RUNTIME_BUCKET, remote_path, token=token)
        meta_size = int(getattr(meta, "size", 0) or 0)
    except Exception as _meta_error:
        print(f"  ↳ {label}: bucket size metadata unavailable ({_meta_error}); streaming anyway", flush=True)

    expected_size = int(expected_size or 0)
    total = expected_size or meta_size
    fs = HfFileSystem(token=token)
    hf_path = f"buckets/{H3_RUNTIME_BUCKET}/{remote_path}"

    if part.exists() and not resume:
        part.unlink(missing_ok=True)
    offset = part.stat().st_size if part.exists() else 0
    # Only an immutable manifest-provided size is authoritative enough to discard a
    # partial download. Bucket metadata can briefly be stale after latest.json changes.
    if expected_size and offset > expected_size:
        part.unlink(missing_ok=True); offset = 0
    mode = "ab" if offset else "wb"
    t0 = _time.time(); last = t0; last_bytes = offset

    with fs.open(hf_path, "rb") as src:
        if offset:
            try:
                src.seek(offset)
                print(f"  ↻ resuming {label} at {_human_bytes(offset)}", flush=True)
            except Exception:
                part.unlink(missing_ok=True); offset = 0; mode = "wb"
                src.seek(0)
        done = offset
        with open(part, mode) as dst:
            while True:
                chunk = src.read(8 * 1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk); done += len(chunk)
                now = _time.time()
                if now - last >= 0.45 or (total and done >= total):
                    speed = (done - last_bytes) / max(0.001, now - last)
                    if total:
                        pct = min(100.0, 100.0 * done / total)
                        msg = (f"\r  ↓ {label}: {pct:6.2f}% · {_human_bytes(done)}/{_human_bytes(total)} "
                               f"· {speed/1024**2:.1f} MiB/s")
                    else:
                        msg = f"\r  ↓ {label}: {_human_bytes(done)} · {speed/1024**2:.1f} MiB/s"
                    print(msg, end="", flush=True)
                    last, last_bytes = now, done
    print(flush=True)

    actual = part.stat().st_size if part.exists() else 0
    if actual <= 0:
        raise RuntimeError(f"Bucket download returned an empty object: {remote_path}")
    if strict_size and expected_size and actual != expected_size:
        raise RuntimeError(
            f"Runtime archive size mismatch for {remote_path}: {actual} != {expected_size}"
        )
    if not expected_size and meta_size and actual != meta_size:
        print(
            f"  ↳ {label}: bucket metadata was stale ({_human_bytes(meta_size)} reported, "
            f"{_human_bytes(actual)} received); using the current object.",
            flush=True,
        )
    _os.replace(part, local_path)
    return actual

def _bucket_download_xet(remote_path, local_path, *, label, expected_size=None, strict_size=False):
    """Download an immutable HF Storage Bucket object through hf_xet.

    HfFileSystem.open() is intentionally NOT used here: it behaves like a normal
    sequential file stream and leaves most of Colab's available bandwidth idle on
    multi-GiB runtime images. `download_bucket_files()` hands the object to hf_xet,
    which reconstructs it from Xet chunks with parallel range transfers.

    Existing legacy `.part` files from the old sequential downloader cannot be
    safely adopted by Xet, so they are discarded. Xet's own chunk cache provides
    restart/retry reuse instead.
    """
    token = _read_hf_token_parent() or None
    local_path = _pl.Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    part = _pl.Path(str(local_path) + '.xet.part')

    expected_size = int(expected_size or 0)
    if local_path.exists() and expected_size and local_path.stat().st_size == expected_size:
        print(f"✓ {label} already downloaded · {_human_bytes(expected_size)}", flush=True)
        return expected_size

    # Remove the old single-stream partial because hf_xet reconstructs the file using
    # its own chunk graph/cache rather than appending a contiguous HTTP byte range.
    legacy_part = _pl.Path(str(local_path) + '.part')
    if legacy_part.exists():
        old_size = legacy_part.stat().st_size
        print(
            f"  ↳ switching {label} from legacy single-stream transfer to Xet parallel transfer; "
            f"discarding {_human_bytes(old_size)} legacy partial",
            flush=True,
        )
        legacy_part.unlink(missing_ok=True)
    part.unlink(missing_ok=True)

    # hf_xet reads these when its transfer client is created. Keep the settings
    # conservative on normal Colab VMs, but allow high-RAM machines to saturate the
    # network much more aggressively.
    try:
        host_ram = int(_os.sysconf('SC_PHYS_PAGES')) * int(_os.sysconf('SC_PAGE_SIZE'))
    except Exception:
        host_ram = 0
    try:
        free_disk = _shutil.disk_usage(str(local_path.parent)).free
    except Exception:
        free_disk = 0

    if host_ram >= 96 * 1024**3:
        _os.environ.setdefault('HF_XET_HIGH_PERFORMANCE', '1')
        xet_mode = 'high-performance'
    else:
        _os.environ.setdefault('HF_XET_FIXED_DOWNLOAD_CONCURRENCY', '16' if host_ram >= 32 * 1024**3 else '8')
        xet_mode = f"fixed-{_os.environ.get('HF_XET_FIXED_DOWNLOAD_CONCURRENCY')} streams"

    # Enable a modest chunk cache when disk allows it. This is what makes retries
    # useful with Xet; it avoids depending on a fragile contiguous .part file.
    if free_disk >= 16 * 1024**3:
        _os.environ.setdefault('HF_XET_CHUNK_CACHE_SIZE_BYTES', str(8 * 1024**3))

    from huggingface_hub import download_bucket_files, get_bucket_paths_info
    infos = list(get_bucket_paths_info(H3_RUNTIME_BUCKET, [remote_path], token=token))
    if not infos:
        raise RuntimeError(f"Bucket object not found: {remote_path}")
    info = infos[0]
    meta_size = int(getattr(info, 'size', 0) or 0)
    if expected_size and meta_size and meta_size != expected_size:
        print(
            f"  ↳ {label}: manifest says {_human_bytes(expected_size)}, bucket metadata says {_human_bytes(meta_size)}; "
            "downloading and verifying the manifest size/SHA afterwards",
            flush=True,
        )

    print(
        f"  ↓ {label}: Xet parallel download · {xet_mode} · "
        f"{_human_bytes(expected_size or meta_size)}",
        flush=True,
    )
    import time as _time
    t0 = _time.time()
    _xet_script = "\n".join([
        "import sys",
        "from huggingface_hub import download_bucket_files, get_bucket_paths_info",
        "bucket, remote, dest, tok = sys.argv[1:5]",
        "infos=list(get_bucket_paths_info(bucket,[remote],token=(tok or None)))",
        "assert infos, 'bucket object missing'",
        "download_bucket_files(bucket,files=[(infos[0],dest)],token=(tok or None),raise_on_missing_files=True)",
    ])
    _watchdog = max(120, min(1800, int(_os.environ.get("H3_XET_WATCHDOG_SEC", "420") or 420)))
    try:
        _sp.run([_sys.executable, "-c", _xet_script, H3_RUNTIME_BUCKET, remote_path, str(part), token or ""],
                check=True, timeout=_watchdog, env=_os.environ.copy())
    except Exception as _xet_exc:
        print(f"  ⚠ {label}: Xet stalled/failed ({_xet_exc}); falling back to resumable sequential download", flush=True)
        part.unlink(missing_ok=True)
        _bucket_download_progress(remote_path, local_path, label=label,
                                  expected_size=expected_size or None,
                                  strict_size=bool(strict_size), resume=True)
        return local_path.stat().st_size
    elapsed = max(0.001, _time.time() - t0)
    actual = part.stat().st_size if part.exists() else 0
    if actual <= 0:
        raise RuntimeError(f"Xet bucket download returned an empty object: {remote_path}")
    if strict_size and expected_size and actual != expected_size:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Runtime archive size mismatch for {remote_path}: {actual} != {expected_size}")
    print(
        f"  ✓ {label}: {_human_bytes(actual)} in {elapsed:.1f}s · "
        f"{actual / elapsed / 1024**2:.1f} MiB/s average",
        flush=True,
    )
    _os.replace(part, local_path)
    return actual


def _sha256_file(path):
    import hashlib as _hashlib
    h = _hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def _activate_runtime_pythonpaths(rel_roots):
    """Activate private dependency roots restored under /content.

    A100/T4 snapshots can carry Python dependencies without replacing Colab's native
    Torch/CUDA stack. The bundle manifest lists those private --target directories in
    ``pythonpath_roots``; activate them before ComfyUI imports begin.
    """
    active = []
    for rel in (rel_roots or []):
        rel = str(rel or "").strip().strip("/")
        if not rel or ".." in _pl.PurePosixPath(rel).parts:
            continue
        root = (_pl.Path("/content") / rel).resolve()
        if not root.exists() or not root.is_dir():
            continue
        sr = str(root)
        if sr not in _sys.path:
            _sys.path.insert(0, sr)
        active.append(sr)
    if active:
        old = _os.environ.get("PYTHONPATH", "")
        merged = active + ([old] if old else [])
        _os.environ["PYTHONPATH"] = ":".join(merged)
        print("✓ restored runtime Python libs active -> " + ", ".join(active), flush=True)
    return active

def _restore_runtime_bundle():
    if _PARENT_IS_CHILD or not H3_RUNTIME_BUNDLE_ENABLED:
        return False
    if H3_RUNTIME_MARKER.exists() and _os.environ.get("H3_RUNTIME_FORCE_REFRESH", "0").strip().lower() not in {"1","true","yes","on"}:
        try:
            old = __import__("json").loads(H3_RUNTIME_MARKER.read_text())
            _activate_runtime_pythonpaths(old.get("pythonpath_roots") or [])
            print(f"✓ prebuilt runtime already restored in this VM · build {old.get('build_id','unknown')}", flush=True)
            return True
        except Exception:
            pass

    profile = _runtime_profile_key()
    py_tag = f"py{_sys.version_info.major}{_sys.version_info.minor}"
    pointer_remote = f"runtimes/{profile}/{py_tag}/latest.json"
    H3_RUNTIME_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pointer_local = H3_RUNTIME_CACHE_DIR / f"{profile}-{py_tag}-latest.json"

    try:
        _ensure_runtime_bucket_deps()
        _bucket_download_progress(pointer_remote, pointer_local, label="runtime manifest", resume=False)
        import json as _json, platform as _platform, tarfile as _tarfile, time as _time
        import zstandard as _zstd
        manifest = _json.loads(pointer_local.read_text())
        expected_profile = str(manifest.get("profile") or "")
        expected_py = str(manifest.get("python_major_minor") or "")
        expected_machine = str(manifest.get("machine") or "")
        if expected_profile != profile:
            raise RuntimeError(f"runtime profile mismatch: bucket={expected_profile!r}, local={profile!r}")
        if expected_py and expected_py != f"{_sys.version_info.major}.{_sys.version_info.minor}":
            raise RuntimeError(f"runtime Python mismatch: bucket={expected_py}, local={_sys.version_info.major}.{_sys.version_info.minor}")
        if expected_machine and expected_machine != _platform.machine():
            raise RuntimeError(f"runtime machine mismatch: bucket={expected_machine}, local={_platform.machine()}")
        archive_remote = str(manifest.get("archive_path") or "")
        expected_sha = str(manifest.get("archive_sha256") or "").lower()
        if not archive_remote or not expected_sha:
            raise RuntimeError("runtime pointer is missing archive_path/archive_sha256")

        archive_local = H3_RUNTIME_CACHE_DIR / _pl.Path(archive_remote).name
        print(f"⚡ MissingLink runtime snapshot found · {profile} · build {manifest.get('build_id','?')}", flush=True)
        _bucket_download_xet(
            archive_remote, archive_local, label="prebuilt runtime",
            expected_size=int(manifest.get("archive_size") or 0) or None,
            strict_size=bool(int(manifest.get("archive_size") or 0))
        )
        print("  ↳ verifying runtime SHA256…", flush=True)
        got_sha = _sha256_file(archive_local)
        if got_sha != expected_sha:
            archive_local.unlink(missing_ok=True)
            raise RuntimeError(f"runtime SHA256 mismatch: expected {expected_sha}, got {got_sha}")

        staging = _pl.Path(f"/content/.h3_runtime_extract_{_os.getpid()}")
        _shutil.rmtree(staging, ignore_errors=True); staging.mkdir(parents=True, exist_ok=True)
        total_payload = int(manifest.get("payload_bytes") or 0)
        extracted = 0; last_notice = 0.0
        print("  ↳ extracting prebuilt runtime…", flush=True)
        with open(archive_local, "rb") as raw:
            with _zstd.ZstdDecompressor().stream_reader(raw) as zr:
                with _tarfile.open(fileobj=zr, mode="r|") as tf:
                    for member in tf:
                        tf.extract(member, path=staging, filter="data")
                        if member.isfile():
                            extracted += int(member.size or 0)
                        now = _time.time()
                        if now - last_notice >= 0.8:
                            if total_payload:
                                print(f"\r  ↳ extract: {min(100.0,100.0*extracted/total_payload):6.2f}% · {extracted/1024**3:.2f}/{total_payload/1024**3:.2f} GiB", end="", flush=True)
                            else:
                                print(f"\r  ↳ extract: {extracted/1024**3:.2f} GiB", end="", flush=True)
                            last_notice = now
        print(flush=True)

        roots = manifest.get("roots") or []
        if not roots:
            roots = [{"path": x, "mode": "replace"} for x in _os.listdir(staging)]
        for item in roots:
            rel = str((item or {}).get("path") or (item or {}).get("local_name") or "").strip().strip("/")
            mode = str((item or {}).get("mode") or "replace")
            if not rel:
                continue
            src = staging / rel
            dst = _pl.Path("/content") / rel
            if not src.exists() and not src.is_symlink():
                continue
            if mode == "merge":
                if src.is_dir():
                    dst.mkdir(parents=True, exist_ok=True)
                    _shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=True)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True); _shutil.copy2(src, dst)
            else:
                if dst.exists() or dst.is_symlink():
                    if dst.is_dir() and not dst.is_symlink(): _shutil.rmtree(dst, ignore_errors=True)
                    else: dst.unlink(missing_ok=True)
                dst.parent.mkdir(parents=True, exist_ok=True)
                _shutil.move(str(src), str(dst))
        _shutil.rmtree(staging, ignore_errors=True)
        py_roots = [str(x) for x in (manifest.get("pythonpath_roots") or []) if str(x or "").strip()]
        _activate_runtime_pythonpaths(py_roots)
        H3_RUNTIME_MARKER.write_text(_json.dumps({
            "build_id": manifest.get("build_id"), "profile": profile,
            "archive_sha256": expected_sha, "restored_at": _time.time(),
            "pythonpath_roots": py_roots,
        }, indent=2))
        if _os.environ.get("H3_KEEP_RUNTIME_ARCHIVE", "0").strip().lower() not in {"1","true","yes","on"}:
            archive_local.unlink(missing_ok=True)
        print(f"✓ prebuilt runtime restored · build {manifest.get('build_id','?')} · normal compatibility probes will verify it", flush=True)
        return True
    except Exception as exc:
        msg = f"prebuilt runtime unavailable; falling back to normal bootstrap: {type(exc).__name__}: {exc}"
        if H3_RUNTIME_BUNDLE_REQUIRED:
            raise RuntimeError(msg) from exc
        print("⚠ " + msg, flush=True)
        return False

if not _PARENT_IS_CHILD:
    _restore_runtime_bundle()

# Historical name retained because the main UI body is guarded by it. A100/T4
# execute that body directly; Blackwell still uses the isolated CUDA13 child.
_CU130_CHILD = _PARENT_IS_CHILD or _PARENT_LOWVRAM or _PARENT_A100

def _run_checked(cmd, *, env=None, title=None, cwd=None):
    if title:
        print(f"\n{title}")
    print("  $ " + " ".join(map(str, cmd)))
    p = _sp.run(cmd, env=env, cwd=cwd, text=True,
                stdout=_sp.PIPE, stderr=_sp.STDOUT)
    if p.stdout:
        print(p.stdout[-16000:])
    if p.returncode:
        raise RuntimeError(
            f"Command failed with exit code {p.returncode}:\n"
            + " ".join(map(str, cmd))
            + "\n\nLast installer output:\n"
            + (p.stdout[-16000:] if p.stdout else "(no output)")
        )
    return p

def _pick_ui_port(start=7860, stop=7900):
    import socket as _socket
    for _port in range(start, stop):
        with _socket.socket() as _s:
            try:
                _s.bind(("127.0.0.1", _port))
                return _port
            except OSError:
                pass
    raise RuntimeError(f"No free UI port found in {start}..{stop-1}")

def _child_log_tail(_path, n=80):
    try:
        _lines = _pl.Path(_path).read_text(errors="replace").splitlines()
        return "\n".join(_lines[-n:])
    except Exception:
        return "(child log unavailable)"

def _start_ui_child(_self, _env, _port):
    """Start the isolated cu130 UI and stream its startup log into this cell."""
    _env = _env.copy()
    _env["PYTHONUNBUFFERED"] = "1"
    # The child script is copied to /content. Keep sibling Studio modules importable.
    _studio_dir = _pl.Path(globals().get("__file__", "h3_studio_3.py")).resolve().parent
    if not (_studio_dir / "h3_pdd.py").is_file():
        _studio_dir = _pl.Path("/content/MissingLink-Extras/h3-studio")
    _env["PYTHONPATH"] = _os.pathsep.join(filter(None, (_env.get("PYTHONPATH"), str(_studio_dir))))
    _log_path = f"/content/h3_v86_ui_child_{_port}.log"
    try:
        _pl.Path(_log_path).unlink()
    except FileNotFoundError:
        pass

    _proc = _sp.Popen(
        [_sys.executable, str(_self)],
        env=_env,
        stdout=_sp.PIPE,
        stderr=_sp.STDOUT,
        text=True,
        bufsize=1,
    )

    def _pump():
        try:
            with open(_log_path, "a", encoding="utf-8", buffering=1) as _fh:
                if _proc.stdout is not None:
                    for _line in _proc.stdout:
                        _fh.write(_line)
                        print("[V86 child] " + _line.rstrip(), flush=True)
        except Exception as _e:
            try:
                with open(_log_path, "a", encoding="utf-8") as _fh:
                    _fh.write(f"\n[stdout pump error] {_e!r}\n")
            except Exception:
                pass

    _threading.Thread(target=_pump, daemon=True).start()
    return _proc, _log_path

def _wait_for_ui(_proc, _port, _log_path, timeout=1800):
    import socket as _socket, time as _time
    _deadline = _time.time() + timeout
    _last_notice = 0.0
    while _time.time() < _deadline:
        if _proc.poll() is not None:
            raise RuntimeError(
                f"V86 UI child exited early with code {_proc.returncode}.\n\n"
                f"Last child output:\n{_child_log_tail(_log_path)}"
            )
        try:
            with _socket.create_connection(("127.0.0.1", _port), timeout=0.5):
                print(f"✓ V86 child opened port {_port}", flush=True)
                return
        except OSError:
            now = _time.time()
            if now - _last_notice >= 30:
                elapsed = int(timeout - max(0, _deadline - now))
                print(
                    f"  … waiting for V86 model/UI preload: {elapsed}s elapsed · "
                    f"child PID {_proc.pid} · log {_log_path}",
                    flush=True,
                )
                _last_notice = now
            _time.sleep(1.0)

    raise RuntimeError(
        f"V86 UI child is still alive but did not open port {_port} within {timeout}s.\n"
        "The UI intentionally opens only after weights/models are ready.\n\n"
        f"Last child output:\n{_child_log_tail(_log_path)}"
    )

def _show_child_ui(_port, _pid):
    print(f"✓ V86 UI child alive · PID {_pid} · port {_port}", flush=True)
    try:
        from google.colab import output as _co
        print("Opening MissingLink MiniMax Studio · Fast...", flush=True)
        try:
            _co.serve_kernel_port_as_iframe(_port, height="900")
        except Exception as _e:
            print("iframe warning:", _e)
        try:
            _co.serve_kernel_port_as_window(
                _port, anchor_text="◤ Open MissingLink MiniMax Studio · Fast in a new tab")
        except Exception as _e:
            print("window warning:", _e)
    except Exception:
        print(f"Open http://127.0.0.1:{_port}")

if not _CU130_CHILD:
    # 2026-09-19 protected-loader fix:
    # The new h3_studio_loader.py can be the actual persistent CUDA child process.
    # The old cleanup only matched h3_cu130_production_ui_vXX.py, so rerunning the
    # notebook could leave the loader-backed child alive with ~50 GiB of VRAM and
    # then start a second H3 child on another port.
    _H3_CHILD_PIDFILE = _pl.Path("/content/.missinglink_h3_ui_child.pid")

    def _is_h3_cuda_child_pid(_pid):
        try:
            _proc = _pl.Path(f"/proc/{int(_pid)}")
            if not _proc.exists():
                return False
            _cmd = (_proc / "cmdline").read_bytes().replace(b"\\x00", b" ").decode("utf-8", "replace")
            _envb = (_proc / "environ").read_bytes()
            _child_env = b"H3_CU130_CHILD=1" in _envb
            _known_cmd = (
                "h3_studio_loader.py" in _cmd
                or _re.search(r"h3_cu130_production_ui_v\\d+\\.py", _cmd) is not None
            )
            return bool(_child_env and _known_cmd)
        except Exception:
            return False

    def _kill_h3_child_pid(_pid, _why):
        try:
            _pid = int(_pid)
        except Exception:
            return False
        if _pid <= 1 or _pid == _os.getpid() or not _is_h3_cuda_child_pid(_pid):
            return False
        try:
            _os.kill(_pid, 9)
            print(f"✓ stopped stale H3 CUDA child PID {_pid} ({_why})", flush=True)
            return True
        except ProcessLookupError:
            return False
        except Exception as _e:
            print(f"⚠ could not stop stale H3 CUDA child PID {_pid}: {_e}", flush=True)
            return False

    # Exact PID from the previous launch in this notebook kernel.
    _old_pid = (_os.environ.get("H3_V86_UI_PID") or "").strip()
    if _old_pid:
        _kill_h3_child_pid(_old_pid, "previous H3_V86_UI_PID")

    # Persistent PID survives %run state changes and protects against the new loader path.
    try:
        if _H3_CHILD_PIDFILE.exists():
            _kill_h3_child_pid(_H3_CHILD_PIDFILE.read_text().strip(), "saved child pid")
    except Exception:
        pass

    # Sweep only processes that explicitly identify themselves as the isolated H3
    # CUDA child. This catches loader-backed children created before the PID-file fix.
    try:
        for _p in _pl.Path("/proc").iterdir():
            if _p.name.isdigit():
                _kill_h3_child_pid(_p.name, "orphaned protected child")
    except Exception:
        pass

    try:
        _H3_CHILD_PIDFILE.unlink(missing_ok=True)
    except Exception:
        pass

    # Keep the historical filename cleanup as a final compatibility fallback.
    _sp.run(["pkill", "-9", "-f", r"h3_cu130_production_ui_v[0-9]+\\.py"],
            stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, check=False)
    _root = _pl.Path("/content/h3_cu130_target_v35")
    _cuda_pkg_root = _pl.Path("/content/h3_cuda130_compiler_pkgs_v35")
    _cuda_runtime_extra = _pl.Path("/content/h3_cuda130_runtime_extra_v35")

    # MissingLink-published SageAttention binary. Blackwell accepts this exact
    # CPython 3.13 + Torch 2.11/cu130 + SM120 build and no source fallback.
    _ML_SAGE_WHEEL = "sageattention-2.2.0-1sm120cu130-cp313-cp313-linux_x86_64.whl"
    _ML_SAGE_MARKER = ".missinglink_sageattention_2.2.0_sm120cu130"
    _ML_SAGE_URL = "https://missinglink.build/wheel/" + _ML_SAGE_WHEEL

    # V86 rescue path: V23 often got all the way through Torch 2.11+cu130 and
    # CUDA 13, then failed only because stale setuptools 78 metadata won over
    # the requested 74.1.3 build frontend. If that partial target is present
    # and the preferred v35 target has no Torch yet, continue directly from
    # the V23 target instead of downloading several GB again.
    _legacy_v23_root = _pl.Path("/content/h3_cu130_target_v23")
    _legacy_v23_cuda = _pl.Path("/content/h3_cuda130_compiler_pkgs_v23")
    _legacy_v23_extra = _pl.Path("/content/h3_cuda130_runtime_extra_v23")
    if (_legacy_v23_root / "torch").exists() and not (_root / "torch").exists():
        _root = _legacy_v23_root
        if _legacy_v23_cuda.exists():
            _cuda_pkg_root = _legacy_v23_cuda
        if _legacy_v23_extra.exists():
            _cuda_runtime_extra = _legacy_v23_extra
        print(
            "✓ V86 rescue: found partial V23 cu130 target. "
            "Will validate/reuse it, clean stale Sage build metadata, and continue.",
            flush=True,
        )
    # V86: never destroy a valid private CUDA/compiler target just to probe reuse.
    # Repeated notebook runs should be cheap and should preserve a successfully built
    # SageAttention environment. Fresh/invalid roots are cleaned only when required.
    _root.mkdir(parents=True, exist_ok=True)
    _cuda_pkg_root.mkdir(parents=True, exist_ok=True)
    _cuda_runtime_extra.mkdir(parents=True, exist_ok=True)
    _self = _pl.Path("/content/h3_cu130_production_ui_v86.py")
    _src = None
    # Prefer __file__ for uploaded/%run scripts. Using In[-1] first can capture only
    # the "%run ..." wrapper instead of this program.
    try:
        if "__file__" in globals():
            _candidate = _pl.Path(__file__)
            if _candidate.is_file() and _candidate.suffix.lower() == ".py":
                _src = _candidate.read_text()
    except Exception:
        _src = None
    if not _src:
        # exec(open(...).read()) does not reliably point __file__ at this script.
        # Recover from common Colab launch patterns by finding the actual studio file.
        _source_candidates = []
        _env_source = (_os.environ.get("H3_STUDIO_SOURCE") or "").strip()
        if _env_source:
            _source_candidates.append(_pl.Path(_env_source))
        _source_candidates += [
            _pl.Path.cwd() / "h3_studio.py",
            _pl.Path.cwd() / "h3_studio_updated.py",
            _pl.Path("/content/MissingLink-Extras/h3-studio/h3_studio.py"),
            _pl.Path("/content/MissingLink-Extras/h3-studio/h3_studio_updated.py"),
        ]
        try:
            _source_candidates += sorted(_pl.Path.cwd().glob("h3_studio*.py"))
        except Exception:
            pass
        for _candidate in _source_candidates:
            try:
                if _candidate.is_file():
                    _maybe = _candidate.read_text()
                    if "CU130 BOOTSTRAP · V86" in _maybe:
                        _src = _maybe
                        break
            except Exception:
                pass
    if not _src:
        try:
            _src = get_ipython().user_ns["In"][-1]
        except Exception:
            _src = None
    if not _src or "CU130 BOOTSTRAP · V86" not in _src:
        raise RuntimeError(
            "Could not capture the H3 Studio source. Set H3_STUDIO_SOURCE to the .py file, "
            "or run it with %run."
        )
    _self.write_text(_src)

    # ------------------------------------------------------------------
    # V25 FAST REUSE
    # ------------------------------------------------------------------
    # If V24/V25 already built a working Torch 2.11+cu130 + SageAttention
    # SM120 target in this Colab VM, reuse it instead of downloading ~GBs
    # and recompiling Sage again. Fresh runtimes fall through to the full
    # bootstrap automatically.
    _reuse_candidates = [
        (
            _pl.Path("/content/h3_cu130_target_v35"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v35"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v35"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v34"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v34"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v34"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v33"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v33"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v33"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v32"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v32"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v32"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v31"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v31"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v31"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v30"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v30"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v30"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v29"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v29"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v29"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v28"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v28"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v28"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v27"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v27"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v27"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v26"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v26"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v26"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v25"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v25"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v25"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v24"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v24"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v24"),
        ),
        (
            _pl.Path("/content/h3_cu130_target_v23"),
            _pl.Path("/content/h3_cuda130_compiler_pkgs_v23"),
            _pl.Path("/content/h3_cuda130_runtime_extra_v23"),
        ),
    ]

    # V35 FIX: initialize the child environment BEFORE FAST-REUSE probing.
    # V34 referenced _env inside _try_reuse() before the later bootstrap block
    # created it, which only worked accidentally when a previous notebook cell
    # had left _env in globals().
    _env = _os.environ.copy()
    try:
        from google.colab import userdata as _userdata
        for _secret in ("MISSING_LINK_TOKEN", "CIVITAI_API_KEY", "HF_TOKEN", "OPENAI_API_KEY"):
            try:
                _v = (_userdata.get(_secret) or "").strip()
                if _v:
                    _env[_secret] = _v
            except Exception:
                pass
    except Exception:
        pass

    if _env.get("OPENAI_API_KEY"):
        print("✓ Optional OPENAI_API_KEY available · Auto Prompt / Story Director features enabled.", flush=True)
    else:
        print("ℹ Optional OPENAI_API_KEY not set · core H3 generation is unaffected; OpenAI add-on features stay disabled.", flush=True)

    def _try_reuse(_rr, _cc, _xx):
        if not _rr.exists():
            return None
        _marker = _rr / _ML_SAGE_MARKER
        if not _marker.exists() or _marker.read_text(errors="ignore").strip() != _ML_SAGE_WHEEL:
            print("FAST-REUSE candidate rejected (MissingLink Sage wheel marker absent):", _rr)
            return None
        _e = _env.copy()
        _e["PYTHONPATH"] = str(_rr)
        _e["PYTHONNOUSERSITE"] = "1"

        _nv = [p for p in _cc.glob("nvidia/**/bin/nvcc") if p.is_file()] if _cc.exists() else []
        if _nv:
            _cuda_home_r = str(_nv[0].parent.parent)
            _e["CUDA_HOME"] = _cuda_home_r
            _e["CUDA_PATH"] = _cuda_home_r
            _e["PATH"] = f"{_cuda_home_r}/bin:" + _e.get("PATH","")

        _libs = []
        for _base in (_rr, _cc, _xx):
            if not _base.exists():
                continue
            for _pat in ("nvidia/**/lib","nvidia/**/lib64"):
                for _p in _base.glob(_pat):
                    if _p.is_dir():
                        _q = str(_p.resolve())
                        if _q not in _libs:
                            _libs.append(_q)
        if _libs:
            _e["LD_LIBRARY_PATH"] = ":".join(_libs + ([_e.get("LD_LIBRARY_PATH","")] if _e.get("LD_LIBRARY_PATH") else []))

        _probe = r"""
import torch
assert torch.__version__.startswith("2.11.0+cu130"), torch.__version__
assert str(torch.version.cuda).startswith("13.0"), torch.version.cuda
assert torch.cuda.get_device_capability(0) == (12,0)
from sageattention import sageattn
q=torch.randn(1,24,256,128,device="cuda",dtype=torch.bfloat16)
with torch.no_grad():
    y=sageattn(q,q,q,tensor_layout="HND",is_causal=False)
torch.cuda.synchronize()
print("FAST-REUSE OK:", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), tuple(y.shape))
"""
        try:
            p = _sp.run([_sys.executable, "-c", _textwrap.dedent(_probe).strip()], env=_e, text=True,
                        stdout=_sp.PIPE, stderr=_sp.STDOUT, timeout=45)
            if p.returncode == 0:
                print(p.stdout.strip())
                return _e
            print("FAST-REUSE candidate rejected:", _rr)
            print((p.stdout or "")[-2500:])
        except Exception as _ex:
            print("FAST-REUSE probe failed:", _rr, repr(_ex))
        return None

    def _parent_download_latest_zip():
        """Run only in the notebook parent process, never the benchmark child."""
        _marker = _pl.Path("/content/h3_v86_latest_zip.txt")
        if not _marker.exists():
            print("⚠ V86 ZIP marker was not written by child.")
            return
        try:
            _zp = _pl.Path(_marker.read_text().strip())
            if not _zp.exists():
                print("⚠ V86 ZIP marker points to missing file:", _zp)
                return
            print("\nV86 RESULT ZIP:", _zp)
            print(f"ZIP size: {_zp.stat().st_size/1024/1024:.2f} MiB")
            try:
                from google.colab import files as _gfiles
                print("Starting ZIP download from the notebook parent process...")
                _gfiles.download(str(_zp))
            except Exception as _e:
                print("⚠ browser auto-download failed:", _e)
                print("ZIP remains at:", _zp)
        except Exception as _e:
            print("⚠ could not process V86 ZIP marker:", _e)

    _reuse_env = None
    for _rr, _cc, _xx in _reuse_candidates:
        _reuse_env = _try_reuse(_rr, _cc, _xx)
        if _reuse_env is not None:
            print("=" * 94)
            print(" V86 FAST REUSE · existing cu130 + MissingLink Sage SM120 wheel environment found")
            print("=" * 94)
            print("Skipping Torch/CUDA downloads; verified MissingLink Sage wheel is already installed.")
            print("V86 will stream child preload/model-download logs while waiting for the UI.")
            print("Reused target:", _rr)
            _reuse_env["H3_CU130_CHILD"] = "1"
            _reuse_env["H3_V86_REUSED_ENV"] = str(_rr)
            _reuse_env["H3_UI_BLOCKING_CHILD"] = "1"
            _ui_port = _pick_ui_port()
            _reuse_env["H3_UI_PORT"] = str(_ui_port)
            print(f"\nH3 V86 PRODUCTION UI · starting persistent cu130 child on port {_ui_port}\n", flush=True)
            _proc, _child_log = _start_ui_child(_self, _reuse_env, _ui_port)
            _wait_for_ui(_proc, _ui_port, _child_log)
            _show_child_ui(_ui_port, _proc.pid)
            # Parent notebook cell ends normally. The isolated child keeps the
            # model + Flask UI alive until this cell is rerun or the runtime stops.
            _os.environ["H3_V86_UI_PID"] = str(_proc.pid)
            try:
                _pl.Path("/content/.missinglink_h3_ui_child.pid").write_text(str(_proc.pid))
            except Exception:
                pass
            _os.environ["H3_V86_UI_PORT"] = str(_ui_port)
            _os.environ["H3_V86_UI_LOG"] = str(_child_log)
            print("✓ V86 ready. No SystemExit is expected.", flush=True)
            # Do not continue into the full bootstrap after successful reuse.
            _V86_PARENT_DONE = True
            break

    if globals().get("_V86_PARENT_DONE"):
        # Keep the notebook parent out of the CUDA bootstrap/body. The persistent
        # child owns the model and UI.
        pass
    else:
        print("=" * 94)
        print(" MiniMax H3 · CUDA 13.0 PRIVATE TARGET BOOTSTRAP · V86-BW1 · BLACKWELL SM120")
        print("=" * 94)
        print("No venv and no ensurepip. cu130 packages are isolated under /content.")
        print(">>> REQUIRED RUN ID: H3-CU130-ML-SAGE-WHEEL-BW1 <<<")
        print(">>> If your log does not say ML-SAGE-WHEEL / BLACKWELL SM120, you are running an OLD cell/file. <<<")
        print(">>> V86 validates existing safetensors and automatically replaces truncated/corrupt weight files. <<<")

        # Use the already-working parent pip; --target does not invoke ensurepip.
        _pip = [_sys.executable, "-m", "pip"]

        # V86 PARTIAL REUSE: a previous run may already have a perfectly valid
        # Torch 2.11+cu130 target but have failed later while preparing Sage's build
        # frontend. Do not throw away/download the multi-GB Torch/CUDA runtime again.
        _partial_env = _env.copy()
        _partial_env["PYTHONPATH"] = str(_root)
        _partial_env["PYTHONNOUSERSITE"] = "1"
        _torch_only_probe = r"""
import torch
print("PARTIAL-TORCH:", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
assert torch.__version__.startswith("2.11.0+cu130"), torch.__version__
assert str(torch.version.cuda).startswith("13.0"), torch.version.cuda
assert torch.cuda.get_device_capability(0) == (12,0)
x=torch.randn((32,32),device="cuda",dtype=torch.float16); y=x@x
torch.cuda.synchronize()
"""
        _partial_torch_ok = False
        if _root.exists():
            try:
                _pp = _sp.run([_sys.executable, "-c", _textwrap.dedent(_torch_only_probe).strip()],
                              env=_partial_env, text=True, stdout=_sp.PIPE, stderr=_sp.STDOUT,
                              timeout=45)
                _partial_torch_ok = (_pp.returncode == 0)
                if _partial_torch_ok:
                    print((_pp.stdout or "").strip())
                    print(f"✓ V86 partial reuse: keeping existing Torch 2.11+cu130 target at {_root}; skipping Torch reinstall.")
                else:
                    print("V86 partial Torch target rejected; rebuilding private target.")
                    print((_pp.stdout or "")[-2000:])
            except Exception as _e:
                print("V86 partial Torch probe failed:", repr(_e))

        if not _partial_torch_ok:
            _shutil.rmtree(_root, ignore_errors=True)
            _root.mkdir(parents=True, exist_ok=True)

        def _purge_frontend_artifacts(_target):
            """Remove stale build-frontend packages AND dist-info before exact pinning.

            pip --target can leave multiple setuptools-*.dist-info directories after
            repeated upgrades. setuptools.__version__ is metadata-derived, so stale
            78.x metadata can make a real 74.1.3 install report 78.1.0. That is the
            exact failure V45 hit.
            """
            _target = _pl.Path(_target)
            _patterns = (
                "setuptools", "setuptools-*.dist-info", "setuptools-*.egg-info",
                "pkg_resources", "_distutils_hack", "distutils-precedence.pth",
                "wheel", "wheel-*.dist-info", "wheel-*.egg-info",
                "packaging", "packaging-*.dist-info", "packaging-*.egg-info",
            )
            for _pat in _patterns:
                for _p in _target.glob(_pat):
                    try:
                        if _p.is_dir() and not _p.is_symlink():
                            _shutil.rmtree(_p, ignore_errors=True)
                        else:
                            _p.unlink(missing_ok=True)
                    except Exception:
                        pass

        _purge_frontend_artifacts(_root)
        _run_checked(_pip + [
            "install", "--no-cache-dir", "--no-deps", "--upgrade", "--target", str(_root),
            "wheel==0.43.0", "packaging==23.2", "setuptools==74.1.3", "ninja"
        ], title="[1/6] Installing private bootstrap helpers")

        if not _partial_torch_ok:
            _run_checked(_pip + [
                "install", "--no-cache-dir", "--upgrade", "--target", str(_root),
                "torch==2.11.0", "torchvision==0.26.0", "torchaudio==2.11.0",
                "--index-url", "https://download.pytorch.org/whl/cu130"
            ], title="[2/5] Installing official PyTorch 2.11.0 + cu130")
        else:
            print("[2/5] SKIP · existing private Torch 2.11.0+cu130 is valid")

        # Child import isolation: private target FIRST, then normal stdlib/site paths.
        _child_env = _env.copy()
        _child_env["PYTHONPATH"] = str(_root)
        _child_env["PYTHONNOUSERSITE"] = "1"

        _verify_torch = r"""
    import torch, sys
    print("python:", sys.version)
    print("torch:", torch.__version__)
    print("torch file:", torch.__file__)
    print("torch CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    print("CC:", torch.cuda.get_device_capability(0))
    assert torch.__version__.startswith("2.11.0")
    assert str(torch.version.cuda).startswith("13.0"), torch.version.cuda
    assert torch.cuda.get_device_capability(0) == (12,0)
    """
        print("V86 bootstrap fix: embedded python -c probes are de-indented before execution.")
        _run_checked([_sys.executable, "-c", _textwrap.dedent(_verify_torch).strip()], env=_child_env,
                     title="VERIFY · private torch cu130")

        # PyTorch cu130 supplies the CUDA runtime. Sage source compilation still
        # needs nvcc. V86 checks the preserved private CUDA 13 compiler target FIRST
        # so a rerun after a later bootstrap failure does not redownload ~1GB of
        # compiler packages merely because /usr/local/cuda still points at 12.8.
        _private_existing_nvcc = [x for x in _cuda_pkg_root.glob("nvidia/**/bin/nvcc") if x.is_file()]
        _nvcc = str(_private_existing_nvcc[0]) if _private_existing_nvcc else _shutil.which("nvcc")
        if _nvcc:
            _nv = _run_checked([_nvcc, "--version"], env=_child_env)
            _is13 = "release 13." in (_nv.stdout or "")
            if _is13 and _private_existing_nvcc:
                print("✓ V86 compiler reuse: existing private CUDA 13 nvcc found; skipping compiler reinstall.")
        else:
            _is13 = False

        if not _is13:
            _run_checked(_pip + [
                "install", "--no-cache-dir", "--upgrade", "--target", str(_cuda_pkg_root),
                "--extra-index-url", "https://pypi.nvidia.com",
                "cuda-toolkit[nvcc,cccl,cudart,cublas,cusparse,cusolver,nvrtc]==13.0.2",
                "nvidia-nvvm==13.0.88",
                "nvidia-cuda-crt==13.0.88",
                "nvidia-nvjitlink==13.0.88",
            ], title="[3/8] Installing coherent CUDA Toolkit 13.0.2 compiler/runtime support")

        _probe = r"""
    import pathlib, os
    root=pathlib.Path(os.environ["H3_CUDA_COMPILER_ROOT"])
    hits=list(root.glob("nvidia/**/bin/nvcc"))
    if hits: print(hits[0].parent.parent)
    """
        _p = _run_checked([_sys.executable, "-c", _textwrap.dedent(_probe).strip()],
                          env={**_child_env, "H3_CUDA_COMPILER_ROOT": str(_cuda_pkg_root)})
        _lines = [x.strip() for x in (_p.stdout or "").splitlines() if x.strip()]
        if _lines:
            _cuda_home = _lines[-1]
        elif _nvcc and _is13:
            _cuda_home = str(_pl.Path(_nvcc).resolve().parent.parent)
        else:
            raise RuntimeError("CUDA 13 torch works, but no CUDA 13 nvcc could be located.")

        _child_env["CUDA_HOME"] = _cuda_home
        _child_env["CUDA_PATH"] = _cuda_home
        _child_env["PATH"] = f"{_cuda_home}/bin:" + _child_env.get("PATH", "")
        _child_env["TORCH_CUDA_ARCH_LIST"] = "12.0"
        _child_env["MAX_JOBS"] = "8"
        _child_env["EXT_PARALLEL"] = "4"
        _child_env["NVCC_APPEND_FLAGS"] = ""
        print("CUDA_HOME:", _cuda_home)

        # Install Comfy requirements privately without allowing them to replace
        # the selected torch trio.
        _comfy_req = _pl.Path("/content/ComfyUI/requirements.txt")
        if _comfy_req.exists():
            _filtered = _pl.Path("/content/comfy_requirements_no_torch_v35.txt")
            _keep=[]
            for _line in _comfy_req.read_text().splitlines(True):
                _s=_line.strip().lower()
                _pkg=_re.split(r"[<>=!~\[ ;]", _s, 1)[0] if _s else ""
                if _pkg in {"torch","torchvision","torchaudio"}:
                    continue
                _keep.append(_line)
            _filtered.write_text("".join(_keep))
            _run_checked(_pip + [
                "install", "--no-cache-dir", "--upgrade", "--no-deps", "--target", str(_root),
                "-r", str(_filtered)
            ], env=_child_env, title="[4/6] Installing ComfyUI packages WITHOUT replacing pinned torch")
            # V86: requirements are installed with --no-deps, so they cannot replace
            # Torch. Re-downloading Torch + every CUDA dependency here was redundant,
            # slow, and was the step that reintroduced setuptools 78.1.0 in V45.
            _verify_after_comfy = r"""
import torch
print("post-Comfy torch:", torch.__version__, "CUDA:", torch.version.cuda)
assert torch.__version__.startswith("2.11.0+cu130")
assert str(torch.version.cuda).startswith("13.0")
"""
            _run_checked([_sys.executable, "-c", _textwrap.dedent(_verify_after_comfy).strip()],
                         env=_child_env, title="[5/7] VERIFY · Torch pin survived Comfy install")

        # Sage is wheel-only. No setuptools/ninja preparation is performed for a
        # Sage source build. The CUDA compiler target below remains available for
        # H3-Optimizations and other runtime CUDA extensions.
        print("[6/7] MissingLink Sage policy · source build disabled · prebuilt wheel required")

        # V86: the compiler target was already installed/verified above. Do not
        # force-reinstall ~1GB of CUDA packages a second time. We verify the private
        # nvcc below and only the earlier [3/8] branch installs it when needed.
        print("[7/8] REUSE · coherent CUDA Toolkit compiler target")

        _find_nvcc = r"""
    import pathlib, os
    root = pathlib.Path(os.environ["H3_CUDA_COMPILER_ROOT"])
    hits = [p for p in root.glob("nvidia/**/bin/nvcc") if p.is_file()]
    for p in hits:
        print(p)
    """
        _nv = _run_checked([_sys.executable, "-c", _textwrap.dedent(_find_nvcc).strip()],
                           env={**_child_env, "H3_CUDA_COMPILER_ROOT": str(_cuda_pkg_root)},
                           title="VERIFY · locating isolated CUDA 13 nvcc")
        _nvcc_hits = [x.strip() for x in (_nv.stdout or "").splitlines()
                      if x.strip().endswith("/nvcc")]
        if not _nvcc_hits:
            raise RuntimeError("CUDA 13 compiler package installed, but no nvcc executable exists.")
        _private_nvcc = _nvcc_hits[-1]
        _cuda_home = str(_pl.Path(_private_nvcc).resolve().parent.parent)
        _child_env["CUDA_HOME"] = _cuda_home
        _child_env["CUDA_PATH"] = _cuda_home
        _child_env["PATH"] = f"{_cuda_home}/bin:" + _child_env.get("PATH", "")
        print("FINAL CUDA_HOME:", _cuda_home)
        print("FINAL nvcc:", _private_nvcc)

        # CUDA 13 moved libcudacxx/Thrust/CUB under include/cccl. Sage's host C++
        # compilation includes cuda_fp16.h, which itself includes <nv/target>.
        # The pip nvcc wheel does not make that relocated path implicit, so locate
        # the official CUDA 13.0 CCCL wheel's nv/target and add its parent.
        _nv_target_hits = [p for p in _cuda_pkg_root.glob("nvidia/**/include/**/nv/target") if p.is_file()]
        if not _nv_target_hits:
            _nv_target_hits = [p for p in _cuda_pkg_root.glob("**/nv/target") if p.is_file()]
        if not _nv_target_hits:
            raise RuntimeError(
                "CUDA 13 CCCL headers were installed but nv/target is missing. "
                "Expected nvidia-cuda-cccl==13.0.85 to provide it."
            )
        _nv_target = _nv_target_hits[0].resolve()
        _cccl_include = str(_nv_target.parent.parent)
        print("CCCL nv/target:", _nv_target)
        print("CCCL include root:", _cccl_include)
        _old_cplus = _child_env.get("CPLUS_INCLUDE_PATH", "")
        _child_env["CPLUS_INCLUDE_PATH"] = _cccl_include + ((":" + _old_cplus) if _old_cplus else "")
        _old_cpath = _child_env.get("CPATH", "")

        # Aggregate NVIDIA dev headers from the coherent compiler toolkit and Torch target.
        # v12 fixed <nv/target> but then Torch CUDAContextLight failed on <cusparse.h>.
        _build_include_dirs = []
        for _base in (_cuda_pkg_root, _root):
            for _inc in _base.glob("nvidia/**/include"):
                if _inc.is_dir():
                    _s = str(_inc.resolve())
                    if _s not in _build_include_dirs:
                        _build_include_dirs.append(_s)
        if _cccl_include not in _build_include_dirs:
            _build_include_dirs.insert(0, _cccl_include)
        print("CUDA build include dirs:", len(_build_include_dirs))
        for _d in _build_include_dirs:
            print("  INCLUDE:", _d)
        # v15: DO NOT inject CUDA/CCCL headers through CPATH/CPLUS_INCLUDE_PATH.
        # nvcc must control its own CUDA header order. v14 globally injected
        # CUDA_HOME/include + CCCL libc++ and caused cuda_bf16.hpp builtin failures.
        # Preserve only the caller's original host include environment here.
        if _old_cplus:
            _child_env["CPLUS_INCLUDE_PATH"] = _old_cplus
        else:
            _child_env.pop("CPLUS_INCLUDE_PATH", None)
        if _old_cpath:
            _child_env["CPATH"] = _old_cpath
        else:
            _child_env.pop("CPATH", None)

        _required_headers = ("nv/target", "cuda_fp16.h", "cusparse.h", "cublas_v2.h", "cusolverDn.h")
        for _hdr in _required_headers:
            _hits = []
            for _d in _build_include_dirs:
                _p = _pl.Path(_d) / _hdr
                if _p.is_file():
                    _hits.append(str(_p))
            print("HEADER", _hdr, "=>", _hits[:3])
            if not _hits:
                raise RuntimeError(f"Required CUDA development header missing: {_hdr}")

        # Prove the exact header chains that killed v11 and v12 before building Sage.
        _probe_cpp = _pl.Path("/content/h3_cuda13_cccl_probe.cpp")
        _probe_cpp.write_text("#include <cuda_fp16.h>\n#include <nv/target>\nint main(){return 0;}\n")
        _run_checked([
            "c++", "-std=c++17", "-fsyntax-only",
            "-I", f"{_root}/torch/include",
            "-I", f"{_root}/torch/include/torch/csrc/api/include",
            *sum((["-I", _d] for _d in _build_include_dirs), []),
            str(_probe_cpp)
        ], env=_child_env, title="VERIFY · Torch CUDA headers + CCCL + cuSPARSE host compile")

        _nvver = _run_checked([_private_nvcc, "--version"], env=_child_env,
                              title="VERIFY · isolated private nvcc executes")
        if "release 13." not in (_nvver.stdout or ""):
            raise RuntimeError("Private nvcc is not CUDA 13.x:\\n" + (_nvver.stdout or ""))

        # v12 accidentally mixed nvcc 13.0 with latest nvvm/crt 13.3, producing PTX 9.3
        # that the CUDA-13.0 ptxas (PTX 9.0) could not assemble. Verify a coherent toolchain.
        _ptxas_hits = [p for p in _cuda_pkg_root.glob("nvidia/**/bin/ptxas") if p.is_file()]
        if not _ptxas_hits:
            raise RuntimeError("Coherent CUDA 13.0.2 toolkit has no ptxas.")
        _private_ptxas = str(_ptxas_hits[0].resolve())
        print("FINAL ptxas:", _private_ptxas)
        _run_checked([_private_ptxas, "--version"], env=_child_env,
                     title="VERIFY · coherent CUDA 13.0 ptxas")
        _cuda_probe = _pl.Path("/content/h3_cuda13_sm120_probe.cu")
        _cuda_probe.write_text('extern "C" __global__ void k(float* x){ if(threadIdx.x==0) x[0]+=1.0f; }\n')
        _nvcc_probe_env = dict(_child_env)
        _nvcc_probe_env.pop("CPATH", None)
        _nvcc_probe_env.pop("CPLUS_INCLUDE_PATH", None)
        _run_checked([
            _private_nvcc, "-std=c++17", "-c", "-arch=sm_120",
            str(_cuda_probe), "-o", "/content/h3_cuda13_sm120_probe.o"
        ], env=_nvcc_probe_env, title="VERIFY · clean nvcc→ptxas SM120 object compile")

        # v11 failsafe: install CUPTI in its own immutable target. This never touches
        # Torch's nvidia namespace and guarantees libcupti.so.13 remains available.
        _run_checked(_pip + [
            "install", "--no-cache-dir", "--upgrade", "--force-reinstall",
            "--target", str(_cuda_runtime_extra),
            "--extra-index-url", "https://pypi.nvidia.com",
            "nvidia-cuda-cupti==13.0.85",
        ], env=_child_env, title="[7.5/8] Installing isolated CUDA 13 CUPTI failsafe")

        # v11: runtime libs come from pristine Torch target + isolated CUPTI target.
        _libdirs = []
        for _base in (_root, _cuda_runtime_extra):
            for _pat in ("nvidia/**/lib", "nvidia/**/lib64", "cuda/**/lib", "cuda/**/lib64"):
                for _p in _base.glob(_pat):
                    if _p.is_dir():
                        _s = str(_p.resolve())
                        if _s not in _libdirs:
                            _libdirs.append(_s)
        _old_ld = _child_env.get("LD_LIBRARY_PATH", "")
        _child_env["LD_LIBRARY_PATH"] = ":".join(_libdirs + ([_old_ld] if _old_ld else []))
        print("Private CUDA library dirs:", len(_libdirs))

        _verify_dynamic = r"""
    import os, pathlib, ctypes
    root = pathlib.Path(os.environ["H3_PRIVATE_ROOT"])
    extra = pathlib.Path(os.environ["H3_CUPTI_ROOT"])
    hits = []
    for base in (root, extra):
        hits += list(base.glob("nvidia/**/lib/libcupti.so.13"))
        hits += list(base.glob("nvidia/**/lib64/libcupti.so.13"))
    print("libcupti hits:", [str(x) for x in hits])
    if not hits:
        raise RuntimeError("libcupti.so.13 absent even after isolated CUPTI failsafe install.")
    ctypes.CDLL(str(hits[0]))
    ctypes.CDLL("libcupti.so.13")
    print("libcupti.so.13 load: OK")
    import torch
    print("torch:", torch.__version__, "CUDA:", torch.version.cuda)
    print("torch file:", torch.__file__)
    assert torch.__version__.startswith("2.11.0+cu130")
    x=torch.randn((64,64), device="cuda", dtype=torch.float16)
    y=x@x
    torch.cuda.synchronize()
    print("torch CUDA smoke: OK", float(y[0,0]))
    """
        _run_checked([_sys.executable, "-c", _textwrap.dedent(_verify_dynamic).strip()],
                     env={**_child_env,
                          "H3_PRIVATE_ROOT": str(_root),
                          "H3_CUPTI_ROOT": str(_cuda_runtime_extra)},
                     title="VERIFY · Torch cu130 + isolated CUPTI + real CUDA matmul")

        # ------------------------------------------------------------------
        # MissingLink SageAttention wheel ONLY — no GitHub/PyPI/source fallback.
        # missinglink.build serves this filename from the dedicated
        # MissingLinkBuilder/wheels HF Storage Bucket.
        # ------------------------------------------------------------------
        _ml_token = (_child_env.get("MISSING_LINK_TOKEN") or "").strip()
        if not _ml_token:
            raise RuntimeError(
                "MISSING_LINK_TOKEN is required to install the MissingLink SageAttention SM120 wheel."
            )

        # Remove Sage left by older source-building cells before installing the
        # published binary. FAST REUSE later requires the provenance marker below.
        for _pat in ("sageattention", "sageattention-*.dist-info", "sageattention-*.egg-info"):
            for _p in _root.glob(_pat):
                try:
                    if _p.is_dir() and not _p.is_symlink():
                        _shutil.rmtree(_p, ignore_errors=True)
                    else:
                        _p.unlink(missing_ok=True)
                except Exception:
                    pass
        (_root / _ML_SAGE_MARKER).unlink(missing_ok=True)

        _sage_wheel_local = _pl.Path("/content") / _ML_SAGE_WHEEL
        print(f"[8/8] Downloading required MissingLink SageAttention wheel -> {_ML_SAGE_WHEEL}", flush=True)
        try:
            import urllib.request as _sage_urlreq
            _req = _sage_urlreq.Request(
                _ML_SAGE_URL,
                headers={
                    "x-api-key": _ml_token,
                    "Authorization": "Bearer " + _ml_token,
                    "User-Agent": "MissingLink-H3-SageWheel/1",
                    "Accept": "application/octet-stream",
                },
            )
            with _sage_urlreq.urlopen(_req, timeout=180) as _resp, open(_sage_wheel_local, "wb") as _fh:
                _shutil.copyfileobj(_resp, _fh)
        except Exception as _e:
            raise RuntimeError(
                "Required MissingLink SageAttention wheel download failed. "
                "This UI intentionally has NO source-build fallback. "
                f"Wheel: {_ML_SAGE_WHEEL}\nUnderlying error: {_e}"
            ) from _e

        if not _sage_wheel_local.exists() or _sage_wheel_local.stat().st_size < 5_000_000:
            raise RuntimeError(
                f"MissingLink SageAttention wheel is missing or implausibly small: {_sage_wheel_local}"
            )

        import zipfile as _zipfile
        try:
            with _zipfile.ZipFile(_sage_wheel_local, "r") as _zf:
                _names = set(_zf.namelist())
                _has_pkg = "sageattention/__init__.py" in _names
                _has_fused = any(n.startswith("sageattention/_fused") and n.endswith(".so") for n in _names)
                # Sage 2.2 dispatches Blackwell through its sm89-family FP8 extension.
                _has_qattn = any(n.startswith("sageattention/_qattn_sm89") and n.endswith(".so") for n in _names)
                if not (_has_pkg and _has_fused and _has_qattn):
                    raise RuntimeError(
                        "wheel lacks required compiled Sage extensions "
                        f"(pkg={_has_pkg}, fused={_has_fused}, qattn={_has_qattn})"
                    )
        except Exception as _e:
            raise RuntimeError(f"Invalid MissingLink SageAttention wheel: {_e}") from _e

        _run_checked([
            _sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps",
            "--force-reinstall", "--target", str(_root), str(_sage_wheel_local),
        ], env=_child_env, title="[8/8] Installing MissingLink SageAttention 2.2.0 · cu130 · sm120 wheel")

        _verify = r"""
    import torch, pathlib
    print("torch:", torch.__version__, "CUDA:", torch.version.cuda)
    print("torch file:", torch.__file__)
    assert torch.__version__.startswith("2.11.0+cu130"), torch.__version__
    assert str(torch.version.cuda).startswith("13.0"), torch.version.cuda
    from sageattention import sageattn
    import sageattention
    print("sage:", sageattention.__file__)
    q=torch.randn(1,24,1024,128,device="cuda",dtype=torch.bfloat16)
    k=torch.randn_like(q); v=torch.randn_like(q)
    with torch.no_grad():
        y=sageattn(q,k,v,tensor_layout="HND",is_causal=False)
    torch.cuda.synchronize()
    print("Sage BF16 sm120 self-test:", tuple(y.shape), "OK")
    """
        _run_checked([_sys.executable, "-c", _textwrap.dedent(_verify).strip()], env=_child_env,
                     title="VERIFY · cu130 + MissingLink SageAttention sm120 wheel")
        (_root / _ML_SAGE_MARKER).write_text(_ML_SAGE_WHEEL)
        print(f"✓ MissingLink Sage wheel provenance marker written: {_root / _ML_SAGE_MARKER}", flush=True)

        print("\nLaunching V86 production UI with private cu130 + MissingLink Sage SM120 wheel first on PYTHONPATH.\n")
        _child_env["H3_CU130_CHILD"] = "1"
        _child_env["H3_UI_BLOCKING_CHILD"] = "1"
        _ui_port = _pick_ui_port()
        _child_env["H3_UI_PORT"] = str(_ui_port)
        print(f"\nH3 V86 PRODUCTION UI · starting persistent freshly-built cu130 child on port {_ui_port}\n", flush=True)
        _proc, _child_log = _start_ui_child(_self, _child_env, _ui_port)
        _wait_for_ui(_proc, _ui_port, _child_log)
        _show_child_ui(_ui_port, _proc.pid)
        _os.environ["H3_V86_UI_PID"] = str(_proc.pid)
        try:
            _pl.Path("/content/.missinglink_h3_ui_child.pid").write_text(str(_proc.pid))
        except Exception:
            pass
        _os.environ["H3_V86_UI_PORT"] = str(_ui_port)
        _os.environ["H3_V86_UI_LOG"] = str(_child_log)
        print("✓ V86 ready. No SystemExit is expected.", flush=True)

# Child continues below with private torch+cu130 and Sage sm120 first on PYTHONPATH.
if _CU130_CHILD:

    import os, re, sys, gc, time, json, uuid, stat, shutil, socket, asyncio, base64, io
    import threading, subprocess, traceback, urllib.request

    # Parent chooses a free port and passes it to this isolated UI process.
    UI_PORT = int(os.environ.get("H3_UI_PORT", str(UI_PORT)))

    # Must be set BEFORE torch initialises CUDA. The DiT/VAE handoff fragments the
    # allocator badly; expandable segments let freed blocks be reused across sizes.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    try: sys.stdout.reconfigure(line_buffering=True, write_through=True)
    except Exception: pass

    # Capture the real Python stdout/stderr stream while still forwarding it to the
    # Colab cell. The browser UI reads this bounded ring buffer, so ComfyUI/model
    # loader/sampler messages remain visible during generation instead of being hidden.
    from collections import deque
    _CONSOLE_LOCK = threading.Lock()
    _CONSOLE_LINES = deque(maxlen=6000)
    _CONSOLE_SEQ = 0

    def _console_push(text, stream="stdout"):
        global _CONSOLE_SEQ
        text = str(text).replace("\r", "\n")
        for line in text.splitlines():
            if not line:
                continue
            with _CONSOLE_LOCK:
                _CONSOLE_SEQ += 1
                _CONSOLE_LINES.append((_CONSOLE_SEQ, stream, line))

    class _ConsoleTee:
        def __init__(self, original, stream):
            self.original = original
            self.stream = stream
            self.pending = ""
        def write(self, data):
            data = str(data)
            try:
                self.original.write(data)
                self.original.flush()
            except Exception:
                pass
            self.pending += data.replace("\r", "\n")
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                if line:
                    _console_push(line, self.stream)
            return len(data)
        def flush(self):
            try: self.original.flush()
            except Exception: pass
        def isatty(self):
            try: return self.original.isatty()
            except Exception: return False
        @property
        def encoding(self):
            return getattr(self.original, "encoding", "utf-8")
        def fileno(self):
            return self.original.fileno()

    if not isinstance(sys.stdout, _ConsoleTee):
        sys.stdout = _ConsoleTee(sys.stdout, "stdout")
    if not isinstance(sys.stderr, _ConsoleTee):
        sys.stderr = _ConsoleTee(sys.stderr, "stderr")

    def log(m): print(m, flush=True)

    log("="*74)
    log("  MiniMax H3 · Standalone Auto GPU Studio   (Blackwell + A100 80/40GB + T4 Q4 Dynamic VRAM)")
    log("="*74)

    # ── MissingLink access gate ───────────────────────────────────────────────
    MACHINE = os.environ.get('MACHINE', 'a100')
    ML_OK, ML_AUTH_ERROR = _validate_missinglink_token(force=False)
    if not ML_OK:
        raise SystemExit(
            "MissingLink notebook identity validation failed before UI startup: "
            + (ML_AUTH_ERROR or "unknown auth error")
            + f"\nFree Google sign-in: {MISSING_LINK_SIGNIN_URL}"
        )
    REQUESTED_GPU_PROFILE = (os.environ.get("H3_GPU_PROFILE") or "blackwell_sm120").strip().lower()
    LOWVRAM_T4_REQUESTED = REQUESTED_GPU_PROFILE == "t4_16gb"
    A100_REQUESTED = REQUESTED_GPU_PROFILE in {"a100_80gb", "a100_40gb"}

    # ── ComfyUI source bootstrap ────────────────────────────────────────────────
    # A fresh Colab can have /content/ComfyUI/models populated by this studio while
    # the actual ComfyUI Python source is absent. Detect that case before importing
    # torch/comfy. If needed, merge the official ComfyUI source into COMFY_DIR while
    # preserving the huge models/ directory that may already contain downloaded H3
    # weights. PyTorch itself is deliberately excluded from the requirements install
    # so Colab's working CUDA build is not replaced.
    def _is_comfy_source(root):
        return (os.path.isfile(os.path.join(root, "nodes.py")) and
                os.path.isdir(os.path.join(root, "comfy")) and
                os.path.isfile(os.path.join(root, "comfy_extras", "nodes_minimax_h3.py")))

    def _fetch_source_archive(urls, work_key, min_bytes=10000):
        """Fetch/extract a GitHub source archive without invoking git at all."""
        import tarfile as _tarfile
        safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(work_key))
        archive = f"/content/_h3_{safe_key}.tar.gz"
        unpack = f"/content/_h3_{safe_key}_unpack"
        errors = []
        for url in urls:
            try:
                try: os.remove(archive)
                except FileNotFoundError: pass
                shutil.rmtree(unpack, ignore_errors=True)
                os.makedirs(unpack, exist_ok=True)
                log(f"  ↓ {work_key} archive -> {url}")
                ok = False
                curl = shutil.which("curl")
                if curl:
                    rr = subprocess.run([
                        curl, "-fL", "--retry", "6", "--retry-delay", "2",
                        "--retry-all-errors", "--connect-timeout", "30",
                        "--max-time", "300", "-A", "Mozilla/5.0 H3-NoGitBootstrap/49",
                        "-o", archive, url,
                    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    ok = rr.returncode == 0 and os.path.isfile(archive) and os.path.getsize(archive) >= min_bytes
                    if not ok:
                        errors.append(f"curl {url}: rc={rr.returncode}\n{rr.stdout[-1200:]}")
                if not ok:
                    try:
                        import urllib.request as _urlreq
                        req = _urlreq.Request(url, headers={
                            "User-Agent": "Mozilla/5.0 H3-NoGitBootstrap/49",
                            "Accept": "application/octet-stream",
                        })
                        with _urlreq.urlopen(req, timeout=120) as resp, open(archive, "wb") as fh:
                            shutil.copyfileobj(resp, fh)
                        ok = os.path.isfile(archive) and os.path.getsize(archive) >= min_bytes
                    except Exception as e:
                        errors.append(f"urllib {url}: {e!r}")
                if not ok:
                    continue

                with _tarfile.open(archive, "r:gz") as tf:
                    try:
                        tf.extractall(unpack, filter="data")
                    except TypeError:
                        tf.extractall(unpack)
                roots = [os.path.join(unpack, n) for n in os.listdir(unpack)
                         if os.path.isdir(os.path.join(unpack, n))]
                if len(roots) == 1:
                    log(f"  ✓ {work_key} source extracted without git")
                    return roots[0]
                # GitHub archives should have a single top-level directory. If not,
                # accept the unpack root only if it contains obvious source files.
                if roots:
                    log(f"  ✓ {work_key} archive extracted ({len(roots)} roots)")
                    return unpack
                errors.append(f"{url}: archive extracted no source directory")
            except Exception as e:
                errors.append(f"{url}: {e!r}")
        raise RuntimeError(
            f"Could not fetch {work_key} source archive without git.\n" +
            "\n---\n".join(errors[-6:])
        )

    def _ensure_comfyui_source():
        global COMFY_DIR

        candidates = []
        for c in (
            os.environ.get("COMFY_DIR", "").strip(),
            COMFY_DIR,
            "/content/Standalone-Extras/ComfyUI",
            os.path.abspath(os.path.join(os.getcwd(), "..", "ComfyUI")),
        ):
            if c and c not in candidates:
                candidates.append(c)

        for c in candidates:
            if _is_comfy_source(c):
                COMFY_DIR = c
                log(f"✓ ComfyUI source: {COMFY_DIR}")
                return

        target = COMFY_DIR
        os.makedirs(target, exist_ok=True)
        log("  ↓ ComfyUI source missing — fetching official Comfy-Org/ComfyUI archive (NO GIT)")
        src_root = _fetch_source_archive([
            "https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/refs/heads/master",
            "https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/refs/heads/main",
            "https://github.com/Comfy-Org/ComfyUI/archive/refs/heads/master.tar.gz",
            "https://github.com/Comfy-Org/ComfyUI/archive/refs/heads/main.tar.gz",
        ], "ComfyUI", min_bytes=100000)

        # Merge source into target but never overwrite/delete models/. This works
        # even when the downloader has already created /content/ComfyUI/models.
        for item in os.listdir(src_root):
            if item in (".git", "models"):
                continue
            s = os.path.join(src_root, item)
            d = os.path.join(target, item)
            if os.path.isdir(s):
                shutil.copytree(s, d, dirs_exist_ok=True)
            else:
                shutil.copy2(s, d)
        log(f"✓ ComfyUI source archive merged into {target} without git")

        if not _is_comfy_source(target):
            raise RuntimeError(
                f"ComfyUI bootstrap finished but required H3 source files are missing in {target}")

        # Install ComfyUI dependencies except torch/torchvision/torchaudio; replacing
        # Colab's CUDA PyTorch build here can break the pinned Blackwell/cu130 runtime.
        req = os.path.join(target, "requirements.txt")
        if os.path.isfile(req):
            filtered = "/tmp/comfy_requirements_no_torch.txt"
            keep = []
            with open(req, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip().lower()
                    pkg = re.split(r"[<>=!~\[ ;]", s, 1)[0]
                    if pkg in {"torch", "torchvision", "torchaudio"}:
                        continue
                    keep.append(line)
            with open(filtered, "w", encoding="utf-8") as f:
                f.writelines(keep)
            log("  ↓ installing ComfyUI Python dependencies (keeping existing CUDA PyTorch)")
            rr = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", filtered],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if rr.returncode != 0:
                raise RuntimeError("ComfyUI dependency install failed:\n" + rr.stdout[-2500:])

        log(f"✓ ComfyUI source bootstrapped: {target}")

    _ensure_comfyui_source()
    from h3_comfy_deps import ensure_comfy_extensions
    ensure_comfy_extensions(COMFY_DIR)

    subprocess.run(["pkill","-9","-f","ComfyUI/main.py"], check=False)
    subprocess.run(["pkill","-9","-f","cloudflared"], check=False)

    # ComfyUI-Manager breaks library-mode import: it reaches for
    # PromptServer.instance, which only exists when the server is running.
    for cand in ("ComfyUI-Manager", "ComfyUI-Manager.off"):
        p = os.path.join(COMFY_DIR, "custom_nodes", cand)
        if os.path.isdir(p):
            shutil.move(p, "/content/_mgr_disabled_" + uuid.uuid4().hex[:4])

    # Fast-start: avoid invoking pip on every rerun when imports already work.
    import importlib.util as _importlib_util
    _pkg_imports = {"flask":"flask", "nest_asyncio":"nest_asyncio", "av":"av", "huggingface_hub":"huggingface_hub"}
    _missing_pkgs = [pkg for pkg, mod in _pkg_imports.items() if _importlib_util.find_spec(mod) is None]
    if _missing_pkgs:
        log("  ↓ installing missing Python packages: " + ", ".join(_missing_pkgs))
        subprocess.run([sys.executable,"-m","pip","install","-q",*_missing_pkgs], check=False)
    else:
        log("✓ Python runtime packages already present · pip step skipped")

    # T4 / <=18.5 GiB profile: install molbal's maintained ComfyUI-GGUF fork,
    # which includes MiniMax-H3 support and a Dynamic VRAM loader. Keep this out
    # of the Blackwell path so V86-BW1 remains unchanged.
    GGUF_NODE_DIR = os.path.join(COMFY_DIR, "custom_nodes", "ComfyUI-GGUF")
    if LOWVRAM_T4_REQUESTED:
        if FAST_STARTUP and os.path.isfile(os.path.join(GGUF_NODE_DIR, "__init__.py")):
            log("✓ ComfyUI-GGUF reused from prebuilt/local custom_nodes · network refresh skipped")
        else:
            log("  ↓ T4 low-VRAM dependency: molbal/ComfyUI-GGUF (MiniMax-H3 Dynamic VRAM)")
            gguf_src = _fetch_source_archive([
                "https://codeload.github.com/molbal/ComfyUI-GGUF/tar.gz/refs/heads/main",
                "https://github.com/molbal/ComfyUI-GGUF/archive/refs/heads/main.tar.gz",
            ], "ComfyUI-GGUF", min_bytes=10000)
            shutil.rmtree(GGUF_NODE_DIR, ignore_errors=True)
            os.makedirs(os.path.dirname(GGUF_NODE_DIR), exist_ok=True)
            shutil.copytree(gguf_src, GGUF_NODE_DIR, dirs_exist_ok=True)
            req = os.path.join(GGUF_NODE_DIR, "requirements.txt")
            if os.path.isfile(req):
                rr = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", req],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if rr.returncode != 0:
                    raise RuntimeError("ComfyUI-GGUF dependency install failed:\n" + rr.stdout[-3000:])
            log("✓ ComfyUI-GGUF ready · molbal/main · T4 Dynamic VRAM loader enabled")

    # Current ComfyUI initializes comfy-aimdo BEFORE torch/model_management during
    # normal main.py startup. This studio imports ComfyUI as a library, so reproduce
    # that ordering explicitly for T4. The previous T4 leg only set args.lowvram,
    # leaving comfy.memory_management.aimdo_enabled=False; molbal's Dynamic GGUF
    # loader correctly refused to run in that state.
    _aimdo_control = None
    _AIMDO_CONTROL_PREINIT = False
    if LOWVRAM_T4_REQUESTED:
        if COMFY_DIR not in sys.path:
            sys.path.insert(0, COMFY_DIR)
        try:
            import comfy.options as _pre_comfy_options
            _pre_comfy_options.enable_args_parsing(False)
            from comfy.cli_args import args as _pre_args
            _pre_args.reserve_vram = T4_RESERVE_VRAM_GIB
            if hasattr(_pre_args, "enable_dynamic_vram"):
                _pre_args.enable_dynamic_vram = True
            if hasattr(_pre_args, "disable_dynamic_vram"):
                _pre_args.disable_dynamic_vram = False
            if hasattr(_pre_args, "highvram"):
                _pre_args.highvram = False
            if hasattr(_pre_args, "gpu_only"):
                _pre_args.gpu_only = False
            if hasattr(_pre_args, "novram"):
                _pre_args.novram = False
            if hasattr(_pre_args, "cpu"):
                _pre_args.cpu = False
            if hasattr(_pre_args, "lowvram"):
                _pre_args.lowvram = True

            import comfy_aimdo.control as _aimdo_control
            _simple_headroom = int(T4_RESERVE_VRAM_GIB * 1024**3)
            try:
                _aimdo_control.init(
                    simple_vram_headroom=_simple_headroom,
                    nvml_pressure=not bool(getattr(_pre_args, "disable_nvml_pressure", False)),
                )
            except TypeError:
                try:
                    _aimdo_control.init(simple_vram_headroom=_simple_headroom)
                except TypeError:
                    _aimdo_control.init()
            _AIMDO_CONTROL_PREINIT = True
            log(f"  ✓ T4 DynamicVRAM controller pre-init complete · headroom {T4_RESERVE_VRAM_GIB:.1f} GiB")
        except Exception as _e:
            raise RuntimeError(
                "Could not pre-initialize Comfy DynamicVRAM/Aimdo for the T4 profile. "
                f"Current ComfyUI + comfy-aimdo are required: {_e}"
            ) from _e

    # ── V30: install/update H3-Optimizations before nodes.init_extra_nodes() ─────
    # H3 sparse optimization nodes are enabled on Blackwell and A100. T4 stays
    # dense SDPA and deliberately does not depend on the sparse-node pack.
    H3OPT_DIR = os.path.join(COMFY_DIR, "custom_nodes", "H3-Optimizations")
    _h3opt_commit = ""
    if not LOWVRAM_T4_REQUESTED:
        try:
            if FAST_STARTUP and os.path.isfile(os.path.join(H3OPT_DIR, "__init__.py")):
                _h3opt_commit = "reused-local"
                log("✓ H3-Optimizations reused from local custom_nodes · network refresh skipped")
            else:
                src_root = _fetch_source_archive([
                    "https://codeload.github.com/Zironic/H3-Optimizations/tar.gz/refs/heads/main",
                    "https://github.com/Zironic/H3-Optimizations/archive/refs/heads/main.tar.gz",
                ], "H3-Optimizations", min_bytes=10000)
                shutil.rmtree(H3OPT_DIR, ignore_errors=True)
                os.makedirs(os.path.dirname(H3OPT_DIR), exist_ok=True)
                shutil.copytree(src_root, H3OPT_DIR, dirs_exist_ok=True)
                if not os.path.isfile(os.path.join(H3OPT_DIR, "__init__.py")):
                    raise RuntimeError("H3-Optimizations archive is missing __init__.py")
                _h3opt_commit = "archive-main"
                log("✓ H3-Optimizations ready · archive main · NO GIT")
        except Exception as _e:
            raise RuntimeError("MiniMax H3 Studio requires H3-Optimizations sparse nodes: " + repr(_e))
    else:
        log("✓ T4 low-VRAM: sparse/Kitchen node pack skipped; dense PyTorch SDPA only")

    import torch, numpy as np
    from PIL import Image, ImageOps
    try:
        import av
    except Exception:
        av = None
    try:
        import torchaudio
    except Exception:
        torchaudio = None

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device. Runtime -> Change runtime type -> GPU.")

    if LOWVRAM_T4_REQUESTED:
        print(f"✓ V91 T4/LOW-VRAM RUNTIME: Torch {torch.__version__} · CUDA {torch.version.cuda} · "
              f"{torch.cuda.get_device_name(0)}", flush=True)
    elif A100_REQUESTED:
        # A100/SM80 uses the Colab runtime directly; do not force the SM120 cu130 build.
        print(f"✓ V91 A100 NATIVE RUNTIME: Torch {torch.__version__} · CUDA {torch.version.cuda} · "
              f"{torch.cuda.get_device_name(0)}", flush=True)
    else:
        if not torch.__version__.startswith("2.11.0+cu130") or not str(torch.version.cuda).startswith("13.0"):
            raise RuntimeError(
                f"V91 Blackwell requires private Torch 2.11+cu130; got torch={torch.__version__}, "
                f"CUDA={torch.version.cuda}. The parent bootstrap must launch this UI child."
            )
        print(f"✓ V91 BLACKWELL PRIVATE RUNTIME: Torch {torch.__version__} · CUDA {torch.version.cuda} · "
              f"{torch.cuda.get_device_name(0)}", flush=True)

    from flask import Flask, request, jsonify, Response, send_file, session

    gpu  = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    disk = shutil.disk_usage("/content").free / 1e9
    log(f"  {gpu} · {vram:.0f} GB VRAM · {disk:.0f} GB disk free")
    GPU_CC = torch.cuda.get_device_capability(0)
    PHYSICAL_VRAM_GIB = torch.cuda.get_device_properties(0).total_memory / 1024**3
    IS_BLACKWELL_SM120 = GPU_CC == (12, 0)
    IS_A100_SM80 = GPU_CC == (8, 0) and "A100" in gpu.upper()
    LOWVRAM_T4_PROFILE = bool(LOWVRAM_T4_REQUESTED or PHYSICAL_VRAM_GIB <= T4_LOWVRAM_MAX_GIB)
    A100_PROFILE = bool((not LOWVRAM_T4_PROFILE) and (A100_REQUESTED or IS_A100_SM80))
    A100_80_PROFILE = bool(A100_PROFILE and PHYSICAL_VRAM_GIB >= A100_80_MIN_GIB)
    A100_40_PROFILE = bool(A100_PROFILE and not A100_80_PROFILE)
    GPU_PROFILE = (
        "t4_16gb" if LOWVRAM_T4_PROFILE else
        ("a100_80gb" if A100_80_PROFILE else ("a100_40gb" if A100_40_PROFILE else "blackwell_sm120"))
    )

    # Human-readable architecture string used by the browser UI. Keep this derived
    # from the actual detected card rather than a hard-coded Blackwell label.
    _sm_label = f"SM{GPU_CC[0]}{GPU_CC[1]}"
    if LOWVRAM_T4_PROFILE:
        GPU_ARCH_LABEL = f"T4 {_sm_label} · {PHYSICAL_VRAM_GIB:.0f}GB"
    elif A100_80_PROFILE:
        GPU_ARCH_LABEL = f"A100 {_sm_label} · 80GB"
    elif A100_40_PROFILE:
        GPU_ARCH_LABEL = f"A100 {_sm_label} · 40GB"
    else:
        GPU_ARCH_LABEL = f"BLACKWELL {_sm_label} · {PHYSICAL_VRAM_GIB:.0f}GB"

    if LOWVRAM_T4_PROFILE:
        RESERVE_VRAM = T4_RESERVE_VRAM_GIB
        LOWVRAM = True
        AUTO_OPTIMIZE_ATTENTION = False
        TEXT_ENCODER_FILE = T4_TEXT_ENCODER_FILE
        TEXT_ENCODER_GIB = T4_TEXT_ENCODER_GIB
        BLACKWELL_FULL_CARD = False
        log(
            f"  ✓ LOW-VRAM profile verified: {gpu} · CC {GPU_CC} · {PHYSICAL_VRAM_GIB:.1f} GiB · "
            f"Q4_0 GGUF + Dynamic VRAM · reserve {RESERVE_VRAM:.1f} GiB"
        )
    elif A100_PROFILE:
        if not IS_A100_SM80:
            raise RuntimeError(
                f"A100 profile requested but detected GPU={gpu!r}, capability={GPU_CC}, "
                f"VRAM={PHYSICAL_VRAM_GIB:.1f} GiB."
            )
        LOWVRAM = False
        AUTO_OPTIMIZE_ATTENTION = False
        if A100_80_PROFILE:
            RESERVE_VRAM = A100_80_RESERVE_VRAM_GIB
            # HIGH_VRAM makes the GPU its own offload target, including LoRA
            # weight backups. NORMAL_VRAM still permits explicit warm preloads.
            BLACKWELL_FULL_CARD = False
            log(
                f"  ✓ A100 80GB profile verified: SM80 · {PHYSICAL_VRAM_GIB:.1f} GiB physical · "
                f"quality INT8 TE · full-card residency eligible · reserve {RESERVE_VRAM:.1f} GiB"
            )
        else:
            RESERVE_VRAM = A100_40_RESERVE_VRAM_GIB
            TEXT_ENCODER_FILE = A100_40_TEXT_ENCODER_FILE
            TEXT_ENCODER_GIB = A100_40_TEXT_ENCODER_GIB
            BLACKWELL_FULL_CARD = False
            log(
                f"  ✓ A100 40GB profile verified: SM80 · {PHYSICAL_VRAM_GIB:.1f} GiB physical · "
                f"smaller official conditioning TE · sequential TE→DiT→VAE handoff · "
                f"reserve {RESERVE_VRAM:.1f} GiB"
            )
    else:
        if not IS_BLACKWELL_SM120:
            raise RuntimeError(
                f"V91 supports Blackwell SM120, A100 SM80 (40/80GB), or the <=18.5 GiB/T4 leg; "
                f"got GPU={gpu!r}, capability={GPU_CC}, VRAM={PHYSICAL_VRAM_GIB:.1f} GiB."
            )
        BLACKWELL_FULL_CARD = PHYSICAL_VRAM_GIB >= BLACKWELL_FULL_CARD_MIN_GIB
        log(
            f"  ✓ Blackwell target verified: SM120 · {PHYSICAL_VRAM_GIB:.1f} GiB physical · "
            + ("full-card resident profile" if BLACKWELL_FULL_CARD else "partitioned-card fallback profile")
        )


    # ── GPU runtime + dense attention policy ─────────────────────────────────────
    # Blackwell keeps the SM120 Sage-vs-SDPA autotune. A100 uses native PyTorch SDPA
    # to avoid a CUDA-toolchain build on Colab and prioritize launch reliability.
    # These settings are lossless runtime optimizations. They do not change H3
    # steps, scheduler, LoRA strengths, or model weights.
    torch.set_grad_enabled(False)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass
    try:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    try:
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    except Exception:
        pass

    ATTN_BACKEND = "pytorch-sdpa"
    ATTN_BENCH = {}

    def _timed_cuda(fn, warmup=2, iters=4):
        for _ in range(warmup):
            y = fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            y = fn()
        end.record(); torch.cuda.synchronize()
        return float(start.elapsed_time(end)) / float(iters)

    def _ensure_sageattention():
        """Require the prebuilt MissingLink SageAttention 2.2 SM120/cu130 wheel."""
        import importlib, importlib.util, pathlib
        required_wheel = "sageattention-2.2.0-1sm120cu130-cp313-cp313-linux_x86_64.whl"
        marker_name = ".missinglink_sageattention_2.2.0_sm120cu130"
        try:
            importlib.invalidate_caches()
            import sageattention
            from sageattention import sageattn  # noqa: F401
            ext = importlib.util.find_spec("sageattention._qattn_sm89")
            if ext is None:
                raise RuntimeError("sageattention._qattn_sm89 is missing for SM120 FP8 dispatch")
            root = pathlib.Path(sageattention.__file__).resolve().parent.parent
            marker = root / marker_name
            if not marker.exists() or marker.read_text(errors="ignore").strip() != required_wheel:
                raise RuntimeError(
                    "SageAttention is present but is not the MissingLink-published SM120/cu130 wheel"
                )
            note = f"MissingLink wheel · SM120 FP8 extension: {getattr(ext, 'origin', 'found')}"
            log(f"  ✓ SageAttention {SAGEATTN_VERSION} present | {note}")
            return True, note
        except Exception as e:
            log(f"  ✗ REQUIRED MissingLink SageAttention wheel unavailable/broken: {e!r}")
            return False, repr(e)

    def _autotune_attention():
        global ATTN_BACKEND, ATTN_BENCH
        cap = torch.cuda.get_device_capability(0)
        log(f"  dense attention autotune -> GPU capability sm_{cap[0]}{cap[1]} · seq={ATTN_BENCH_SEQ}")
        B,H,S,D = 1, ATTN_BENCH_HEADS, ATTN_BENCH_SEQ, ATTN_BENCH_DIM
        q = torch.randn((B,H,S,D), device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q); v = torch.randn_like(q)
        sdpa = lambda: torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=False)
        try:
            sdpa_ms = _timed_cuda(sdpa, warmup=3, iters=5)
        except Exception as e:
            sdpa_ms = float("inf")
            log(f"  ⚠ SDPA benchmark failed: {e}")

        sage_ms = float("inf")
        sage_ok = False
        install_note = "disabled"
        if AUTO_OPTIMIZE_ATTENTION:
            sage_ok, install_note = _ensure_sageattention()
        if not sage_ok:
            raise RuntimeError(
                "Blackwell runtime requires the MissingLink SageAttention 2.2.0 SM120/cu130 wheel; "
                f"validation failed: {install_note}"
            )
        try:
            from sageattention import sageattn
            sage = lambda: sageattn(q,k,v,tensor_layout="HND",is_causal=False)
            sage_ms = _timed_cuda(sage, warmup=3, iters=5)
        except Exception as e:
            raise RuntimeError(f"Required MissingLink SageAttention SM120 self-test failed: {e}") from e

        ATTN_BENCH = {"sdpa_ms": sdpa_ms, "sage_ms": sage_ms,
                      "sage_ok": bool(sage_ok), "sage_install": install_note,
                      "seq": ATTN_BENCH_SEQ}
        # Use Sage only when it wins by a measurable margin. The sparse H3 path has
        # its own resolver and will prefer native Kitchen SM120 when compatible.
        if sage_ok and sage_ms < sdpa_ms * 0.97:
            ATTN_BACKEND = "sageattention"
            speedup = sdpa_ms / sage_ms
            log(f"  ✓ dense attention: SageAttention {SAGEATTN_VERSION} · {sage_ms:.2f} ms vs SDPA {sdpa_ms:.2f} ms · {speedup:.2f}x")
        else:
            ATTN_BACKEND = "pytorch-sdpa"
            if sage_ok:
                log(f"  ✓ dense attention: PyTorch SDPA · {sdpa_ms:.2f} ms vs Sage {sage_ms:.2f} ms · Sage lacked 3% win")
            else:
                log(f"  ✓ dense attention: PyTorch SDPA · {sdpa_ms:.2f} ms · Sage unavailable")
        del q,k,v
        gc.collect(); torch.cuda.empty_cache()

    if LOWVRAM_T4_PROFILE:
        ATTN_BACKEND = "pytorch-sdpa"
        ATTN_BENCH = {"profile": "t4_16gb", "note": "Sage/Kitchen disabled on low-VRAM leg"}
        log("  ✓ T4/LOW-VRAM attention -> PyTorch SDPA (Sage/Kitchen disabled)")
    elif A100_PROFILE:
        ATTN_BACKEND = "pytorch-sdpa"
        ATTN_BENCH = {"profile": GPU_PROFILE, "note": "native PyTorch SDPA reliability profile on SM80"}
        log(f"  ✓ {GPU_PROFILE.upper()} dense attention -> PyTorch SDPA (native SM80 path)")
    else:
        if FAST_STARTUP:
            _sage_ok, _sage_note = _ensure_sageattention()
            if not _sage_ok:
                raise RuntimeError("Required MissingLink SageAttention wheel unavailable: " + str(_sage_note))
            ATTN_BACKEND = "sageattention"
            ATTN_BENCH = {"profile": "blackwell_sm120", "note": "fast-start: verified Sage wheel; benchmark skipped"}
            log("  ✓ Blackwell fast-start attention -> SageAttention (startup benchmark skipped)")
        else:
            _autotune_attention()

    # ── 1. Weights ─────────────────────────────────────────────────────────────
    from huggingface_hub import hf_hub_download, HfApi, hf_hub_url
    if DIT_CHOICE not in DITS:
        raise RuntimeError(f"DIT_CHOICE must be one of {list(DITS)}")
    _repo, _sub, DIT_FILE = DITS[DIT_CHOICE]

    if "nvfp4" in DIT_CHOICE and not any(k in gpu for k in ("B200","RTX 50","GB200","RTX 60")):
        log(f"  ⚠ {DIT_CHOICE} is a Blackwell profile and {gpu} is not Blackwell.\n"
            f"    Expect a slow emulated path or a load failure — use the stock INT8 profile instead.")

    MODELS = os.path.join(COMFY_DIR, "models")

    def _purge_legacy_adult_assets():
        # User requested an studio: remove the legacy adult assets this notebook
        # itself used to manage, including filenames restored from its old catalog cache.
        exact = {
            "10Eros_Max_h3_TURBO-hybrid_beta5_int8.safetensors",
            "10Eros_Max_h3_TURBO-hybrid_beta5.safetensors",
            "REDMix-MiniMaxH3-A2Ab2-pruned-int8-convrot-ComfyMCP.safetensors",
            "redcraftREDMIXHybridA2A_h3A2AREDBeta2.safetensors",
            "NaughtyTimes_pruned_r256_v2.safetensors",
        }
        lora_dir = os.path.join(MODELS,"loras")
        old_cache = os.path.join(lora_dir,".h3_adult_lora_catalog.json")
        try:
            if os.path.exists(old_cache):
                rows=json.load(open(old_cache,"r",encoding="utf-8"))
                for row in rows if isinstance(rows,list) else []:
                    fn=os.path.basename(str((row or {}).get("file") or ""))
                    if fn: exact.add(fn)
        except Exception:
            pass
        removed=[]
        for folder in (os.path.join(MODELS,"diffusion_models"), lora_dir):
            for fn in exact:
                pth=os.path.join(folder,fn)
                if os.path.isfile(pth):
                    try: os.remove(pth); removed.append(fn)
                    except Exception as e: log(f"  ⚠ could not remove legacy managed asset {fn}: {e}")
        for cache_name in (".h3_adult_lora_catalog.json", ".h3_lora_sources.json"):
            try: os.remove(os.path.join(lora_dir,cache_name))
            except FileNotFoundError: pass
            except Exception: pass
        if removed: log("✓ legacy asset cleanup removed: " + ", ".join(sorted(set(removed))))

    # User-owned model assets are never deleted by the studio.

    # Custom base models are installed explicitly from Hugging Face through the UI.
    def _activate_t4_lowvram_q4():
        global USING_REDMIX, USING_EROS_MAX, DIT_FILE, LIGHTNING_DEFAULT
        global TEXT_ENCODER_FILE, TEXT_ENCODER_GIB
        USING_REDMIX = False
        USING_EROS_MAX = False
        DIT_FILE = T4_DIT_FILE
        TEXT_ENCODER_FILE = T4_TEXT_ENCODER_FILE
        TEXT_ENCODER_GIB = T4_TEXT_ENCODER_GIB
        LIGHTNING_DEFAULT = False
        log("!")
        log("  ✓ T4 / LOW-VRAM DEFAULT selected")
        log(f"  ↳ {T4_DIT_FILE} · Q4_0 GGUF · molbal/ComfyUI-GGUF Dynamic VRAM")
        log(f"  ↳ conditioning TE: {T4_TEXT_ENCODER_FILE} · sequential CPU/GPU handoff")
        log("!")

    def _activate_stock_h3_safe():
        """studio startup using the official Stock MiniMax H3 checkpoint."""
        global USING_REDMIX, USING_EROS_MAX, DIT_FILE, LIGHTNING_DEFAULT
        USING_REDMIX = False
        USING_EROS_MAX = False
        DIT_FILE = FALLBACK_DIT_FILE
        LIGHTNING_DEFAULT = True
        log("!")
        log("  ✓ DEFAULT selected: official Stock MiniMax H3 FL2VA")
        log("  ↳ additional Hugging Face base models can be added from the Studio UI")
        log("  ↳ quality recipe: RES Multistep / Simple · 20 steps · video shift 12 · audio shift 3")
        log("!")

    if LOWVRAM_T4_PROFILE:
        _activate_t4_lowvram_q4()
        FILES = [
                 ("text_encoders", TEXT_ENCODER_FILE,
                  "Comfy-Org/MiniMax-H3", "text_encoders"),
                 ("vae", "minimax_h3_video_vae_fp16.safetensors",
                  "Comfy-Org/MiniMax-H3", "vae"),
                 ("vae", "minimax_h3_audio_vae_fp32.safetensors",
                  "Comfy-Org/MiniMax-H3", "vae"),
                 ("unet", T4_DIT_FILE, T4_DIT_REPO, None),
        ]
    else:
        _activate_stock_h3_safe()
        FILES = [
                 ("text_encoders", TEXT_ENCODER_FILE,
                  "Comfy-Org/MiniMax-H3", "text_encoders"),
                 ("vae", "minimax_h3_video_vae_fp16.safetensors",
                  "Comfy-Org/MiniMax-H3", "vae"),
                 ("vae", "minimax_h3_audio_vae_fp32.safetensors",
                  "Comfy-Org/MiniMax-H3", "vae"),
                 ("diffusion_models", FALLBACK_DIT_FILE,
                  "Comfy-Org/MiniMax-H3", "diffusion_models"),
        ]

    # V86 uses the higher-fidelity INT8 ConvRot text encoder. The initial
    # download is larger, but this removes NVFP4/AWQ conditioning from the
    # quality path.
    # concurrently. The text encoder is ~14.61 GiB instead of ~25.28 GiB INT8, so the
    # first launch still downloads concurrently so the larger quality encoder does not serialize startup.
    # hf_hub_download is thread-safe (per-file locks in the cache), so they
    # now run concurrently: total wall time collapses toward the single
    # largest file. Progress bars interleave; the byte counts still climb.
    from concurrent.futures import ThreadPoolExecutor as _TPE

    def _validate_safetensors_file(path):
        """Cheap structural validation: reads the safetensors header/offset table,
        not all tensor payloads. This catches truncated/incomplete weight files
        before Comfy tries to load them.
        """
        if not os.path.exists(path):
            return False, "missing"
        try:
            from safetensors import safe_open
            with safe_open(path, framework="pt", device="cpu") as f:
                # Force header/key-table parsing. No tensor payload is materialized.
                _ = list(f.keys())
            return True, ""
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"

    def _atomic_copy_weight(src_path, dest_path):
        tmp = dest_path + ".incoming"
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        shutil.copyfile(src_path, tmp)
        if dest_path.lower().endswith(".safetensors"):
            ok, err = _validate_safetensors_file(tmp)
            if not ok:
                try:
                    os.remove(tmp)
                except Exception:
                    pass
                raise RuntimeError(f"downloaded safetensors failed validation: {err}")
        os.replace(tmp, dest_path)

    def _fetch_one(job, *, tqdm_class=None):
        sub, fname, repo, remote_sub = job
        os.makedirs(os.path.join(MODELS, sub), exist_ok=True)
        dest = os.path.join(MODELS, sub, fname)

        # V86: existence alone is not enough. A prior interrupted Colab/HF copy can
        # leave a huge-looking .safetensors file whose header says "file not fully
        # covered". Validate every existing safetensors file before accepting it.
        force_download = False
        if os.path.exists(dest):
            if fname.lower().endswith(".safetensors"):
                ok, err = _validate_safetensors_file(dest)
                if ok:
                    log(f"  ✓ {fname} (safetensors validated)")
                    return
                bad_size = os.path.getsize(dest) / 1024**3
                log(f"  ⚠ corrupt/incomplete weight detected: {fname} · {bad_size:.2f} GiB")
                log(f"    ↳ {err}")
                log("    ↳ deleting broken local copy and forcing a clean Hugging Face download")
                try:
                    os.remove(dest)
                except FileNotFoundError:
                    pass
                force_download = True
            else:
                log(f"  ✓ {fname}")
                return

        log(f"  ↓ {fname}  ({repo})" + (" · FORCED CLEAN REDOWNLOAD" if force_download else ""))

        # Two attempts: the first normally uses the HF cache; a validation failure
        # forces a fresh cache download on the second attempt as well.
        last_err = None
        for attempt in range(2):
            try:
                _hf_kwargs = dict(
                    repo_id=repo,
                    filename=fname,
                    subfolder=remote_sub,
                    force_download=bool(force_download or attempt > 0),
                )
                if tqdm_class is not None:
                    _hf_kwargs["tqdm_class"] = tqdm_class
                p = hf_hub_download(**_hf_kwargs)
                if os.path.abspath(p) == os.path.abspath(dest):
                    if fname.lower().endswith(".safetensors"):
                        ok, err = _validate_safetensors_file(dest)
                        if not ok:
                            raise RuntimeError(f"Hugging Face result failed safetensors validation: {err}")
                else:
                    _atomic_copy_weight(p, dest)

                if fname.lower().endswith(".safetensors"):
                    ok, err = _validate_safetensors_file(dest)
                    if not ok:
                        raise RuntimeError(f"installed safetensors failed validation: {err}")
                log(f"  ✓ {fname} (validated)")
                return
            except Exception as e:
                last_err = e
                try:
                    if os.path.exists(dest):
                        os.remove(dest)
                except Exception:
                    pass
                if attempt == 0:
                    log(f"  ⚠ {fname} validation/download retry: {e}")
                    continue
        raise RuntimeError(f"Could not install a valid {fname}: {last_err}")

    with _TPE(max_workers=4) as _pool:
        # list() propagates the first exception instead of swallowing it —
        # a missing weight must still be a loud failure, exactly as before.
        list(_pool.map(_fetch_one, FILES))
    log(f"✓ transformer: {DIT_FILE}")

    # Integrity check for the active default transformer. Fast-start avoids an
    # unnecessary full-file SHA pass for the official stock safetensors because the
    # file was already structurally validated above and there is no pinned SHA here.
    import hashlib as _hashlib
    if LOWVRAM_T4_PROFILE:
        _active_integrity_path = os.path.join(MODELS, "unet", T4_DIT_FILE)
        _active_expected_sha = T4_DIT_SHA256
        _active_integrity_label = "T4 Q4_0 GGUF"
    else:
        _active_integrity_path = os.path.join(MODELS, "diffusion_models", FALLBACK_DIT_FILE)
        _active_expected_sha = ""
        _active_integrity_label = "official Stock H3 FL2VA"
    if _active_expected_sha:
        _h = _hashlib.sha256()
        with open(_active_integrity_path, "rb") as _f:
            for _chunk in iter(lambda: _f.read(8 * 1024 * 1024), b""):
                _h.update(_chunk)
        _got = _h.hexdigest()
        if _got != _active_expected_sha:
            raise RuntimeError(
                f"{_active_integrity_label} SHA256 mismatch: expected {_active_expected_sha}, got {_got}. "
                "Refusing to run an unknown model revision."
            )
        log(f"  ✓ {_active_integrity_label} SHA256 verified: {_got[:16]}…")
    else:
        log(f"  ✓ {_active_integrity_label} structural validation passed · full-file SHA skipped for faster startup")

    # ── Generic LoRA helpers ───────────────────────────────────────────────
    ldir = os.path.join(MODELS, "loras")
    os.makedirs(ldir, exist_ok=True)

    # CivitAI is an optional user-invoked integration, never a startup dependency.
    # Do not probe/validate its token here; public resources work without one.

    def _civitai_token():
        """Return an optional CivitAI token. Missing/blocked secrets must never stop Studio startup."""
        try:
            tok = (os.environ.get("CIVITAI_API_KEY") or "").strip()
        except Exception:
            tok = ""
        if tok:
            return tok
        try:
            from google.colab import userdata
            try:
                tok = (userdata.get("CIVITAI_API_KEY") or "").strip()
            except Exception:
                tok = ""
        except Exception:
            tok = ""
        if tok:
            os.environ["CIVITAI_API_KEY"] = tok
        return tok

    def _sha256(path):
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest().lower()

    def _civitai_file(version_id, wanted_name, token=""):
        api = f"https://civitai.com/api/v1/model-versions/{version_id}"
        headers = {"User-Agent":"Standalone-MiniMax-H3/1.0", "Accept":"application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(api, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
        files = data.get("files") or []
        exact = [f for f in files if (f.get("name") or "").lower() == wanted_name.lower()]
        if not exact:
            raise RuntimeError(f"CivitAI version {version_id} does not expose {wanted_name}.")
        f = exact[0]
        url = f.get("downloadUrl")
        if not url:
            raise RuntimeError(f"CivitAI returned no downloadUrl for {f.get('name')}")
        return f, url

    def _curl_download(url, dest, token="", display_name=None, require_token=False):
        display_name = display_name or os.path.basename(dest)
        from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
        final_url = url
        if token:
            p = urlsplit(url); q = dict(parse_qsl(p.query, keep_blank_values=True)); q["token"] = token
            final_url = urlunsplit((p.scheme, p.netloc, p.path, urlencode(q), p.fragment))
        elif require_token:
            raise RuntimeError("CivitAI token required for this download path.")
        part = dest + ".part"
        cmd = ["curl","-L","--fail-with-body","--show-error","--progress-bar","--retry","5",
               "--retry-all-errors","--retry-delay","3","--connect-timeout","30","--continue-at","-",
               "--header","User-Agent: Mozilla/5.0","--output",part,final_url]
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            try: os.remove(part)
            except OSError: pass
            raise RuntimeError(f"Download failed for {display_name} (curl exit {rc}).")
        if str(dest).lower().endswith(".safetensors"):
            size = os.path.getsize(part) if os.path.exists(part) else 0
            head = open(part,"rb").read(512).lstrip().lower() if size else b""
            if size < 1024*1024 or head.startswith((b"<html",b"<!doctype",b"{")):
                try: os.remove(part)
                except OSError: pass
                raise RuntimeError(f"Download for {display_name} did not return a valid safetensors payload.")
        os.replace(part,dest)

    # ── Optional LightX2V Lightning LoRA ─────────────────────────────────────────
    LIGHTNING_PATH = os.path.join(ldir, LIGHTNING_FILE)
    def _ensure_lightning_lora():
        if os.path.exists(LIGHTNING_PATH):
            log(f"  ✓ Lightning: {LIGHTNING_FILE}")
            return True
        try:
            log(f"  ↓ Lightning LoRA: {LIGHTNING_FILE} ({LIGHTNING_REPO})")
            src = hf_hub_download(LIGHTNING_REPO, filename=LIGHTNING_FILE)
            shutil.copy(src, LIGHTNING_PATH)
            log(f"  ✓ Lightning: {LIGHTNING_FILE}")
            return True
        except Exception as e:
            # Lightning is optional; the studio remains usable in QUALITY mode without it.
            log(f"  ⚠ Lightning download failed (optional): {e}")
            return False

    if LOWVRAM_T4_PROFILE:
        LIGHTNING_AVAILABLE = False
        log("  ✓ T4/LOW-VRAM: Lightning unavailable; base Q4_0 profile stays lean")
    elif FAST_STARTUP:
        LIGHTNING_AVAILABLE = True
        log("  ✓ FAST STARTUP: FL2VA Turbo download deferred until FAST is first used")
    else:
        LIGHTNING_AVAILABLE = _ensure_lightning_lora()

    REF2VA_LIGHTNING_PATH = os.path.join(ldir, REF2VA_LIGHTNING_FILE)
    def _ensure_ref2va_lightning_lora():
        try:
            if os.path.exists(REF2VA_LIGHTNING_PATH):
                ok, err = _validate_safetensors_file(REF2VA_LIGHTNING_PATH)
                if ok:
                    log(f"  ✓ Ref2VA Turbo: {REF2VA_LIGHTNING_FILE}")
                    return True
                log(f"  ⚠ Ref2VA Turbo file is corrupt: {err}; replacing it")
                os.remove(REF2VA_LIGHTNING_PATH)
            log(f"  ↓ Ref2VA Turbo LoRA: {REF2VA_LIGHTNING_FILE} ({REF2VA_LIGHTNING_REPO})")
            src = hf_hub_download(
                REF2VA_LIGHTNING_REPO,
                filename=REF2VA_LIGHTNING_FILE,
                subfolder="loras",
            )
            _atomic_copy_weight(src, REF2VA_LIGHTNING_PATH)
            log(f"  ✓ Ref2VA Turbo: {REF2VA_LIGHTNING_FILE}")
            return True
        except Exception as e:
            log(f"  ⚠ Ref2VA Turbo unavailable: {e}")
            return False

    if LOWVRAM_T4_PROFILE:
        REF2VA_LIGHTNING_AVAILABLE = False
        log("  ✓ T4/LOW-VRAM: Ref2VA Turbo unavailable")
    elif FAST_STARTUP:
        REF2VA_LIGHTNING_AVAILABLE = True
        log("  ✓ FAST STARTUP: Ref2VA Turbo download deferred until FAST is first used")
    else:
        REF2VA_LIGHTNING_AVAILABLE = _ensure_ref2va_lightning_lora()

    MEDIUM8_PATH = os.path.join(ldir, MEDIUM8_FILE)
    MEDIUM8_REF2VA_PATH = os.path.join(ldir, MEDIUM8_REF2VA_FILE)

    def _ensure_medium8_lora(ref2va=False):
        file_name = MEDIUM8_REF2VA_FILE if ref2va else MEDIUM8_FILE
        path = MEDIUM8_REF2VA_PATH if ref2va else MEDIUM8_PATH
        label = "Ref2VA Medium 8-Step" if ref2va else "FL2VA Medium 8-Step"
        try:
            if os.path.exists(path):
                ok, err = _validate_safetensors_file(path)
                if ok:
                    log(f"  ✓ {label}: {file_name}")
                    return True
                log(f"  ⚠ {label} file is corrupt: {err}; replacing it")
                os.remove(path)
            log(f"  ↓ {label} LoRA: {file_name} ({MEDIUM8_REPO})")
            src = hf_hub_download(MEDIUM8_REPO, filename=file_name)
            _atomic_copy_weight(src, path)
            log(f"  ✓ {label}: {file_name}")
            return True
        except Exception as e:
            log(f"  ⚠ {label} unavailable: {e}")
            return False

    if LOWVRAM_T4_PROFILE:
        MEDIUM8_AVAILABLE = False
        log("  ✓ T4/LOW-VRAM: Medium 8-Step accelerators unavailable")
    elif FAST_STARTUP:
        MEDIUM8_AVAILABLE = True
        log("  ✓ FAST STARTUP: Medium 8-Step accelerator downloads deferred until first use")
    else:
        # Prepare FL2VA eagerly; Ref2VA remains lazy until its tab/preset is used.
        MEDIUM8_AVAILABLE = _ensure_medium8_lora(False)

    MOTION8_PATH = os.path.join(ldir, MOTION8_FILE)
    def _ensure_motion8_lora():
        try:
            if os.path.exists(MOTION8_PATH):
                ok, err = _validate_safetensors_file(MOTION8_PATH)
                if ok:
                    log(f"  ✓ Motion 8-Step Enhancer: {MOTION8_FILE}")
                    return True
                log(f"  ⚠ Motion 8-Step file is corrupt: {err}; replacing it")
                os.remove(MOTION8_PATH)
            log(f"  ↓ Motion 8-Step Enhancer: {MOTION8_FILE} ({MOTION8_REPO})")
            src = hf_hub_download(MOTION8_REPO, filename=MOTION8_FILE)
            _atomic_copy_weight(src, MOTION8_PATH)
            log(f"  ✓ Motion 8-Step Enhancer: {MOTION8_FILE}")
            return True
        except Exception as e:
            log(f"  ⚠ Motion 8-Step Enhancer unavailable: {e}")
            return False

    if LOWVRAM_T4_PROFILE:
        MOTION8_AVAILABLE = False
        log("  ✓ T4/LOW-VRAM: Motion8 unavailable")
    elif FAST_STARTUP:
        MOTION8_AVAILABLE = True
        log("  ✓ FAST STARTUP: Motion8 download deferred until first use")
    else:
        MOTION8_AVAILABLE = _ensure_motion8_lora()

    EQUIRECT360_PATH = os.path.join(ldir, EQUIRECT360_FILE)
    def _ensure_equirect360_lora():
        try:
            if os.path.exists(EQUIRECT360_PATH):
                ok, err = _validate_safetensors_file(EQUIRECT360_PATH)
                if ok:
                    log(f"  ✓ 360 Equirect LoRA: {EQUIRECT360_FILE}")
                    return True
                log(f"  ⚠ 360 Equirect LoRA is corrupt: {err}; replacing it")
                os.remove(EQUIRECT360_PATH)
            log(f"  ↓ 360 Equirect LoRA: {EQUIRECT360_FILE} ({EQUIRECT360_REPO})")
            src = hf_hub_download(EQUIRECT360_REPO, filename=EQUIRECT360_FILE, token=_hf_token() or None)
            _atomic_copy_weight(src, EQUIRECT360_PATH)
            _remember_lora_source(EQUIRECT360_FILE, _hf_repo_url(EQUIRECT360_REPO))
            log(f"  ✓ 360 Equirect LoRA: {EQUIRECT360_FILE}")
            return True
        except Exception as e:
            log(f"  ⚠ 360 Equirect LoRA unavailable: {e}")
            return False

    # Deliberately never download this at startup. The browser switch installs it
    # with visible byte progress; this backend ensure is only a defensive fallback.
    EQUIRECT360_AVAILABLE = True
    log("  ✓ 360 Equirect LoRA available · download deferred until enabled")

    VR180SBS_PATH = os.path.join(ldir, VR180SBS_FILE)
    def _ensure_vr180sbs_lora():
        try:
            if os.path.exists(VR180SBS_PATH):
                ok, err = _validate_safetensors_file(VR180SBS_PATH)
                if ok:
                    log(f"  ✓ VR180 SBS LoRA: {VR180SBS_FILE}")
                    return True
                log(f"  ⚠ VR180 SBS LoRA is corrupt: {err}; replacing it")
                os.remove(VR180SBS_PATH)
            log(f"  ↓ VR180 SBS LoRA: {VR180SBS_FILE} ({VR180SBS_REPO})")
            src = hf_hub_download(VR180SBS_REPO, filename=VR180SBS_FILE, token=_hf_token() or None)
            _atomic_copy_weight(src, VR180SBS_PATH)
            _remember_lora_source(VR180SBS_FILE, _hf_repo_url(VR180SBS_REPO))
            log(f"  ✓ VR180 SBS LoRA: {VR180SBS_FILE}")
            return True
        except Exception as e:
            log(f"  ⚠ VR180 SBS LoRA unavailable: {e}")
            return False

    # Deliberately lazy: the browser installs with visible byte progress.
    VR180SBS_AVAILABLE = True
    log("  ✓ VR180 SBS LoRA available · download deferred until enabled")

    # ── Optional TaoMate-H3 3-step accelerator ───────────────────────────────
    TAOMATE_PATH = os.path.join(ldir, TAOMATE_FILE)
    def _ensure_taomate_lora():
        try:
            if os.path.exists(TAOMATE_PATH):
                ok, err = _validate_safetensors_file(TAOMATE_PATH)
                if ok:
                    log(f"  ✓ TaoMate 3-Step: {TAOMATE_FILE}")
                    return True
                log(f"  ⚠ TaoMate file is corrupt: {err}; replacing it")
                os.remove(TAOMATE_PATH)
            log(f"  ↓ TaoMate-H3 3-Step LoRA: {TAOMATE_FILE} ({TAOMATE_REPO})")
            src = hf_hub_download(TAOMATE_REPO, filename=TAOMATE_FILE)
            _atomic_copy_weight(src, TAOMATE_PATH)
            log(f"  ✓ TaoMate 3-Step: {TAOMATE_FILE}")
            return True
        except Exception as e:
            log(f"  ⚠ TaoMate 3-Step unavailable: {e}")
            return False

    TAOMATE_AVAILABLE = False if LOWVRAM_T4_PROFILE else True
    if not LOWVRAM_T4_PROFILE and not FAST_STARTUP:
        TAOMATE_AVAILABLE = _ensure_taomate_lora()
    elif not LOWVRAM_T4_PROFILE:
        log("  ✓ FAST STARTUP: TaoMate 3-Step download deferred until first use")

    # ── User-installed LoRA metadata helpers ───────────────────────────────
    ACTION_AVAILABLE = False
    SPECIALTY_LORA_STATES = []
    LORA_SOURCE_CACHE_FILE = os.path.join(ldir, ".h3_studio_lora_sources.json")

    def _civitai_json(url, token=""):
        # CivitAI authentication is optional. Public API requests are made anonymously
        # when CIVITAI_API_KEY is absent; only a resource that CivitAI itself gates may
        # reject that specific user-requested install. Read the body ourselves so an
        # upstream/proxy empty response produces a useful Studio error instead of a raw
        # JSONDecodeError.
        headers = {"User-Agent":"Standalone-MiniMax-H3/1.0", "Accept":"application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                raw = r.read()
                status = int(getattr(r, "status", 200) or 200)
                ctype = str(r.headers.get("Content-Type") or "")
            if not raw or not raw.strip():
                raise RuntimeError(
                    f"CivitAI API returned an empty response (HTTP {status}) for {url}. "
                    "Retry the request; if this is a civitai.red URL, keep the .red source URL so the Studio uses the mature-content API host."
                )
            try:
                return json.loads(raw.decode("utf-8", "replace"))
            except Exception as exc:
                preview = raw[:500].decode("utf-8", "replace").replace("\n", " ").strip()
                raise RuntimeError(
                    f"CivitAI API returned non-JSON content (HTTP {status}, {ctype or 'unknown content type'}): {preview[:300]}"
                ) from exc
        except urllib.error.HTTPError as e:
            if not token and int(getattr(e, "code", 0) or 0) in (401, 403):
                raise RuntimeError(
                    "This specific CivitAI resource requires authentication. "
                    "CIVITAI_API_KEY is optional and is not required to start or use MiniMax H3 Studio; "
                    "only this protected CivitAI download needs it."
                ) from e
            try:
                body = e.read(1200).decode("utf-8", "replace").replace("\n", " ").strip()
            except Exception:
                body = ""
            detail = (": " + body[:500]) if body else ""
            raise RuntimeError(f"CivitAI API request failed (HTTP {e.code}) for {url}{detail}") from e

    def _is_h3_version(v):
        v = v or {}
        base = str(v.get("baseModel") or "").lower()
        name = str(v.get("name") or "").lower()
        hay = f"{base} {name}"
        if "wan" in base or "ltx" in base:
            return False
        return "mh3" in hay or "minimax h3" in hay or ("minimax" in hay and "h3" in hay)

    def _pick_model_file(v):
        files = v.get("files") or []
        safe = [f for f in files if (f.get("name") or "").lower().endswith(".safetensors")]
        if not safe:
            return None
        prim = [f for f in safe if f.get("primary")]
        pool = prim or safe
        pool.sort(key=lambda f: (str(f.get("type") or "").lower() != "model", -(float(f.get("sizeKB") or 0))))
        return pool[0]

    def _hf_repo_url(repo_id):
        repo_id = str(repo_id or "").strip().strip("/")
        return f"https://huggingface.co/{repo_id}" if repo_id else ""

    def _load_lora_source_cache():
        try:
            if not os.path.exists(LORA_SOURCE_CACHE_FILE): return {}
            raw = json.load(open(LORA_SOURCE_CACHE_FILE,"r",encoding="utf-8"))
            return {os.path.basename(str(k)):str(v).strip() for k,v in raw.items() if k and v}
        except Exception:
            return {}

    def _save_lora_source_cache(cache):
        try:
            keep = {os.path.basename(str(k)):str(v).strip() for k,v in dict(cache or {}).items()
                    if k and v and os.path.exists(os.path.join(ldir,os.path.basename(str(k))))}
            with open(LORA_SOURCE_CACHE_FILE,"w",encoding="utf-8") as fh: json.dump(keep,fh,indent=2)
        except Exception as e:
            log(f"  ⚠ LoRA source cache save skipped: {e}")

    LORA_SOURCE_CACHE = _load_lora_source_cache()

    def _remember_lora_source(file_name, source_url):
        fn=os.path.basename(str(file_name or "")); url=str(source_url or "").strip()
        if fn and url:
            LORA_SOURCE_CACHE[fn]=url; _save_lora_source_cache(LORA_SOURCE_CACHE)

    def _lora_source_map(*_args, **_kwargs):
        out = {}
        if MOTION8_FILE: out[MOTION8_FILE] = _hf_repo_url(MOTION8_REPO)
        if LIGHTNING_FILE: out[LIGHTNING_FILE] = _hf_repo_url(LIGHTNING_REPO)
        if REF2VA_LIGHTNING_FILE: out[REF2VA_LIGHTNING_FILE] = _hf_repo_url(REF2VA_LIGHTNING_REPO)
        if MEDIUM8_FILE: out[MEDIUM8_FILE] = _hf_repo_url(MEDIUM8_REPO)
        if MEDIUM8_REF2VA_FILE: out[MEDIUM8_REF2VA_FILE] = _hf_repo_url(MEDIUM8_REPO)
        if TAOMATE_FILE: out[TAOMATE_FILE] = _hf_repo_url(TAOMATE_REPO)
        if EQUIRECT360_FILE: out[EQUIRECT360_FILE] = _hf_repo_url(EQUIRECT360_REPO)
        if VR180SBS_FILE: out[VR180SBS_FILE] = _hf_repo_url(VR180SBS_REPO)
        for fn,url in dict(LORA_SOURCE_CACHE).items():
            if fn and url: out[fn]=url
        return out

    # ── 2. Import ComfyUI as a library ─────────────────────────────────────────

    sys.path.insert(0, COMFY_DIR)
    import nest_asyncio; nest_asyncio.apply()

    # ComfyUI's memory manager reads comfy.cli_args at import time. In library mode
    # nothing populates it, so it defaults to keeping every weight resident and the
    # DiT alone fills the card. Set the flags Comfy's own launcher would set BEFORE
    # importing anything under comfy.*.
    import comfy.options
    comfy.options.enable_args_parsing(False)
    from comfy.cli_args import args
    args.reserve_vram = RESERVE_VRAM          # GB kept free for activations
    args.preview_method = "none"              # no per-step preview encode
    # Only full-card Blackwell forces GPU-only weight storage. T4-class cards use Comfy's
    # real DynamicVRAM engine (Aimdo) plus LOW_VRAM text-encoder behavior. Merely
    # setting args.lowvram=True is NOT sufficient in library mode: ComfyUI main.py
    # normally initializes comfy_aimdo and flips memory_management.aimdo_enabled.
    _bw_highvram = bool(BLACKWELL_FULL_CARD and not LOWVRAM_T4_PROFILE)
    for _name, _value in {
        "lowvram": bool(LOWVRAM_T4_PROFILE),
        "novram": False,
        "highvram": _bw_highvram,
        "gpu_only": False,
        "normalvram": bool((not LOWVRAM_T4_PROFILE) and (not _bw_highvram)),
        "enable_dynamic_vram": bool(LOWVRAM_T4_PROFILE),
        "disable_dynamic_vram": False,
    }.items():
        if hasattr(args, _name):
            setattr(args, _name, _value)

    # Aimdo was pre-initialized before torch on T4 to match ComfyUI main.py.
    # Keep a defensive fallback for unusual embedded runtimes, but do not reset the
    # controller object here.
    if LOWVRAM_T4_PROFILE and _aimdo_control is None:
        try:
            import comfy_aimdo.control as _aimdo_control
            _simple_headroom = int(float(RESERVE_VRAM) * 1024**3)
            try:
                _aimdo_control.init(
                    simple_vram_headroom=_simple_headroom,
                    nvml_pressure=not bool(getattr(args, "disable_nvml_pressure", False)),
                )
            except TypeError:
                try:
                    _aimdo_control.init(simple_vram_headroom=_simple_headroom)
                except TypeError:
                    _aimdo_control.init()
            log(f"  ✓ T4 DynamicVRAM controller fallback-init complete · headroom {RESERVE_VRAM:.1f} GiB")
        except Exception as _e:
            raise RuntimeError(f"Could not initialize Comfy DynamicVRAM controller: {_e}") from _e

    # Attention aliases are chosen while comfy.ldm modules import, so set this BEFORE
    # importing nodes/model_management. This is the critical part for MiniMax H3,
    # which imports optimized_attention by value.
    for _name in ("use_sage_attention", "use_flash_attention",
                  "use_pytorch_cross_attention", "use_split_cross_attention",
                  "use_quad_cross_attention"):
        if hasattr(args, _name):
            setattr(args, _name, False)
    if ATTN_BACKEND == "sageattention" and hasattr(args, "use_sage_attention"):
        args.use_sage_attention = True
    elif hasattr(args, "use_pytorch_cross_attention"):
        args.use_pytorch_cross_attention = True
    if hasattr(args, "disable_xformers"):
        args.disable_xformers = True

    import nodes, folder_paths, comfy.utils
    import comfy.model_management as mm

    if LOWVRAM_T4_PROFILE:
        import comfy.memory_management as _cmm
        import comfy.model_patcher as _cmp
        if not bool(getattr(_cmm, "aimdo_enabled", False)):
            if _aimdo_control is None:
                raise RuntimeError(
                    "T4 DynamicVRAM requires comfy-aimdo, but it could not be imported. "
                    "Re-run from a fresh runtime so current ComfyUI requirements install cleanly."
                )
            try:
                try:
                    _aimdo_ok = _aimdo_control.init_devices(
                        (d.index, int(float(getattr(args, "vram_headroom", 0.0)) * 1024**3))
                        for d in mm.get_all_torch_devices()
                    )
                except TypeError:
                    _aimdo_ok = _aimdo_control.init_devices(d.index for d in mm.get_all_torch_devices())
            except Exception as _e:
                raise RuntimeError(f"Could not initialize Comfy DynamicVRAM devices: {_e}") from _e
            if not _aimdo_ok:
                raise RuntimeError(
                    "Comfy DynamicVRAM device initialization returned false on this T4. "
                    "A working current comfy-aimdo install is required for the Q4 DynamicVRAM loader."
                )
            _cmp.CoreModelPatcher = _cmp.ModelPatcherDynamic
            _cmm.aimdo_enabled = True

        if not bool(getattr(_cmm, "aimdo_enabled", False)):
            raise RuntimeError("DynamicVRAM did not become active; refusing to start the T4 UI.")
        log("  ✓ Comfy DynamicVRAM ACTIVE · Aimdo enabled · Dynamic GGUF loader may page weights")

    log(f"  vram state: {mm.vram_state} · reserve {RESERVE_VRAM} GB · GPU profile={GPU_PROFILE} · LOWVRAM={LOWVRAM}")
    log(f"  attention active -> {ATTN_BACKEND} (selected before H3 module import)")

    # init_extra_nodes is a coroutine; unawaited it silently registers nothing.
    _r = nodes.init_extra_nodes()
    if asyncio.iscoroutine(_r):
        asyncio.get_event_loop().run_until_complete(_r)
    N = nodes.NODE_CLASS_MAPPINGS
    log(f"✓ {len(N)} nodes registered")
    _required_nodes = ["MiniMaxH3ImageToVideo", "MiniMaxH3SigmaShift", "VAEDecodeAudio"]
    if LOWVRAM_T4_PROFILE:
        if "UnetLoaderGGUFDynamicVRAM" not in N and "UnetLoaderGGUF" not in N:
            raise RuntimeError("T4 low-VRAM profile requires molbal/ComfyUI-GGUF loader nodes.")
    else:
        _required_nodes += ["H3SparseAttention", "H3SparseAttentionAdvanced"]
    for req in _required_nodes:
        if req not in N:
            raise RuntimeError(f"node {req} missing — engine/custom node too old")

    SPARSE_NODE_NAME = "" if LOWVRAM_T4_PROFILE else "H3SparseAttention"
    DEFAULT_SPARSE_PERCENT = 0.0
    ZERO_RELOAD_PARTITIONED = False
    ZERO_RELOAD_MIN_FREE_GIB = 4.5

    # Startup eligibility only. A checkpoint switch or longer shot can change
    # the budget, so re-evaluate it with the live patchers on each generation.
    FULL_RESIDENCY_WORKING_HEADROOM_GIB = 18.0
    FULL_RESIDENCY_MIN_FREE_BEFORE_DECODE_GIB = 10.0
    _active_dit_estimate_gib = T4_DIT_GIB if LOWVRAM_T4_PROFILE else 19.55
    _full_stack_weights_gib = (
        _active_dit_estimate_gib + TEXT_ENCODER_GIB + VIDEO_VAE_GIB + AUDIO_VAE_GIB
    )
    _full_stack_required_gib = (
        _full_stack_weights_gib + FULL_RESIDENCY_WORKING_HEADROOM_GIB
    )
    try:
        _physical_vram_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
    except Exception:
        _physical_vram_gib = 0.0

    FULL_STACK_RESIDENCY = bool(
        (not LOWVRAM_T4_PROFILE) and _physical_vram_gib >= _full_stack_required_gib
    )
    # Compatibility alias for older V62–V76 branches below.
    PERSISTENT_FULLCARD_RESIDENCY = FULL_STACK_RESIDENCY
    PERSISTENT_RESIDENCY_MIN_FREE_BEFORE_DECODE_GIB = FULL_RESIDENCY_MIN_FREE_BEFORE_DECODE_GIB

    if LOWVRAM_T4_PROFILE:
        log(
            f"  ✓ T4 DynamicVRAM policy -> physical {_physical_vram_gib:.1f} GiB · "
            f"serialized weights ~{_full_stack_weights_gib:.1f} GiB · never full-stack resident"
        )
        log("  ✓ residency mode -> DYNAMIC GGUF paging + sequential TE→DiT→VAE handoff")
        log("  ✓ sparse backend -> disabled on T4; dense PyTorch SDPA")
    else:
        log(
            f"  ✓ {GPU_PROFILE.upper()} residency policy -> physical {_physical_vram_gib:.1f} GiB · "
            f"estimated weights {_full_stack_weights_gib:.1f} GiB · "
            f"full-resident requirement {_full_stack_required_gib:.1f} GiB"
        )
        log(
            "  ✓ startup residency policy -> "
            + ("full stack eligible, checked per shot" if FULL_STACK_RESIDENCY
               else "PARTITIONED-CARD SAFE TE↔DiT HANDOFF")
        )
        if A100_PROFILE:
            log("  ✓ sparse production backend -> H3SparseAttention available on SM80; dense fallback is PyTorch SDPA")
            log("  ✓ A100: CPU weight offload available · 40GB uses sequential loading · 80GB checks each shot")
        else:
            log("  ✓ sparse production backend -> H3SparseAttention AUTO · native Kitchen SM120 preferred when checkpoint-compatible")
            log("  ✓ Blackwell fast path -> full-stack residency at 768-class renders; safe fallback retained")

    def call(name, **kw):
        cls = N[name]
        return getattr(cls(), cls.FUNCTION)(**kw)

    # H3_CONTINUITY_V2_BEGIN — standalone cell; no sibling-module dependency.
    # Optional upstream packages are pinned and imported only when selected.
    H3_CONTINUITY_PACKS = {
        "suite": ("HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite", "4b1edd678de7356beebf3761b2532a35e07d0389"),
        "motion": ("NikoDemon80/ComfyUI-H3-Motion-Context", "5335715abe54c1a9bfbe3494da29aae3e8635ce3"),
    }
    H3_CONTINUITY_HASHES = {
        "suite": "7e27c1b87152676cc82dfa57f4caa95c5afb3203a0a692311c3ceb1849265c7b",
        "motion": "1fede541bc2c140fe0575aa6439768cd177017c893b4e26907a609cc80762b8e",
    }
    _CONTINUITY_MODULES = {}

    def _continuity_options(p):
        mode = str(p.get("continuation_mode") or "frame")
        if mode not in {"frame", "motion", "masked"}:
            raise ValueError("Unknown continuation method.")
        result = {"continuation_mode": mode}
        for key, default, low, high in (("continuation_context", 22, 5, 56),
                                        ("continuation_audio_context", 24, 3, 240),
                                        ("seam_video_frames", 4, 0, 16),
                                        ("seam_audio_ms", 15, 0, 100)):
            raw = p.get(key)
            try:
                value = float(default if raw in (None, "") else raw)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid {key}.")
            if not np.isfinite(value) or value != int(value) or not low <= value <= high:
                raise ValueError(f"{key} must be an integer from {low} to {high}.")
            result[key] = int(value)
        if result["continuation_context"] not in {5, 22, 39, 56}:
            raise ValueError("Motion context must be 5, 22, 39 or 56 frames.")
        if result["continuation_audio_context"] % 3:
            raise ValueError("Audio context must be a multiple of 3 frames.")
        result["seam_luminance"] = str(p.get("seam_luminance") or "0").lower() in {"1", "true", "on"}
        return result

    def _continuity_pack(name):
        if name in _CONTINUITY_MODULES:
            return _CONTINUITY_MODULES[name]
        import importlib, importlib.util, tarfile, tempfile, types
        repo, revision = H3_CONTINUITY_PACKS[name]
        root = os.path.join(COMFY_DIR, "h3_studio_optional", name + "-" + revision)
        marker = os.path.join(root, ".complete")
        if not os.path.isfile(marker):
            log(f"  ↓ optional H3 {name} continuation package ({revision[:12]})")
            parent = os.path.dirname(root)
            os.makedirs(parent, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=parent) as temp:
                archive = os.path.join(temp, "source.tar.gz")
                with urllib.request.urlopen(f"https://codeload.github.com/{repo}/tar.gz/{revision}", timeout=90) as response, open(archive, "wb") as dest:
                    shutil.copyfileobj(response, dest)
                import hashlib
                with open(archive, "rb") as downloaded:
                    if hashlib.file_digest(downloaded, "sha256").hexdigest() != H3_CONTINUITY_HASHES[name]:
                        raise RuntimeError("Continuation download checksum mismatch; package was not loaded.")
                extracted = os.path.join(temp, "extracted")
                os.makedirs(extracted)
                with tarfile.open(archive, "r:gz") as bundle:
                    # Extract regular files/directories only. Never follow archive links.
                    for member in bundle.getmembers():
                        parts = member.name.split("/")[1:]
                        if not parts or not parts[-1]:
                            continue
                        if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                            raise RuntimeError("Unsupported entry in continuation archive.")
                        if any(part in {"..", ""} for part in parts) or member.name.startswith("/"):
                            raise RuntimeError("Unsafe path in continuation archive.")
                        target = os.path.join(extracted, *parts)
                        if member.isdir():
                            os.makedirs(target, exist_ok=True)
                        else:
                            os.makedirs(os.path.dirname(target), exist_ok=True)
                            with bundle.extractfile(member) as src, open(target, "wb") as dst:
                                shutil.copyfileobj(src, dst)
                if not os.path.isfile(os.path.join(extracted, "nodes.py")):
                    raise RuntimeError("Incomplete continuation package download.")
                with open(os.path.join(extracted, ".complete"), "w") as f:
                    f.write(revision)
                if os.path.isdir(root):
                    shutil.rmtree(root)
                os.replace(extracted, root)
        # Import nodes directly: avoid registering a second web UI or server routes.
        package_name = "_h3_studio_" + name + "_" + revision[:12]
        package = types.ModuleType(package_name)
        package.__path__ = [root]
        sys.modules[package_name] = package
        module = importlib.import_module(package_name + ".nodes")
        _CONTINUITY_MODULES[name] = module
        return module

    def _continuity_path(filename):
        # Checkpoints are app-generated basenames, never client-supplied paths.
        if not filename or os.path.basename(str(filename)) != str(filename):
            raise ValueError("Invalid continuation checkpoint name.")
        path = os.path.join(OUT, str(filename))
        if not os.path.isfile(path):
            raise ValueError("The previous latent checkpoint is missing. Restore its output files or start a new chain.")
        return path

    def _continuity_previous(p, segments):
        retry = p.get("timeline_action") == "retry"
        index = -2 if retry else -1
        if len(segments) < abs(index):
            raise ValueError("No preceding clip is available for latent continuation.")
        prev = segments[index]
        if _segment_is_trimmed(dict(prev)):
            raise ValueError("Latent continuation needs the original clip timing. Undo its manual trim or use last-frame continuation.")
        mode = p["continuation_mode"]
        if prev.get("continuation_mode") != mode:
            raise ValueError("Start a new sequence with this continuation method enabled; the preceding clip uses a different method or has no latent checkpoint.")
        _continuity_path(prev.get("latent_file"))
        if mode == "masked" and int((prev.get("handover") or {}).get("handover_end_frame", -1)) <= int(prev.get("context_head_frames") or 0):
            raise ValueError("The previous clip has no usable motion before its frozen ending. Retry it with more motion or a longer duration.")
        prior_params = prev.get("params") or {}
        if (p.get("unet") or DIT_FILE) != (prior_params.get("unet") or DIT_FILE):
            raise ValueError("Keep the same base checkpoint within a latent chain.")
        # Freeze the actual parent identity for retry, history acceptance and export.
        p["_continuity_parent"] = {k: prev.get(k) for k in (
            "job", "latent_file", "continuation_mode", "handover", "context_head_frames", "native_frames", "width", "height")}
        p["stage_source_job"] = prev.get("job")
        p["width"], p["height"] = str(prev["width"]), str(prev["height"])
        p.pop("first_frame", None)
        p["use_stage_last"] = "0"

    def _continuity_effective_segments(segments):
        """Only shorten a masked landing when its actual continuation follows it."""
        result = [dict(s) for s in segments]
        for index, following in enumerate(result[1:]):
            previous = result[index]
            if (following.get("continuation_mode") == "masked"
                    and following.get("continued_from_job") == previous.get("job")
                    and not _segment_is_trimmed(previous)):
                end = int((previous.get("handover") or {}).get("handover_end_frame", -1))
                head = int(previous.get("context_head_frames") or 0)
                if end >= head:
                    previous["trim_end_frame"] = end - head
                    _segment_source_shape(previous)
        return result

    def _continuity_validate_export(segments):
        if not segments:
            raise ValueError("The active sequence is empty.")
        method = segments[0].get("continuation_mode")
        if method not in {"motion", "masked"} or int(segments[0].get("context_head_frames") or 0):
            raise ValueError("Seamless export needs a complete chain starting with a latent-enabled starter clip.")
        for i, seg in enumerate(segments):
            if seg.get("continuation_mode") != method or _segment_is_trimmed(dict(seg)):
                raise ValueError("Seamless export needs one untrimmed latent chain. Use COMPILE for a manually edited sequence.")
            _continuity_path(seg.get("latent_file"))
            if i and seg.get("continued_from_job") != segments[i - 1].get("job"):
                raise ValueError("The clips are not in their original continuation order. Restore their order or use COMPILE.")
        return method

    def _continuity_export(jid, p):
        """Runs on the normal worker; bounded-memory upstream export decodes one clip at a time."""
        import tempfile
        j = JOBS[jid]
        segments = p["_continuity_export"]
        with GPU_LOCK, torch.no_grad():
            _check_job_cancel(jid)
            _continuity_validate_export(segments)
            j.update(status="running")
            _set_job_stage(jid, "exporting seamless chain")
            suite = _continuity_pack("suite")
            vae, = call("VAELoader", vae_name="minimax_h3_video_vae_fp16.safetensors")
            avae, = call("VAELoader", vae_name="minimax_h3_audio_vae_fp32.safetensors")
            with tempfile.TemporaryDirectory(prefix="h3_export_", dir=OUT) as temp:
                prefix = os.path.join(temp, "clip")
                for i, seg in enumerate(segments, 1):
                    src = _continuity_path(seg["latent_file"])
                    dest = f"{prefix}_{i:05d}.safetensors"
                    try:
                        os.link(src, dest)
                    except OSError:
                        shutil.copy2(src, dest)
                # Cancellation between decoded clips, without patching shared node globals.
                class ExportVAE:
                    def __init__(self, inner): self.inner = inner
                    def __getattr__(self, key): return getattr(self.inner, key)
                    def decode(self, *args, **kwargs):
                        _check_job_cancel(jid)
                        return self.inner.decode(*args, **kwargs)
                path, note = suite.H3ContinuousStitchSavedChainV14().stitch(
                    video_vae=ExportVAE(vae), audio_vae=ExportVAE(avae),
                    latent_prefix=prefix, first_clip=1, last_clip=len(segments),
                    filename_prefix=os.path.join(temp, "master"),
                    video_crossfade_frames=p["seam_video_frames"],
                    audio_crossfade_ms=p["seam_audio_ms"],
                    luminance_match=p["seam_luminance"], max_safe_tail_bridge_frames=0)
                _check_job_cancel(jid)
                filename = f"seamless_{jid}.mp4"
                os.replace(path, os.path.join(OUT, filename))
            with TIMELINE_LOCK:
                seq = _find_sequence_unlocked(p["_target_sequence_id"])
                # Never replace a master after an intervening edit or project switch.
                if seq and json.dumps(seq.get("segments"), sort_keys=True) == p["_export_snapshot"]:
                    seq["master_file"] = filename
                    _autosave_timeline_unlocked("seamless_export")
            j.update(status="done", file=filename, msg=note, export=True)
    # H3_CONTINUITY_V2_END

    def opts(node, field):
        spec = N[node].INPUT_TYPES()["required"][field]
        o = spec[1].get("options") if len(spec)>1 and isinstance(spec[1],dict) else None
        return o or (spec[0] if isinstance(spec[0],list) else [])

    SAMPLERS   = opts("KSamplerSelect","sampler_name")
    SCHEDULERS = opts("BasicScheduler","scheduler")
    LORAS      = folder_paths.get_filename_list("loras")
    REF2VA_NODE_NAME = (
        "" if LOWVRAM_T4_PROFILE else
        ("MiniMaxH3ReferenceToVideo" if "MiniMaxH3ReferenceToVideo" in N else "")
    )

    def _extract_model_output(x):
        if isinstance(x, (tuple, list)):
            return x[0]
        for attr in ("result", "results", "output", "outputs"):
            if hasattr(x, attr):
                v = getattr(x, attr)
                if isinstance(v, (tuple, list)):
                    return v[0]
                if v is not None:
                    return v
        try:
            vals = list(x)
            if vals:
                return vals[0]
        except Exception:
            pass
        return x

    def _invoke_patch_node(node_name, **kwargs):
        cls = N[node_name]
        inst = cls()
        fn_name = getattr(cls, "FUNCTION", None)
        if fn_name and hasattr(inst, fn_name):
            return _extract_model_output(getattr(inst, fn_name)(**kwargs))
        if hasattr(inst, "execute"):
            return _extract_model_output(inst.execute(**kwargs))
        if hasattr(cls, "execute"):
            return _extract_model_output(cls.execute(**kwargs))
        raise RuntimeError(f"{node_name} exposes neither FUNCTION nor execute().")

    def _apply_sparse_attention(base_model, sparse_percent):
        """Apply flat sparse attention using H3-Optimizations' AUTO backend resolver.

        The old production path hard-selected Advanced/Kitchen INT8. That is a hard
        requirement and crashes when any relevant QKV weight is floating (for
        example after a LoRA/patch composition). The normal node preserves the same
        flat budget when denser_early_late_steps=False, but chooses a checkpoint-
        compatible backend automatically and can fall back safely.
        """
        pct = max(0.0, min(100.0, float(sparse_percent or 0.0)))
        if pct <= 0:
            return base_model, 0.0
        budget = pct / 100.0

        # Current production schema:
        #   model, video_budget, denser_early_late_steps
        # Keep the user's "flat sparse %" semantics by disabling the denser ramp.
        patched = _invoke_patch_node(
            "H3SparseAttention",
            model=base_model,
            video_budget=budget,
            denser_early_late_steps=False,
        )
        return patched, budget

    def _same_patcher(a, b):
        if a is b:
            return True
        for x, y in ((a, b), (b, a)):
            fn = getattr(x, "is_clone", None)
            if callable(fn):
                try:
                    if fn(y):
                        return True
                except Exception:
                    pass
        return False

    def _patcher_from_obj(obj):
        if obj is None:
            return None
        # ModelPatcher itself.
        if hasattr(obj, "model") and hasattr(obj, "load_device") and hasattr(obj, "offload_device"):
            return obj
        # Comfy CLIP / VAE wrappers normally expose their ModelPatcher here.
        for attr in ("patcher", "model_patcher"):
            p = getattr(obj, attr, None)
            if p is not None:
                return p
        return None

    def _stack_weight_gib(model, clip, vae, avae, dit_estimate=None):
        """Measure the active checkpoint, including dtype changes. Unknown DiTs must not force a full load."""
        total = 0.0
        for obj, fallback in ((model, dit_estimate), (clip, TEXT_ENCODER_GIB),
                              (vae, VIDEO_VAE_GIB), (avae, AUDIO_VAE_GIB)):
            try:
                size = int(_patcher_from_obj(obj).model_size()) / 1024**3
            except (AttributeError, TypeError, ValueError, RuntimeError):
                size = 0
            if size <= 0:
                if not fallback:
                    return None
                size = float(fallback)
            total += size
        return total

    def _sampling_headroom_gib(width, height, frames):
        # H3 uses five latent time rows per 17 frames plus two for the
        # final five frames. One FP16 attention projection is 56 x 128
        # values per spatial token. Allow four Q/K/V sets for intermediate
        # buffers and workspace. This is a planning estimate, not a peak cap.
        rows = ((frames - 5) // 17 * 5 + 2) * (width // 32) * (height // 32)
        projection_gib = rows * 56 * 128 * 2 / 1024**3
        return max(FULL_RESIDENCY_WORKING_HEADROOM_GIB, RESERVE_VRAM + 12 * projection_gib)

    def _pin_persistent_stack(model, clip, vae, avae, reason="resident", *,
                              min_free_gib=FULL_RESIDENCY_WORKING_HEADROOM_GIB):
        """Keep the full stack resident; make the already-resident case nearly free."""
        if not FULL_STACK_RESIDENCY:
            return False
        patchers=[]; seen=set()
        for obj in (model, clip, vae, avae):
            p = _patcher_from_obj(obj)
            if p is None:
                return False
            if id(p) in seen:
                continue
            seen.add(id(p)); patchers.append(p)
        if not patchers:
            return False

        def missing_bytes(p):
            for lm in mm.current_loaded_models:
                if _same_patcher(getattr(lm, "model", None), p):
                    missing = int(lm.model_memory()) - int(lm.model_loaded_memory())
                    return missing if missing > (32 << 20) else 0
            return max(1, int(p.model_size()))

        try:
            needed = sum(missing_bytes(p) for p in patchers)
            if needed:
                # Never force a load that would consume the sampling reserve.
                if _resident_free_gib() - needed / 1024**3 < min_free_gib:
                    log(f"  ↳ skip full stack ({reason}): need {needed/1024**3:.1f} GiB + {min_free_gib:.1f} GiB free")
                    return False
                with torch.no_grad():
                    try:
                        mm.load_models_gpu(patchers, force_full_load=True)
                    except TypeError:
                        mm.load_models_gpu(patchers)
                torch.cuda.synchronize()
                if any(missing_bytes(p) for p in patchers):
                    log(f"  ↳ partial stack after load ({reason})")
                    return False
            free_b,total_b = torch.cuda.mem_get_info()
            if free_b / 1024**3 < min_free_gib:
                log(f"  ↳ low headroom ({reason}): {free_b/1024**3:.2f} GiB free, target {min_free_gib:.2f} GiB")
                return False
            if needed:
                log(f"  ✓ persistent stack restored ({reason}): {(total_b-free_b)/1024**3:.1f}/{total_b/1024**3:.1f} GiB")
            return True
        except Exception as e:
            log(f"  ⚠ persistent-stack pin skipped ({reason}): {e}")
            return False

    def _selective_te_evict_keep_dit(model):
        """Safely transition from the conditioning stack to the H3 DiT.

        V86 retains a partitioned-card fallback for the larger quality text encoder:
        when the DiT was not already resident, the old path attempted to load the
        ~19.5 GiB DiT *before* unloading the ~25.2 GiB Qwen3-VL encoder. On a
        partitioned card that creates an impossible transient residency state and can destabilize
        Comfy's pin/unpin + CUDA allocator path.

        New rule:
          1) synchronize all conditioning work;
          2) if DiT is not resident, unload conditioning models FIRST;
          3) only then load the DiT;
          4) if DiT is already resident, evict everything else while preserving it.
        """
        # Never move/free model storage while asynchronous conditioning kernels may
        # still be referencing it.
        torch.cuda.synchronize()

        loaded = list(getattr(mm, "current_loaded_models", []))
        dit_loaded = None
        for lm in loaded:
            if _same_patcher(getattr(lm, "model", None), model):
                dit_loaded = lm
                break

        t0 = time.perf_counter()

        if dit_loaded is None:
            log("  ↳ partitioned-card handoff: unload conditioning stack BEFORE loading DiT")

            # The Python wrappers remain cached; this only moves/unloads GPU-resident
            # model storage so the 27GB-class text encoder cannot overlap the DiT.
            try:
                mm.unload_all_models()
            except Exception as e:
                log(f"  ⚠ conditioning unload warning: {e}")

            gc.collect()
            try:
                mm.soft_empty_cache()
            except Exception:
                pass

            # Do not call torch.cuda.empty_cache() in the middle of the model-manager
            # handoff. Comfy can reuse allocator blocks directly, and avoiding an
            # extra allocator flush also avoids racing its pin/unpin worker.
            with torch.no_grad():
                if LOWVRAM_T4_PROFILE:
                    # Dynamic VRAM must remain free to page GGUF blocks; forcing a full
                    # 11.4 GB model plus activations defeats the 16 GB profile.
                    mm.load_models_gpu([model])
                else:
                    try:
                        mm.load_models_gpu([model], force_full_load=True)
                    except TypeError:
                        mm.load_models_gpu([model])

            torch.cuda.synchronize()

            loaded = list(getattr(mm, "current_loaded_models", []))
            for lm in loaded:
                if _same_patcher(getattr(lm, "model", None), model):
                    dit_loaded = lm
                    break

            if dit_loaded is None:
                raise RuntimeError("H3 DiT did not become resident after the safe TE→DiT handoff.")
        else:
            # This branch is mainly useful on larger cards / warm jobs.
            mm.free_memory(1e30, mm.get_torch_device(), keep_loaded=[dit_loaded])
            torch.cuda.synchronize()
            gc.collect()
            try:
                mm.soft_empty_cache()
            except Exception:
                pass

        if not any(
            _same_patcher(getattr(lm, "model", None), model)
            for lm in getattr(mm, "current_loaded_models", [])
        ):
            raise RuntimeError("Safe conditioning handoff unexpectedly unloaded the H3 DiT.")

        sec = time.perf_counter() - t0
        free_gib = torch.cuda.mem_get_info()[0] / 1024**3
        log(f"  ✓ safe TE→DiT handoff: {sec:.2f}s · DiT resident · {free_gib:.1f} GiB free")
        return sec

    # ── 3. Progress ────────────────────────────────────────────────────────────
    PROG = {"cur":0,"total":0,"stage":"idle"}

    # ── Continuous GPU telemetry ────────────────────────────────────────────────
    # Sample nvidia-smi once per second. The latest sample is exposed to the UI,
    # and while a render is active a compact line is also injected into RAW CONSOLE
    # every two seconds so the generation transcript contains utilization history.
    _GPU_LOCK = threading.Lock()
    _GPU_TELEMETRY = {
        "ok": False, "ts": 0.0, "util": None, "mem_util": None,
        "mem_used_mb": None, "mem_total_mb": None, "temp_c": None,
        "power_w": None, "power_limit_w": None, "clock_mhz": None,
        "stage": "idle", "error": "starting",
    }

    def _gpu_sample():
        fields = (
            "utilization.gpu,utilization.memory,memory.used,memory.total,"
            "temperature.gpu,power.draw,power.limit,clocks.current.graphics"
        )
        cmd = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", "0"]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=4)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout or "nvidia-smi failed").strip())
        vals = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        if len(vals) < 8:
            raise RuntimeError("unexpected nvidia-smi output: " + r.stdout.strip())
        def num(x, kind=float):
            try: return kind(float(x)) if kind is int else float(x)
            except Exception: return None
        return {
            "ok": True, "ts": time.time(),
            "util": num(vals[0], int), "mem_util": num(vals[1], int),
            "mem_used_mb": num(vals[2]), "mem_total_mb": num(vals[3]),
            "temp_c": num(vals[4]), "power_w": num(vals[5]),
            "power_limit_w": num(vals[6]), "clock_mhz": num(vals[7], int),
            "stage": PROG.get("stage", "idle"), "error": "",
        }

    def _gpu_monitor_loop():
        last_console = 0.0
        while True:
            try:
                sample = _gpu_sample()
            except Exception as e:
                sample = dict(_GPU_TELEMETRY)
                sample.update(ok=False, ts=time.time(), stage=PROG.get("stage", "idle"), error=str(e))
            with _GPU_LOCK:
                _GPU_TELEMETRY.clear(); _GPU_TELEMETRY.update(sample)
            now = time.time()
            stage = PROG.get("stage", "idle")
            if sample.get("ok") and stage not in ("idle", "ready") and now - last_console >= 2.0:
                used = (sample.get("mem_used_mb") or 0) / 1024.0
                total = (sample.get("mem_total_mb") or 0) / 1024.0
                _console_push(
                    "[GPU] "
                    f"util={sample.get('util')}% | mem-util={sample.get('mem_util')}% | "
                    f"VRAM={used:.1f}/{total:.1f} GiB | temp={sample.get('temp_c')}C | "
                    f"power={sample.get('power_w'):.0f}/{sample.get('power_limit_w'):.0f} W | "
                    f"clock={sample.get('clock_mhz')} MHz | stage={stage}",
                    "stdout")
                last_console = now
            time.sleep(1.0)

    threading.Thread(target=_gpu_monitor_loop, daemon=True, name="gpu-telemetry").start()
    class JobCancelled(RuntimeError):
        pass

    class GenerationRestart(RuntimeError):
        """Abort the current generation attempt and restart from source inputs.

        Used for sampler failures where reusing an already-touched latent/noise/model
        could contaminate the retry. The exception MUST escape _generate so the whole
        Python frame (including latent, positive conditioning and sampler state) dies
        before the next attempt is constructed.
        """
        def __init__(self, params, reason, detail=''):
            super().__init__(reason)
            self.params = dict(params or {})
            self.reason = str(reason or 'restart')
            self.detail = str(detail or '')

    _PIPELINE_STAGE_BASE = {
        "queued": 0.0,
        "loading model": 2.0,
        "applying sparse attention": 7.0,
        "conditioning": 10.0,
        "evicting text encoder": 16.0,
        "sampling": 20.0,
        "OOM fallback / evicting text encoder": 20.0,
        "sparse compatibility fallback / dense": 20.0,
        "sparse runtime-state fallback / dense": 20.0,
        "preparing decode": 77.0,
        "freeing dit for vae": 79.0,
        "decoding video": 82.0,
        "decoding audio": 91.0,
        "muxing": 95.0,
        "saving": 97.0,
        "retiming exact duration": 98.0,
        "upscaling delivery": 98.6,
        "packaging projection output": 99.2,
        "stitching timeline": 99.5,
        "done": 100.0,
    }

    def _pipeline_percent(stage, cur=0, total=0):
        stage = str(stage or "queued")
        if stage == "sampling":
            try:
                r = max(0.0, min(1.0, float(cur) / max(1.0, float(total))))
            except Exception:
                r = 0.0
            return 20.0 + 55.0 * r
        return float(_PIPELINE_STAGE_BASE.get(stage, 1.0))

    def _set_job_stage(jid, stage):
        now = time.time()
        old = PROG.get("stage")
        PROG.update(stage=stage, cur=0, total=0)
        j = JOBS.get(jid) if "JOBS" in globals() else None
        if j is not None:
            j["stage"] = stage
            j["stage_started"] = now
            j["last_activity"] = now
            j["cur"] = 0
            j["total"] = 0
        if old != stage:
            log(f"  ↳ job {jid} stage → {stage}")
            _ml_observe(
                "notebook_h3_generation_stage", action=str(stage), target="generation",
                meta={"job_id": jid, "stage": str(stage)},
            )

    def _job_cancel_requested(jid=None):
        if jid is None:
            jid = globals().get("QUEUE_ACTIVE_JOB")
        if not jid or "JOBS" not in globals():
            return False
        return bool(JOBS.get(jid, {}).get("cancel_requested"))

    def _check_job_cancel(jid):
        if _job_cancel_requested(jid):
            raise JobCancelled("Generation cancelled by user.")

    def _h3_progress_hook(cur, total, preview=None, **kw):
        PROG.update(cur=cur, total=total)
        jid = globals().get("QUEUE_ACTIVE_JOB")
        if jid and jid in JOBS:
            JOBS[jid]["cur"] = cur
            JOBS[jid]["total"] = total
            JOBS[jid]["last_activity"] = time.time()
        if jid and _job_cancel_requested(jid):
            raise JobCancelled("Generation cancelled by user.")

    comfy.utils.set_progress_bar_global_hook(_h3_progress_hook)

    # ── 4. Model cache ─────────────────────────────────────────────────────────
    CACHE = {}

    def _invalidate_cached_variant(reason=""):
        """Drop only the job-specific patched MODEL variant.

        H3-Optimizations stores request-local runtime state on descendant
        ModelPatchers. If sparse execution reports a cube-order/session conflict,
        never reuse that descendant on the retry or the next queued job.
        The clean base transformer / CLIP / VAEs remain cached.
        """
        had_variant = CACHE.get("variant_model") is not None
        CACHE.pop("variant_key", None)
        CACHE.pop("variant_model", None)
        CACHE.pop("variant_info", None)
        if had_variant:
            log("  ↳ discarded cached patched MODEL variant"
                + (f" · {reason}" if reason else ""))
        gc.collect()
        try:
            mm.soft_empty_cache()
        except Exception:
            pass

    def _patch_count(model):
        """Count patch entries, not just patch keys. Two stacked LoRAs usually patch
        the same parameter names, so len(model.patches) alone cannot prove the second
        LoRA was actually added."""
        patches = getattr(model, "patches", {}) or {}
        total = 0
        for v in patches.values():
            if isinstance(v, (list, tuple)):
                total += len(v)
            else:
                total += 1
        return total

    def _ensure_optional_lora_selected(name):
        base = os.path.basename(str(name or ""))
        if base == MOTION8_FILE and not os.path.exists(MOTION8_PATH):
            if not _ensure_motion8_lora(): raise RuntimeError("Motion Enhancer could not be downloaded.")
        elif base == LIGHTNING_FILE and not os.path.exists(LIGHTNING_PATH):
            if not _ensure_lightning_lora(): raise RuntimeError("FL2VA Turbo accelerator could not be downloaded.")
        elif base == REF2VA_LIGHTNING_FILE and not os.path.exists(REF2VA_LIGHTNING_PATH):
            if not _ensure_ref2va_lightning_lora(): raise RuntimeError("Ref2VA Turbo accelerator could not be downloaded.")
        elif base == MEDIUM8_FILE and not os.path.exists(MEDIUM8_PATH):
            if not _ensure_medium8_lora(False): raise RuntimeError("FL2VA Medium 8-Step accelerator could not be downloaded.")
        elif base == MEDIUM8_REF2VA_FILE and not os.path.exists(MEDIUM8_REF2VA_PATH):
            if not _ensure_medium8_lora(True): raise RuntimeError("Ref2VA Medium 8-Step accelerator could not be downloaded.")
        elif base == TAOMATE_FILE and not os.path.exists(TAOMATE_PATH):
            if not _ensure_taomate_lora(): raise RuntimeError("TaoMate-H3 3-Step accelerator could not be downloaded.")
        elif base == EQUIRECT360_FILE and not os.path.exists(EQUIRECT360_PATH):
            if not _ensure_equirect360_lora(): raise RuntimeError("360 Equirect LoRA could not be downloaded.")
        elif base == VR180SBS_FILE and not os.path.exists(VR180SBS_PATH):
            if not _ensure_vr180sbs_lora(): raise RuntimeError("VR180 SBS LoRA could not be downloaded.")

    def _apply_lora_checked(model, name, strength, label):
        if not name or name == "none" or float(strength) == 0:
            return model, None
        _ensure_optional_lora_selected(name)
        try:
            folder_paths.cache_helper.clear()
        except Exception:
            pass
        before = _patch_count(model)
        model, = call("LoraLoaderModelOnly", model=model, lora_name=name,
                      strength_model=float(strength))
        after = _patch_count(model)
        if after <= before:
            raise RuntimeError(
                f"{label} LoRA '{name}' applied 0 new patch entries. "
                f"It is not compatible with {DIT_FILE}, or ComfyUI could not map its keys.")
        info = f"{label}: {name} @ {float(strength):g} (+{after-before} patches)"
        log(f"  ✓ LoRA ACTIVE: {info}")
        return model, info

    def get_models(weight_dtype, lora, lora_strength, action=False,
                   action_strength=ACTION_STRENGTH, lightning=False,
                   lightning_strength=LIGHTNING_STRENGTH, medium8=False,
                   medium8_strength=MEDIUM8_STRENGTH, taomate=False,
                   taomate_strength=TAOMATE_STRENGTH, unet=None, extra_loras=None):
        """Cache the base H3 weights and stack generation LoRAs on a clone per job.

        Stack order: primary creative LoRA, up to four user rack LoRAs,
        optional Action/CivitAI H3 LoRA, then Turbo/Lightning acceleration.
        """
        unet = unet or DIT_FILE
        if CACHE.get("key") != (unet, weight_dtype):
            if CACHE.get("key") is not None:
                old_key = CACHE.get("key")
                log(f"  ↳ base-model switch: unloading old active stack {old_key[0]} before loading {unet}")
                try: torch.cuda.synchronize()
                except Exception: pass
                try: mm.unload_all_models()
                except Exception as e: log(f"  ⚠ model-switch unload warning: {e}")
                CACHE.clear(); gc.collect()
                try: mm.soft_empty_cache()
                except Exception: pass
                try: torch.cuda.empty_cache(); torch.cuda.synchronize()
                except Exception: pass
            else:
                CACHE.clear()
            PROG["stage"] = "loading unet"
            log(f"  loading transformer: {unet}")
            if str(unet).lower().endswith(".gguf"):
                gguf_loader = (
                    "UnetLoaderGGUFDynamicVRAM"
                    if "UnetLoaderGGUFDynamicVRAM" in N
                    else "UnetLoaderGGUF"
                )
                # ComfyUI-GGUF returns the model first, optionally followed by its filename.
                base = call(gguf_loader, unet_name=unet)[0]
                log(f"  ✓ GGUF loader -> {gguf_loader}")
            else:
                from h3_pdd import load_h3_unet
                base = load_h3_unet(unet, weight_dtype, call, log)
            PROG["stage"] = "loading clip"
            clip, = call("CLIPLoader",
                         clip_name=TEXT_ENCODER_FILE,
                         type="minimax")
            PROG["stage"] = "loading vae"
            vae,  = call("VAELoader", vae_name="minimax_h3_video_vae_fp16.safetensors")
            avae, = call("VAELoader", vae_name="minimax_h3_audio_vae_fp32.safetensors")
            CACHE.update(key=(unet, weight_dtype), base=base, clip=clip,
                         vae=vae, avae=avae)

        use_action = str(action).lower() in ("1", "true", "yes", "on")
        use_lightning = str(lightning).lower() in ("1", "true", "yes", "on")
        use_medium8 = str(medium8).lower() in ("1", "true", "yes", "on")
        use_taomate = str(taomate).lower() in ("1", "true", "yes", "on")
        if sum(bool(x) for x in (use_lightning, use_medium8, use_taomate)) > 1:
            raise RuntimeError("FAST, MEDIUM 8-Step, and legacy TaoMate are alternative acceleration LoRAs; choose one.")
        norm_extra_loras = []
        for item in (extra_loras or []):
            try:
                name, strength = item
                name = str(name or "none")
                strength = float(strength)
            except Exception:
                continue
            if name == MOTION8_FILE and os.path.basename(str(unet)) != FALLBACK_DIT_FILE:
                log("  ↳ Motion 8-Step Enhancer only targets stock FL2VA; skipping it for this checkpoint")
                continue
            if name != "none" and abs(strength) > 1e-6:
                norm_extra_loras.append((name, strength))

        motion8_active = (
            (str(lora or "none") == MOTION8_FILE and abs(float(lora_strength or 0.0)) > 1e-6)
            or any(name == MOTION8_FILE for name, _ in norm_extra_loras)
        )
        if motion8_active and (use_lightning or use_medium8):
            raise RuntimeError(
                "Motion Enhancer and the selected speed/quality accelerator are alternative LoRAs; "
                "refusing to silently disable either one. Turn one OFF in the LoRA rack."
            )

        # NEVER reuse a patched ModelPatcher across jobs. H3-Optimizations and LoRA
        # loaders attach request-local patch/runtime state to descendants. Reusing a
        # descendant can carry stale wrapper/cube-order/patch state into the next clip.
        # Keep the expensive pristine base weights cached, but clone a fresh patcher for
        # every generation attempt. ComfyUI ModelPatcher.clone() is intentionally cheap.
        _base = CACHE["base"]
        _clone = getattr(_base, "clone", None)
        if not callable(_clone):
            raise RuntimeError("Loaded H3 ModelPatcher does not support clone(); refusing cross-job model-state reuse.")
        model = _clone()
        infos = []
        model, info = _apply_lora_checked(model, lora, lora_strength, "primary")
        if info: infos.append(info)

        already_applied = {str(lora or "none")}
        for idx, (extra_name, extra_strength) in enumerate(norm_extra_loras, start=1):
            if extra_name in already_applied:
                log(f"  ↳ extra LoRA slot {idx}: {extra_name} already applied; skipping duplicate")
                continue
            model, info = _apply_lora_checked(model, extra_name, extra_strength, f"extra{idx}")
            if info:
                infos.append(info)
                already_applied.add(extra_name)

        if use_action:
            if not ACTION_AVAILABLE or not ACTION_FILE or not ACTION_PATH or not os.path.exists(ACTION_PATH):
                raise RuntimeError(
                    "The action LoRA is enabled, but no MiniMax-H3-compatible file from "
                    f"CivitAI model {ACTION_MODEL_ID} is available. Check the startup log.")
            if ACTION_FILE in already_applied:
                log("  ↳ action LoRA is already present in the LoRA rack; not applying twice")
            else:
                model, info = _apply_lora_checked(
                    model, ACTION_FILE, action_strength, "action")
                if info:
                    infos.append(info)
                    already_applied.add(ACTION_FILE)

        if use_lightning:
            is_ref2va = os.path.basename(str(unet)).lower().startswith("minimax_h3_ref2va")
            lightning_file = REF2VA_LIGHTNING_FILE if is_ref2va else LIGHTNING_FILE
            lightning_path = REF2VA_LIGHTNING_PATH if is_ref2va else LIGHTNING_PATH
            _ensure_optional_lora_selected(lightning_file)
            if not os.path.exists(lightning_path):
                raise RuntimeError(f"Turbo/Lightning is enabled but {lightning_file} could not be prepared.")
            if lightning_file in already_applied:
                log("  ↳ Turbo/Lightning file is already present in the LoRA rack; not applying twice")
            else:
                model, info = _apply_lora_checked(
                    model, lightning_file, lightning_strength,
                    "Ref2VA Turbo" if is_ref2va else "Lightning")
                if info: infos.append(info)

        if use_medium8:
            is_ref2va = os.path.basename(str(unet)).lower().startswith("minimax_h3_ref2va")
            medium_file = MEDIUM8_REF2VA_FILE if is_ref2va else MEDIUM8_FILE
            medium_path = MEDIUM8_REF2VA_PATH if is_ref2va else MEDIUM8_PATH
            _ensure_optional_lora_selected(medium_file)
            if not os.path.exists(medium_path):
                raise RuntimeError(f"MEDIUM 8-Step is enabled but {medium_file} could not be prepared.")
            if medium_file in already_applied:
                log("  ↳ MEDIUM 8-Step file is already present in the LoRA rack; not applying twice")
            else:
                model, info = _apply_lora_checked(
                    model, medium_file, medium8_strength,
                    "Ref2VA Medium 8-Step" if is_ref2va else "FL2VA Medium 8-Step")
                if info: infos.append(info)

        if use_taomate:
            if os.path.basename(str(unet)) != FALLBACK_DIT_FILE:
                raise RuntimeError("TaoMate 3-Step preset currently targets the stock MiniMax H3 FL2VA checkpoint only.")
            _ensure_optional_lora_selected(TAOMATE_FILE)
            if TAOMATE_FILE not in already_applied:
                model, info = _apply_lora_checked(model, TAOMATE_FILE, taomate_strength, "TaoMate 3-Step")
                if info: infos.append(info)

        variant_info = " | ".join(infos) or "none"
        return model, CACHE["clip"], CACHE["vae"], CACHE["avae"], variant_info

    # Preload the active base model before the UI starts. FAST STARTUP still skips
    # optional accelerator downloads / startup benchmarks, but it no longer means
    # "cold model". Full-card profiles keep the entire stack resident; partitioned
    # cards keep the DiT resident and greedily keep VAEs (and the TE only when there
    # is genuinely enough headroom) so first GENERATE avoids an avoidable cold load.
    STARTUP_PARTIAL_MIN_FREE_GIB = max(float(RESERVE_VRAM) + 4.0, 9.0)

    def _can_keep_stack(weights_gib, headroom_gib):
        label = "unknown" if weights_gib is None else f"{weights_gib:.1f} GiB"
        log(f"  VRAM budget: weights {label} + workspace {headroom_gib:.1f} GiB "
            f"on {_physical_vram_gib:.1f} GiB device")
        return (FULL_STACK_RESIDENCY and weights_gib is not None
                and weights_gib + headroom_gib <= _physical_vram_gib)

    def _resident_free_gib():
        try:
            return torch.cuda.mem_get_info()[0] / 1024**3
        except Exception:
            return 0.0

    def _prepare_sampler_memory(jid, p, model, clip, vae, avae, width, height, frames):
        """Choose residency for this attempt, then record the actual handoff."""
        j = JOBS[jid]
        forced = str(p.get("_force_te_evict") or "0").lower() in ("1", "true", "yes", "on")
        j["te_evict_sec"] = 0.0
        keep_stack = False
        if FULL_STACK_RESIDENCY and not forced:
            target = _sampling_headroom_gib(width, height, frames)
            weights = _stack_weight_gib(model, clip, vae, avae)
            if _can_keep_stack(weights, target):
                keep_stack = _pin_persistent_stack(
                    model, clip, vae, avae, reason="pre-sample", min_free_gib=target)

        if keep_stack:
            mode = "full_resident"
        elif (forced or FULL_STACK_RESIDENCY or not ZERO_RELOAD_PARTITIONED
              or _resident_free_gib() < ZERO_RELOAD_MIN_FREE_GIB):
            _set_job_stage(jid, "evicting text encoder")
            j["te_evict_sec"] = round(_selective_te_evict_keep_dit(model), 3)
            mode = "te_only_evict_forced" if forced else "te_only_evict"
        else:
            mode = "zero_reload"

        free = _resident_free_gib()
        if A100_80_PROFILE and free < RESERVE_VRAM:
            mm.soft_empty_cache()
            free = _resident_free_gib()
        j["residency_mode"] = mode
        j["pre_sample_free_gib"] = round(free, 3)
        note = f"Sampler handoff: {mode} · {free:.2f} GiB free"
        j["memlog"] = j.get("memlog", "") + note + "\n"
        log("  " + note)
        if A100_80_PROFILE and free < RESERVE_VRAM:
            raise RuntimeError(
                f"Insufficient GPU memory before sampling: {free:.2f} GiB free after offload, "
                f"{RESERVE_VRAM:.1f} GiB reserve required. Check other GPU workloads or reduce clip size.")
        return keep_stack

    def _load_resident_patcher(obj, label, estimated_gib=0.0, *, mandatory=False):
        """Load one Comfy patcher now while preserving real activation headroom."""
        patcher = _patcher_from_obj(obj)
        if patcher is None:
            log(f"  ↳ resident preload skipped: {label} has no ModelPatcher")
            return False

        free_before = _resident_free_gib()
        if (not mandatory and estimated_gib > 0 and
                free_before - float(estimated_gib) < STARTUP_PARTIAL_MIN_FREE_GIB):
            log(
                f"  ↳ resident preload skip {label}: ~{estimated_gib:.2f} GiB would leave "
                f"{max(0.0, free_before-estimated_gib):.1f} GiB free "
                f"(< {STARTUP_PARTIAL_MIN_FREE_GIB:.1f} GiB target)"
            )
            return False

        try:
            with torch.no_grad():
                try:
                    mm.load_models_gpu([patcher], force_full_load=True)
                except TypeError:
                    mm.load_models_gpu([patcher])
            torch.cuda.synchronize()
            free_after = _resident_free_gib()
            log(f"  ✓ resident preload {label}: {free_before:.1f} -> {free_after:.1f} GiB free")
            return True
        except Exception as exc:
            log(f"  ⚠ resident preload {label} skipped: {exc}")
            try:
                mm.soft_empty_cache()
            except Exception:
                pass
            return False

    def _preload_model_residency(unet_name, *, reason="startup", estimated_dit_gib=None):
        """Load the selected base model before use and maximize safe residency."""
        if LOWVRAM_T4_PROFILE:
            return False, "T4 DynamicVRAM stays demand-paged"

        PROG["stage"] = "startup preload" if reason == "startup" else "loading model to GPU"
        log(f"  ↳ {reason}: preloading base model to GPU -> {unet_name}")

        model, clip, vae, avae, info = get_models(
            "default", "none", 0.0,
            action=False, action_strength=ACTION_STRENGTH,
            lightning=False, lightning_strength=LIGHTNING_STRENGTH,
            unet=unet_name,
        )

        weights = _stack_weight_gib(model, clip, vae, avae, estimated_dit_gib)
        if (_can_keep_stack(weights, FULL_RESIDENCY_WORKING_HEADROOM_GIB)
                and _pin_persistent_stack(model, clip, vae, avae, reason=reason)):
            free_b, total_b = torch.cuda.mem_get_info()
            used = (total_b-free_b)/1024**3
            total = total_b/1024**3
            note = f"full stack resident · {used:.1f}/{total:.1f} GiB used"
            log(f"  ✓ {reason} residency complete: {note}")
            return True, note

        dit_est = float(estimated_dit_gib or 19.55)
        loaded = []
        if _load_resident_patcher(model, "DiT", dit_est, mandatory=True):
            loaded.append("DiT")
        else:
            raise RuntimeError("Active H3 DiT could not be preloaded to GPU.")

        if _load_resident_patcher(vae, "video VAE", VIDEO_VAE_GIB):
            loaded.append("video VAE")
        if _load_resident_patcher(avae, "audio VAE", AUDIO_VAE_GIB):
            loaded.append("audio VAE")
        if _load_resident_patcher(clip, "conditioning TE", TEXT_ENCODER_GIB):
            loaded.append("TE")

        free_b, total_b = torch.cuda.mem_get_info()
        used = (total_b-free_b)/1024**3
        total = total_b/1024**3
        note = f"resident: {', '.join(loaded)} · {used:.1f}/{total:.1f} GiB used · {free_b/1024**3:.1f} GiB free"
        log(f"  ✓ {reason} residency complete: {note}")
        return True, note

    def _preload_default_gpu_stack():
        try:
            ok, note = _preload_model_residency(DIT_FILE, reason="startup")
            PROG["stage"] = "ready"
            if ok:
                log(f"  ✓ active base model is HOT before UI launch · {note}")
            return bool(ok)
        except Exception as e:
            PROG["stage"] = "ready"
            log(f"  ⚠ startup GPU preload warning: {e}")
            log("    UI will still start; Comfy will retry model loading on GENERATE.")
            return False

    if LOWVRAM_T4_PROFILE:
        STARTUP_GPU_PRELOADED = False
        PROG["stage"] = "ready"
        log("✓ T4/LOW-VRAM startup: DynamicVRAM demand paging retained by design")
    else:
        STARTUP_GPU_PRELOADED = _preload_default_gpu_stack()
        if FAST_STARTUP:
            log("✓ FAST STARTUP: optional downloads/benchmarks deferred · base model preload ENABLED")

    def _prepare_frame(path, width, height, fit_mode="cover"):
        """Resize without accidental aspect distortion before H3 sees the frame.
        cover = preserve aspect + center crop; contain = preserve aspect + letterbox;
        stretch = old behavior."""
        img = Image.open(path).convert("RGB")
        size = (int(width), int(height))
        resample = Image.Resampling.LANCZOS
        mode = (fit_mode or "cover").lower()
        if mode == "contain":
            fitted = ImageOps.contain(img, size, method=resample)
            canvas = Image.new("RGB", size, (0, 0, 0))
            x = (size[0] - fitted.width) // 2
            y = (size[1] - fitted.height) // 2
            canvas.paste(fitted, (x, y))
            img = canvas
        elif mode == "stretch":
            img = img.resize(size, resample)
        else:
            img = ImageOps.fit(img, size, method=resample, centering=(0.5, 0.5))
        a = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(a)[None,]

    def _load_reference_image(path):
        img = Image.open(path).convert("RGB")
        a = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(a)[None,]

    def _make_audio_dict(waveform, sample_rate):
        if waveform is None:
            return None
        if not torch.is_tensor(waveform):
            waveform = torch.as_tensor(waveform)
        waveform = waveform.detach().float().cpu()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim == 3 and waveform.shape[0] == 1:
            waveform = waveform[0]
        elif waveform.ndim != 2:
            waveform = waveform.reshape(waveform.shape[-2], waveform.shape[-1])
        return {"waveform": waveform.unsqueeze(0).contiguous(), "sample_rate": int(sample_rate)}

    # G4_CONTINUITY_V1
    def _ref_guides(p, count):
        result = []
        for key, frame in (("ref_first_guide", 0), ("ref_last_guide", -1)):
            index = int(p.get(key) or 0)
            if not 0 <= index <= count:
                raise ValueError(f"{key}: Picture {index} is not uploaded.")
            if index:
                result.append((index, frame))
        return result

    def _configure_reference_follow(p, image_count, video_count):
        """Use a new shot with Picture 1 at frame zero and the complete Video 1 trim."""
        if p.get("ref_follow") != "1":
            return
        if not image_count or not video_count:
            raise ValueError("Follow Video 1 needs Picture 1 and Video 1.")
        if p.get("continuation_mode") in {"masked", "motion"}:
            raise ValueError("Turn off clip continuity to start a new shot on Picture 1.")
        p.update(ref_first_guide="1", ref_last_guide="0", image_fit="contain",
                 length_mode="seconds", playback_speed="1")

    def _set_reference_opening(images, opening):
        # Reuse the fitted guide, not the VAE's reconstruction. Do not copy the full clip.
        if opening is not None:
            with torch.inference_mode():
                images[0].copy_(opening[0])

    def _ref_tags(prompt, images, videos, audios):
        counts = {"Picture": images, "Video": videos, "Audio": audios}
        for kind, number in re.findall(r"<(Picture|Video|Audio)\s+(\d+)>", prompt):
            if not 1 <= int(number) <= counts[kind]:
                raise ValueError(f"<{kind} {number}> has no reference; available count: {counts[kind]}.")

    def _ref_media_preflight(paths, kind):
        total = 0.0
        audio_count = 0
        for path in paths:
            proc = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                "format=duration:stream=codec_type,duration", "-of", "json", str(path)],
                capture_output=True, text=True, timeout=20)
            if proc.returncode:
                raise ValueError(f"Cannot inspect reference {os.path.basename(path)}")
            info = json.loads(proc.stdout)
            streams = [x for x in info.get("streams", []) if x.get("codec_type") == kind]
            if not streams:
                raise ValueError(f"Reference has no {kind} stream.")
            duration = float(streams[0].get("duration") or info.get("format", {}).get("duration") or 0)
            if not 2.0 <= duration <= 15.05:
                raise ValueError(f"Each {kind} reference must be 2–15 seconds; got {duration:.2f}s.")
            total += duration
            audio_count += int(any(x.get("codec_type") == "audio" for x in info.get("streams", [])))
        if total > 15.05:
            raise ValueError(f"Combined {kind} references exceed 15 seconds ({total:.2f}s).")
        return audio_count

    def _trim_reference_video_upload(path, start_sec=None, end_sec=None):
        """Trim a Ref2VA control video before preflight/model ingestion.

        The browser submits non-destructive in/out seconds. The original upload is
        only a temporary request asset, so after a successful trim we keep the trimmed
        MP4 and remove that temporary source copy.
        """
        duration = _probe_media_duration(path)
        if duration is None or duration <= 0:
            raise ValueError(f"Could not determine duration for {os.path.basename(path)}")
        try:
            start = float(start_sec) if start_sec not in (None, "") else 0.0
        except Exception:
            start = 0.0
        try:
            end = float(end_sec) if end_sec not in (None, "") else float(duration)
        except Exception:
            end = float(duration)
        if not np.isfinite(start): start = 0.0
        if not np.isfinite(end) or end <= 0: end = float(duration)
        start = max(0.0, min(float(duration), start))
        end = max(start, min(float(duration), end))
        selected = end - start
        if selected < 2.0 - 1e-3 or selected > 15.05:
            raise ValueError(
                f"Each trimmed video reference must be 2–15 seconds; selected {selected:.2f}s "
                f"from {os.path.basename(path)}."
            )
        # No transcode when the user kept essentially the whole clip.
        if start <= 0.015 and end >= float(duration) - 0.015:
            return path, {"start": 0.0, "end": float(duration), "duration": float(duration)}
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required to trim Ref2VA control videos")
        root, _ext = os.path.splitext(path)
        dest = root + "_trim.mp4"
        tmp = dest + ".tmp.mp4"
        for q in (dest, tmp):
            try: os.remove(q)
            except FileNotFoundError: pass
        cmd = [
            ffmpeg, "-y", "-ss", f"{start:.6f}", "-i", path, "-t", f"{selected:.6f}",
            "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", tmp,
        ]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) <= 1024:
            try: os.remove(tmp)
            except Exception: pass
            raise RuntimeError(
                "Ref2VA control-video trim failed: " + (r.stderr[-900:] if r.stderr else "ffmpeg failed")
            )
        os.replace(tmp, dest)
        try: os.remove(path)
        except OSError: pass
        return dest, {"start": start, "end": end, "duration": selected}

    def _load_reference_audio(path, required=True):
        last_err = None
        if torchaudio is not None:
            try:
                waveform, sample_rate = torchaudio.load(path)
                return _make_audio_dict(waveform, sample_rate)
            except Exception as e:
                last_err = e
        if av is not None:
            try:
                with av.open(path) as container:
                    stream = next((s for s in container.streams if s.type == "audio"), None)
                    if stream is None:
                        if required:
                            raise ValueError(f"No audio stream found in {os.path.basename(path)}")
                        return None
                    chunks = []
                    sample_rate = int(getattr(stream, "rate", None) or 48000)
                    for frame in container.decode(stream):
                        arr = np.asarray(frame.to_ndarray())
                        if arr.ndim == 1:
                            arr = arr[None, :]
                        elif arr.ndim == 2 and arr.shape[0] > 8 and arr.shape[1] <= 8:
                            arr = arr.T
                        chunks.append(arr.astype(np.float32, copy=False))
                        sample_rate = int(getattr(frame, "sample_rate", None) or sample_rate)
                    if not chunks:
                        if required:
                            raise ValueError(f"No decodable audio found in {os.path.basename(path)}")
                        return None
                    waveform = np.concatenate(chunks, axis=1)
                    return _make_audio_dict(waveform, sample_rate)
            except Exception as e:
                last_err = e
        if required:
            raise RuntimeError(f"Could not decode audio from {os.path.basename(path)}: {last_err}")
        return None

    def _load_reference_video(path, target_fps=MODEL_FPS, include_audio=True, match_frames=None):
        if av is None:
            raise RuntimeError("PyAV is required for Ref2VA video references but is not available in this runtime.")
        with av.open(path) as container:
            stream = next((s for s in container.streams if s.type == "video"), None)
            if stream is None:
                raise ValueError(f"No video stream found in {os.path.basename(path)}")
            src_fps = float(stream.average_rate) if getattr(stream, "average_rate", None) else float(target_fps)
            frames = []
            times = []
            for idx, frame in enumerate(container.decode(stream)):
                frames.append(frame.to_ndarray(format="rgb24"))
                t = frame.time
                if t is None:
                    t = idx / max(src_fps, 1e-6)
                times.append(max(0.0, float(t)))
        if not frames:
            raise ValueError(f"No video frames found in {os.path.basename(path)}")
        if len(frames) == 1:
            selected = frames
        else:
            if not times or len(times) != len(frames):
                times = [i / max(src_fps, 1e-6) for i in range(len(frames))]
            duration = max(times[-1], (len(frames) - 1) / max(src_fps, 1e-6))
            target_count = max(1, int(round(duration * float(target_fps))) + 1)
            if match_frames is not None:
                # H3 truncates references to its 17n+5 grid. Map the whole trim
                # to that grid instead, preserving both endpoints and frame order.
                target_count = int(match_frames)
                sample_times = np.linspace(times[0], times[-1], target_count)
            else:
                sample_times = np.arange(target_count, dtype=np.float32) / float(target_fps)
            if match_frames is None and abs(src_fps - float(target_fps)) < 0.25 and target_count == len(frames):
                idxs = list(range(len(frames)))
            else:
                idxs = []
                src_times = np.asarray(times, dtype=np.float32)
                for t in sample_times:
                    pos = int(np.searchsorted(src_times, t, side="left"))
                    if pos >= len(frames):
                        pos = len(frames) - 1
                    elif pos > 0 and abs(src_times[pos - 1] - t) <= abs(src_times[pos] - t):
                        pos -= 1
                    idxs.append(pos)
            selected = [frames[i] for i in idxs]
        video = torch.from_numpy(np.stack(selected).astype(np.float32) / 255.0)
        audio = _load_reference_audio(path, required=False) if include_audio else None
        return video, audio

    def _frame_like_to_pil(frame):
        if torch.is_tensor(frame):
            arr = frame.detach().float().cpu().numpy()
        else:
            arr = np.asarray(frame)
        arr = np.asarray(arr)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np.moveaxis(arr, 0, -1)
        if arr.ndim != 3:
            raise ValueError(f"unsupported frame shape: {arr.shape}")
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            vmax = float(np.nanmax(arr)) if arr.size else 0.0
            if vmax <= 1.001:
                arr = np.clip(arr, 0.0, 1.0) * 255.0
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    def _save_stage_frame_pair(jid, images):
        if images is None:
            return None, None
        try:
            first = images[0]
            last = images[-1]
        except Exception as e:
            raise RuntimeError(f"could not index decoded video frames: {e}")
        first_img = _frame_like_to_pil(first)
        last_img = _frame_like_to_pil(last)
        first_path = os.path.join(OUT, f"{jid}_stage_first.png")
        last_path = os.path.join(OUT, f"{jid}_stage_last.png")
        first_img.save(first_path, format="PNG")
        last_img.save(last_path, format="PNG")
        return first_path, last_path

    def _snap_frames(value):
        try:
            value = float(value)
        except Exception:
            value = MIN_FRAMES
        k = round((value - 5) / 17)
        frames = 17 * max(0, k) + 5
        return max(MIN_FRAMES, min(MAX_FRAMES, frames))

    def resolve_length(p):
        """Resolve UI length to H3's legal 17*n+5 frame grid.

        In seconds mode, `duration` means FINAL OUTPUT duration. Because optional
        playback retiming happens after generation, generate enough model-time that
        model_seconds / playback_speed ~= requested final seconds. This makes the
        duration field actually honor what the user typed.

        In frames mode, `frames` is an explicit MODEL frame request.
        """
        mode = (p.get("length_mode") or "seconds").lower()
        speed = max(0.05, min(8.0, float(p.get("playback_speed") or 1.0)))
        if mode == "frames":
            requested_frames = float(p.get("frames") or 124)
            frames = _snap_frames(requested_frames)
            requested_final_seconds = (frames / MODEL_FPS) / speed
        else:
            requested_final_seconds = max(0.01, float(p.get("duration") or 20.0))
            frames = _snap_frames(requested_final_seconds * speed * MODEL_FPS)
        model_seconds = frames / MODEL_FPS
        return frames, model_seconds, requested_final_seconds

    def _atempo_chain(speed):
        # ffmpeg atempo supports 0.5..2.0 per stage; chain stages outside that range.
        x = float(speed)
        parts = []
        while x > 2.0 + 1e-9:
            parts.append(2.0); x /= 2.0
        while x < 0.5 - 1e-9:
            parts.append(0.5); x /= 0.5
        parts.append(x)
        return ",".join(f"atempo={v:.8g}" for v in parts)

    def _probe_media_duration(path):
        ffprobe = shutil.which("ffprobe")
        if not ffprobe or not os.path.exists(path):
            return None
        try:
            r = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", path],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30
            )
            if r.returncode == 0:
                return float((r.stdout or "").strip())
        except Exception:
            pass
        return None

    def _normalize_projection_delivery_mode(value):
        mode = str(value or PROJECTION_DELIVERY_DEFAULT).strip().lower()
        return mode if mode in PROJECTION_DELIVERY_MODES else PROJECTION_DELIVERY_DEFAULT

    def _projection_delivery_target(mode):
        mode = _normalize_projection_delivery_mode(mode)
        return PROJECTION_DELIVERY_TARGETS.get(mode)

    def _package_projection_delivery_video(src, dest, *, projection_kind="", delivery_mode="4k"):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required for 2K/4K projection delivery packaging")
        target = _projection_delivery_target(delivery_mode)
        if not target:
            if os.path.abspath(src) != os.path.abspath(dest):
                os.replace(src, dest)
            return
        tw, th = target
        # Preserve the rendered view, upscale with Lanczos, then pad to an exact
        # 2:1 headset-friendly container instead of cropping away panorama width.
        vf = (
            f"scale={tw}:{th}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
        )
        tmp = dest + ".tmp.mp4"
        for pth in (tmp, dest):
            try:
                if pth != src:
                    os.remove(pth)
            except FileNotFoundError:
                pass
        cmd = [
            ffmpeg, "-y", "-i", src,
            "-vf", vf,
            "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", tmp,
        ]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0 or not os.path.exists(tmp):
            raise RuntimeError(
                f"{projection_kind or 'projection'} {delivery_mode.upper()} packaging failed: " +
                (r.stderr[-900:] if r.stderr else "ffmpeg failed")
            )
        os.replace(tmp, dest)

    def _retime_video(src, dest, speed):
        speed = float(speed)
        if abs(speed - 1.0) < 1e-6:
            os.replace(src, dest)
            return True, ""
        if speed <= 0:
            raise ValueError("playback speed must be greater than 0")
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required to normalize H3 model-time to the requested clip duration")
        filt = f"[0:v]setpts=PTS/{speed:.10g}[v];[0:a]{_atempo_chain(speed)}[a]"
        cmd = [ffmpeg, "-y", "-i", src, "-filter_complex", filt,
               "-map", "[v]", "-map", "[a]", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-movflags", "+faststart", dest]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            if os.path.exists(dest):
                os.remove(dest)
            raise RuntimeError(
                "ffmpeg H3 duration/motion retime failed; refusing to silently keep a wrong-speed MP4. "
                + (r.stderr[-700:] if r.stderr else "")
            )
        try: os.remove(src)
        except OSError: pass
        return True, ""

    # ── 5. Generate ────────────────────────────────────────────────────────────
    OUT = os.path.abspath(os.path.expanduser(os.environ.get("H3_OUTPUT_DIR") or "/content/h3_out"))
    os.makedirs(OUT, exist_ok=True)
    OUTPUT_STORAGE = (os.environ.get("H3_OUTPUT_STORAGE") or "local").strip().lower()
    OUTPUT_PERSISTENT = (os.environ.get("H3_OUTPUT_PERSISTENT") or "0").strip().lower() in {"1","true","yes","on"}
    OUTPUT_LABEL = (os.environ.get("H3_OUTPUT_LABEL") or ("persistent storage" if OUTPUT_PERSISTENT else "temporary local runtime")).strip()
    if OUTPUT_PERSISTENT:
        log(f"  ✓ output storage -> {OUTPUT_LABEL}")
    else:
        log(f"  ⚠ output storage -> {OUTPUT_LABEL} · files can be wiped when this runtime ends")
    JOBS = {}
    STAGE_LOCK = threading.Lock()
    STAGE_STATE = {
        "first_frame_path": None,
        "last_frame_path": None,
        "video_file": None,
        "job": None,
        "updated": 0.0,
    }
    TIMELINE_LOCK = threading.Lock()
    PROJECTS_DIR = os.path.join(OUT, "timeline_projects")
    os.makedirs(PROJECTS_DIR, exist_ok=True)
    HISTORY_LOCK = threading.Lock()
    HISTORY_FILE = os.path.join(OUT, "generation_history.json")
    HISTORY_STATE = []
    HISTORY_DROP_LOCK = threading.Lock()
    HISTORY_DROP_SEEN = deque(maxlen=512)
    try:
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, "r", encoding="utf-8") as _hf:
                _rows = json.load(_hf)
            if isinstance(_rows, list):
                HISTORY_STATE = _rows[-300:]
    except Exception as _e:
        log(f"  ⚠ history restore skipped: {_e}")

    def _save_history_unlocked():
        try:
            with open(HISTORY_FILE, "w", encoding="utf-8") as fh:
                json.dump(HISTORY_STATE[-300:], fh, indent=2)
        except Exception as e:
            log(f"  ⚠ history save failed: {e}")

    def _public_history():
        with HISTORY_LOCK:
            rows = list(HISTORY_STATE)
        out_rows = []
        for h in reversed(rows):
            out_rows.append({
                "history_id": h.get("history_id"),
                "job": h.get("job"),
                "file": h.get("file"),
                "duration": h.get("duration"),
                "frames": h.get("frames"),
                "width": h.get("width"),
                "height": h.get("height"),
                "seed": h.get("seed"),
                "prompt": h.get("prompt", ""),
                "last_frame_file": h.get("last_frame_file"),
                "first_frame_file": h.get("first_frame_file"),
                "created": h.get("created"),
                "status": h.get("status", "done"),
            })
        return out_rows

    def _safe_timeline_name(name, fallback):
        txt = re.sub(r"[^A-Za-z0-9._ -]+", "", str(name or "")).strip()
        return (txt[:80] or fallback)

    def _new_sequence(name=None):
        sid = uuid.uuid4().hex[:10]
        now = time.time()
        return {
            "id": sid,
            "name": _safe_timeline_name(name, f"Sequence {sid[:4]}"),
            "segments": [],
            "master_file": None,
            "director_state": {},
            "created": now,
            "updated": now,
        }

    def _blank_timeline_state(project_name="Current Project"):
        first = _new_sequence("Sequence 1")
        now = time.time()
        return {
            "project_id": uuid.uuid4().hex[:12],
            "project_name": _safe_timeline_name(project_name, "Current Project"),
            "project_file": None,
            "sequences": [first],
            "active_sequence_id": first["id"],
            "updated": now,
        }

    TIMELINE_STATE = _blank_timeline_state()

    # ── Runtime output storage switcher ─────────────────────────────────────────
    # Storage is a user-facing Studio preference, not a notebook-console question.
    # The browser can switch between temporary /content and persistent Google Drive.
    OUTPUT_STORAGE_LOCK = threading.Lock()

    def _existing_drive_root():
        for root in ("/content/drive/MyDrive", "/content/drive/My Drive"):
            if os.path.isdir(root):
                return root
        return None

    def _ensure_drive_root_from_ui():
        root = _existing_drive_root()
        if root:
            return root

        # Blackwell UI runs in a child interpreter. Ask the parent Colab kernel to
        # perform Drive authorization so the choice genuinely lives in the web UI.
        if os.environ.get("H3_CU130_CHILD") == "1":
            rid = uuid.uuid4().hex
            req_path = H3_DRIVE_BRIDGE_REQUEST
            resp_path = H3_DRIVE_BRIDGE_RESPONSE
            try:
                try:
                    os.remove(resp_path)
                except FileNotFoundError:
                    pass
                tmp = req_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump({"id": rid, "ts": time.time()}, fh)
                os.replace(tmp, req_path)
                deadline = time.time() + 240.0
                while time.time() < deadline:
                    if os.path.exists(resp_path):
                        try:
                            data = json.load(open(resp_path, "r", encoding="utf-8"))
                        except Exception:
                            data = {}
                        if str(data.get("id") or "") == rid:
                            try:
                                os.remove(resp_path)
                            except Exception:
                                pass
                            if not data.get("ok"):
                                raise RuntimeError(data.get("error") or "Google Drive authorization failed in the Colab parent kernel.")
                            root = _existing_drive_root()
                            if root:
                                return root
                            raise RuntimeError("Drive authorization succeeded, but MyDrive is not visible to the Studio process.")
                    time.sleep(0.35)
                raise RuntimeError("Timed out waiting for Google Drive authorization in the Colab notebook.")
            except Exception as exc:
                raise RuntimeError(
                    "Google Drive could not be enabled from the Studio UI. "
                    "Complete any Colab Drive authorization prompt and try again. "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

        # A100/T4 execute the Studio in the notebook process itself, so mount directly.
        try:
            from google.colab import drive as _gdrive
            _gdrive.mount("/content/drive", force_remount=False)
        except Exception as exc:
            raise RuntimeError(
                "Google Drive could not be mounted from the Studio UI. "
                "Allow the Colab Drive authorization prompt and try again. "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        root = _existing_drive_root()
        if not root:
            raise RuntimeError("Google Drive mount completed, but MyDrive could not be located.")
        return root

    def _copy_output_tree(src, dst):
        src = os.path.abspath(src); dst = os.path.abspath(dst)
        if src == dst or not os.path.isdir(src):
            return 0, 0
        copied_files = 0; copied_bytes = 0
        for base, dirs, files in os.walk(src):
            rel = os.path.relpath(base, src)
            target_base = dst if rel == "." else os.path.join(dst, rel)
            os.makedirs(target_base, exist_ok=True)
            for name in files:
                sp = os.path.join(base, name); dp = os.path.join(target_base, name)
                try:
                    size = os.path.getsize(sp)
                    if os.path.exists(dp) and os.path.getsize(dp) == size:
                        continue
                    shutil.copy2(sp, dp)
                    copied_files += 1; copied_bytes += size
                except Exception as exc:
                    raise RuntimeError(f"Could not migrate output file {name}: {exc}") from exc
        return copied_files, copied_bytes

    def _remap_output_path(value, old_root, new_root):
        if not value or not isinstance(value, str):
            return value
        try:
            av = os.path.abspath(value); old = os.path.abspath(old_root)
            if av == old or av.startswith(old + os.sep):
                return os.path.join(new_root, os.path.relpath(av, old))
        except Exception:
            pass
        return value

    def _remap_live_output_state(old_root, new_root):
        with STAGE_LOCK:
            for k in ("first_frame_path", "last_frame_path"):
                STAGE_STATE[k] = _remap_output_path(STAGE_STATE.get(k), old_root, new_root)
        with TIMELINE_LOCK:
            for seq in (TIMELINE_STATE.get("sequences") or []):
                for seg in (seq.get("segments") or []):
                    for k in ("first_frame_path", "last_frame_path"):
                        seg[k] = _remap_output_path(seg.get(k), old_root, new_root)
                pending = seq.get("director_pending") or {}
                for k in ("start_frame_path", "target_frame_path"):
                    if k in pending:
                        pending[k] = _remap_output_path(pending.get(k), old_root, new_root)
        with HISTORY_LOCK:
            for row in HISTORY_STATE:
                for k in ("first_frame_path", "last_frame_path"):
                    if k in row:
                        row[k] = _remap_output_path(row.get(k), old_root, new_root)

    def _output_storage_state():
        return {
            "output_storage": OUTPUT_STORAGE,
            "output_persistent": bool(OUTPUT_PERSISTENT),
            "output_label": OUTPUT_LABEL,
            "drive_mounted": bool(_existing_drive_root()),
            "output_dir_name": ("Google Drive" if OUTPUT_PERSISTENT else "/content/h3_out"),
        }

    def _switch_output_storage(mode, migrate=True):
        global OUT, OUTPUT_STORAGE, OUTPUT_PERSISTENT, OUTPUT_LABEL, PROJECTS_DIR, HISTORY_FILE
        mode = str(mode or "").strip().lower()
        if mode not in {"local", "drive"}:
            raise ValueError("Output storage must be 'local' or 'drive'.")

        busy = any((j or {}).get("status") in {"queued", "running"} for j in JOBS.values())
        if busy:
            raise RuntimeError("Wait for the generation queue to finish before changing output storage.")

        if mode == "drive":
            drive_root = _ensure_drive_root_from_ui()
            target = os.path.join(drive_root, "MissingLink", "MiniMax_H3_Studio", "outputs")
            label = "Google Drive · MyDrive/MissingLink/MiniMax_H3_Studio/outputs"
            persistent = True
        else:
            target = "/content/h3_out"
            label = "temporary local runtime · /content/h3_out"
            persistent = False

        target = os.path.abspath(os.path.expanduser(target))
        os.makedirs(target, exist_ok=True)
        old = OUT
        copied_files = copied_bytes = 0
        if migrate and os.path.abspath(old) != target:
            copied_files, copied_bytes = _copy_output_tree(old, target)

        with OUTPUT_STORAGE_LOCK:
            OUT = target
            OUTPUT_STORAGE = mode
            OUTPUT_PERSISTENT = persistent
            OUTPUT_LABEL = label
            PROJECTS_DIR = os.path.join(OUT, "timeline_projects")
            HISTORY_FILE = os.path.join(OUT, "generation_history.json")
            os.makedirs(PROJECTS_DIR, exist_ok=True)
            os.environ["H3_OUTPUT_STORAGE"] = mode
            os.environ["H3_OUTPUT_PERSISTENT"] = "1" if persistent else "0"
            os.environ["H3_OUTPUT_DIR"] = OUT
            os.environ["H3_OUTPUT_LABEL"] = OUTPUT_LABEL
            if os.path.abspath(old) != OUT:
                _remap_live_output_state(old, OUT)
                with HISTORY_LOCK:
                    _save_history_unlocked()
                with TIMELINE_LOCK:
                    try:
                        _autosave_timeline_unlocked("storage_switch")
                    except Exception:
                        pass

        log(f"  ✓ output storage switched -> {OUTPUT_LABEL}")
        return {**_output_storage_state(), "migrated_files": copied_files, "migrated_bytes": copied_bytes}


    def _segment_source_shape(seg):
        """Return immutable source frame count/duration and normalize non-destructive trim fields."""
        try:
            source_frames = int(seg.get("source_frames") or seg.get("frames") or 1)
        except Exception:
            source_frames = 1
        source_frames = max(1, source_frames)

        try:
            source_duration = float(seg.get("source_duration") or 0.0)
        except Exception:
            source_duration = 0.0
        if source_duration <= 0:
            src = os.path.join(OUT, str(seg.get("file") or ""))
            source_duration = float(_probe_media_duration(src) or seg.get("duration") or (source_frames / MODEL_FPS))
        source_duration = max(0.001, source_duration)

        try:
            start = int(seg.get("trim_start_frame") if seg.get("trim_start_frame") is not None else 0)
        except Exception:
            start = 0
        try:
            end = int(seg.get("trim_end_frame") if seg.get("trim_end_frame") is not None else source_frames - 1)
        except Exception:
            end = source_frames - 1
        start = max(0, min(source_frames - 1, start))
        end = max(start, min(source_frames - 1, end))

        seg["source_frames"] = source_frames
        seg["source_duration"] = round(source_duration, 6)
        seg["trim_start_frame"] = start
        seg["trim_end_frame"] = end
        seg["frames"] = end - start + 1
        seg["duration"] = round(source_duration * (seg["frames"] / source_frames), 3)
        return source_frames, source_duration, start, end

    def _segment_is_trimmed(seg):
        source_frames, _dur, start, end = _segment_source_shape(seg)
        return start != 0 or end != source_frames - 1

    def _cleanup_segment_trim_artifacts(segment_id, keep=None):
        keep_abs = {os.path.abspath(x) for x in (keep or []) if x}
        prefix = f"timeline_trim_{re.sub(r'[^A-Za-z0-9_-]+', '_', str(segment_id or 'clip'))}_"
        try:
            for name in os.listdir(OUT):
                if not name.startswith(prefix):
                    continue
                path = os.path.abspath(os.path.join(OUT, name))
                if path in keep_abs:
                    continue
                try:
                    os.remove(path)
                except Exception:
                    pass
        except Exception:
            pass

    def _extract_timeline_frame(seg, frame_index, role):
        source_frames, _source_duration, _start, _end = _segment_source_shape(seg)
        frame_index = max(0, min(source_frames - 1, int(frame_index)))
        if frame_index == 0 and seg.get("first_frame_path") and os.path.exists(seg.get("first_frame_path")):
            return seg.get("first_frame_path")
        if frame_index == source_frames - 1 and seg.get("last_frame_path") and os.path.exists(seg.get("last_frame_path")):
            return seg.get("last_frame_path")

        ffmpeg = shutil.which("ffmpeg")
        src = os.path.join(OUT, str(seg.get("file") or ""))
        if not ffmpeg or not os.path.exists(src):
            return None
        sid = re.sub(r"[^A-Za-z0-9_-]+", "_", str(seg.get("segment_id") or seg.get("job") or "clip"))
        dest = os.path.join(OUT, f"timeline_trim_{sid}_{role}_{frame_index}.png")
        if os.path.exists(dest) and os.path.getsize(dest) > 128:
            return dest
        tmp = dest + ".tmp.png"
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass
        vf = f"select=eq(n\\,{frame_index})"
        cmd = [ffmpeg, "-y", "-i", src, "-vf", vf, "-frames:v", "1", "-vsync", "0", tmp]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0 or not os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
            return None
        os.replace(tmp, dest)
        return dest

    def _effective_segment_frame_paths(seg):
        source_frames, _source_duration, start, end = _segment_source_shape(seg)
        if start == 0:
            first_path = seg.get("first_frame_path")
        else:
            first_path = seg.get("trim_first_frame_path")
            if not first_path or not os.path.exists(first_path):
                first_path = _extract_timeline_frame(seg, start, "first")
                if first_path:
                    seg["trim_first_frame_path"] = first_path
                    seg["trim_first_frame_file"] = os.path.basename(first_path)
        if end == source_frames - 1:
            last_path = seg.get("last_frame_path")
        else:
            last_path = seg.get("trim_last_frame_path")
            if not last_path or not os.path.exists(last_path):
                last_path = _extract_timeline_frame(seg, end, "last")
                if last_path:
                    seg["trim_last_frame_path"] = last_path
                    seg["trim_last_frame_file"] = os.path.basename(last_path)
        return first_path, last_path

    def _media_has_audio(path):
        ffprobe = shutil.which("ffprobe")
        if not ffprobe or not os.path.exists(path):
            return True
        try:
            r = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index",
                 "-of", "csv=p=0", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, timeout=20,
            )
            return r.returncode == 0 and bool((r.stdout or "").strip())
        except Exception:
            return True

    def _timeline_segment_media_path(seg):
        """Materialize a non-destructive in/out-frame trim and return the MP4 used by the timeline."""
        source_frames, source_duration, start, end = _segment_source_shape(seg)
        src = os.path.join(OUT, str(seg.get("file") or ""))
        if not os.path.exists(src):
            raise RuntimeError(f"Timeline source clip is missing: {seg.get('file') or '(unknown)'}")
        if start == 0 and end == source_frames - 1:
            seg.pop("trim_file", None)
            seg.pop("trim_first_frame_path", None); seg.pop("trim_first_frame_file", None)
            seg.pop("trim_last_frame_path", None); seg.pop("trim_last_frame_file", None)
            return src

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required to trim timeline clips")
        sid = re.sub(r"[^A-Za-z0-9_-]+", "_", str(seg.get("segment_id") or seg.get("job") or "clip"))
        dest = os.path.join(OUT, f"timeline_trim_{sid}_{start}_{end}.mp4")
        if not (os.path.exists(dest) and os.path.getsize(dest) > 1024):
            tmp = dest + ".tmp.mp4"
            for pth in (tmp,):
                try:
                    os.remove(pth)
                except FileNotFoundError:
                    pass
            # Frame indexes are exact for video. Audio boundaries use the corresponding
            # frame timestamps so A/V stays aligned after the cut.
            sec_per_frame = source_duration / max(1, source_frames)
            start_sec = start * sec_per_frame
            end_sec = (end + 1) * sec_per_frame
            vf = f"[0:v]trim=start_frame={start}:end_frame={end + 1},setpts=PTS-STARTPTS[v]"
            if _media_has_audio(src):
                af = f"[0:a]atrim=start={start_sec:.9f}:end={end_sec:.9f},asetpts=PTS-STARTPTS[a]"
                cmd = [ffmpeg, "-y", "-i", src, "-filter_complex", vf + ";" + af,
                       "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast",
                       "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                       "-movflags", "+faststart", tmp]
            else:
                cmd = [ffmpeg, "-y", "-i", src, "-filter_complex", vf,
                       "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast",
                       "-crf", "18", "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", tmp]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if r.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) <= 1024:
                try:
                    os.remove(tmp)
                except Exception:
                    pass
                raise RuntimeError("Timeline clip trim failed: " + (r.stderr[-700:] if r.stderr else "ffmpeg failed"))
            os.replace(tmp, dest)
        seg["trim_file"] = os.path.basename(dest)
        actual = _probe_media_duration(dest)
        if actual and actual > 0:
            seg["duration"] = round(float(actual), 3)
        _effective_segment_frame_paths(seg)
        _cleanup_segment_trim_artifacts(seg.get("segment_id") or seg.get("job"), keep=[dest, seg.get("trim_first_frame_path"), seg.get("trim_last_frame_path")])
        return dest

    def _sequence_duration(seq):
        total = 0.0
        for seg in _continuity_effective_segments(seq.get("segments") or []):
            _segment_source_shape(seg)
            total += float(seg.get("duration") or 0)
        return round(total, 3)

    def _public_segment(seg, idx, seq_id=None):
        source_frames, source_duration, start, end = _segment_source_shape(seg)
        first_path, last_path = _effective_segment_frame_paths(seg)
        trimmed = (start != 0 or end != source_frames - 1)
        timeline_file = seg.get("trim_file") if trimmed and seg.get("trim_file") else seg.get("file")
        return {
            "index": idx,
            "sequence_id": seq_id,
            "segment_id": seg.get("segment_id") or seg.get("job"),
            "job": seg.get("job"),
            "file": seg.get("file"),
            "timeline_file": timeline_file,
            "duration": seg.get("duration"),
            "frames": seg.get("frames"),
            "source_duration": source_duration,
            "source_frames": source_frames,
            "trim_start_frame": start,
            "trim_end_frame": end,
            "trimmed": trimmed,
            "width": seg.get("width"),
            "height": seg.get("height"),
            "seed": seg.get("seed"),
            "prompt": seg.get("prompt", ""),
            "last_frame_file": (os.path.basename(last_path) if last_path else seg.get("last_frame_file")),
            "first_frame_file": (os.path.basename(first_path) if first_path else seg.get("first_frame_file")),
            "continuation_mode": seg.get("continuation_mode", "frame"),
            "latent_available": bool(seg.get("latent_file") and os.path.isfile(os.path.join(OUT, seg["latent_file"]))),
            "continued": bool(seg.get("continued")),
            "continued_from_job": seg.get("continued_from_job"),
        }

    def _sync_stage_from_sequence(seq):
        segs = list((seq or {}).get("segments") or [])
        last = segs[-1] if segs else None
        first_path = last_path = None
        if last:
            first_path, last_path = _effective_segment_frame_paths(last)
        with STAGE_LOCK:
            if last and last_path and os.path.exists(last_path):
                STAGE_STATE["first_frame_path"] = first_path
                STAGE_STATE["last_frame_path"] = last_path
                STAGE_STATE["video_file"] = last.get("trim_file") or last.get("file")
                STAGE_STATE["job"] = last.get("job")
                STAGE_STATE["updated"] = time.time()
            else:
                STAGE_STATE["first_frame_path"] = None
                STAGE_STATE["last_frame_path"] = None
                STAGE_STATE["video_file"] = None
                STAGE_STATE["job"] = None
                STAGE_STATE["updated"] = time.time()

    def _active_sequence_unlocked(create=False):
        seqs = TIMELINE_STATE.get("sequences") or []
        active_id = TIMELINE_STATE.get("active_sequence_id")
        for seq in seqs:
            if seq.get("id") == active_id:
                return seq
        if seqs:
            TIMELINE_STATE["active_sequence_id"] = seqs[0]["id"]
            return seqs[0]
        if create:
            seq = _new_sequence("Sequence 1")
            TIMELINE_STATE["sequences"] = [seq]
            TIMELINE_STATE["active_sequence_id"] = seq["id"]
            TIMELINE_STATE["updated"] = time.time()
            return seq
        return None

    def _find_sequence_unlocked(seq_id):
        for seq in (TIMELINE_STATE.get("sequences") or []):
            if seq.get("id") == seq_id:
                return seq
        return None

    def _timeline_snapshot_unlocked():
        state = {
            "project_id": TIMELINE_STATE.get("project_id") or uuid.uuid4().hex[:12],
            "project_name": TIMELINE_STATE.get("project_name") or "Current Project",
            "project_file": TIMELINE_STATE.get("project_file"),
            "active_sequence_id": TIMELINE_STATE.get("active_sequence_id"),
            "updated": TIMELINE_STATE.get("updated", time.time()),
            "sequences": [],
        }
        for seq in (TIMELINE_STATE.get("sequences") or []):
            seq_copy = {
                "id": seq.get("id") or uuid.uuid4().hex[:10],
                "name": seq.get("name") or "Sequence",
                "master_file": seq.get("master_file"),
                "director_state": dict(seq.get("director_state") or {}),
                "director_pending": dict(seq.get("director_pending") or {}),
                "created": seq.get("created", time.time()),
                "updated": seq.get("updated", time.time()),
                "segments": [],
            }
            for seg in (seq.get("segments") or []):
                seg_copy = dict(seg)
                seq_copy["segments"].append(seg_copy)
            state["sequences"].append(seq_copy)
        if not state["sequences"]:
            seq = _new_sequence("Sequence 1")
            state["sequences"] = [seq]
            state["active_sequence_id"] = seq["id"]
        return state

    def _project_json_path_unlocked():
        pid = TIMELINE_STATE.get("project_id") or uuid.uuid4().hex[:12]
        pname = _safe_timeline_name(TIMELINE_STATE.get("project_name"), "Current Project").replace(" ", "_")
        return os.path.join(PROJECTS_DIR, f"{pid}_{pname}.json")

    def _autosave_timeline_unlocked(reason="autosave"):
        path = _project_json_path_unlocked()
        old_name = TIMELINE_STATE.get("project_file")
        snapshot = _timeline_snapshot_unlocked()
        snapshot["save_reason"] = reason
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(snapshot, fh, indent=2)
        new_name = os.path.basename(path)
        TIMELINE_STATE["project_file"] = new_name

        # If the same project was renamed, remove the old filename so it does not
        # appear as a duplicate saved project.
        if old_name and old_name != new_name:
            old_path = os.path.join(PROJECTS_DIR, os.path.basename(old_name))
            if os.path.abspath(old_path) != os.path.abspath(path):
                try:
                    if os.path.exists(old_path):
                        os.remove(old_path)
                except Exception:
                    pass
        return path

    def _list_saved_projects():
        # Only show actual projects. Older V45-V53 builds wrote an empty
        # "Current Project" JSON on every startup, which created phantom duplicates.
        # Empty projects are shown only when the user explicitly pressed SAVE.
        candidates = []
        for name in sorted(os.listdir(PROJECTS_DIR), reverse=True):
            if not name.endswith(".json"):
                continue
            path = os.path.join(PROJECTS_DIR, name)
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                seqs = list(payload.get("sequences") or [])
                clip_count = sum(len(s.get("segments") or []) for s in seqs)
                total_dur = round(sum(float(seg.get("duration") or 0) for s in seqs for seg in (s.get("segments") or [])), 3)
                save_reason = str(payload.get("save_reason") or "")
                if clip_count == 0 and save_reason != "manual_save":
                    continue
                candidates.append({
                    "project_id": payload.get("project_id") or name,
                    "project_name": payload.get("project_name") or name,
                    "project_file": name,
                    "sequence_count": len(seqs),
                    "clip_count": clip_count,
                    "total_duration": total_dur,
                    "updated": payload.get("updated") or os.path.getmtime(path),
                    "save_reason": save_reason,
                })
            except Exception:
                continue

        # One row per logical project id; keep the newest file if an older build
        # left multiple filenames for the same project.
        candidates.sort(key=lambda r: r.get("updated") or 0, reverse=True)
        seen = set()
        rows = []
        for row in candidates:
            pid = row.get("project_id")
            if pid in seen:
                continue
            seen.add(pid)
            rows.append(row)
        return rows

    def _restore_timeline_from_payload_unlocked(payload):
        restored = _blank_timeline_state(payload.get("project_name") or "Loaded Project")
        restored["project_id"] = payload.get("project_id") or restored["project_id"]
        restored["project_name"] = _safe_timeline_name(payload.get("project_name"), "Loaded Project")
        restored["project_file"] = payload.get("project_file")
        restored["updated"] = time.time()
        restored["sequences"] = []
        for raw_seq in (payload.get("sequences") or []):
            seq = _new_sequence(raw_seq.get("name") or f"Sequence {len(restored['sequences']) + 1}")
            seq["id"] = raw_seq.get("id") or seq["id"]
            seq["master_file"] = raw_seq.get("master_file")
            seq["director_state"] = dict(raw_seq.get("director_state") or {})
            seq["director_pending"] = dict(raw_seq.get("director_pending") or {})
            _pending = seq["director_pending"]
            if _pending and (not _pending.get("target_frame_path") or not os.path.exists(str(_pending.get("target_frame_path")))):
                seq["director_pending"] = {}
            seq["created"] = raw_seq.get("created", time.time())
            seq["updated"] = raw_seq.get("updated", time.time())
            seq["segments"] = []
            for raw_seg in (raw_seq.get("segments") or []):
                seg = dict(raw_seg)
                seg.setdefault("segment_id", uuid.uuid4().hex[:12])
                if not seg.get("first_frame_path") and seg.get("first_frame_file"):
                    seg["first_frame_path"] = os.path.join(OUT, seg["first_frame_file"])
                if not seg.get("last_frame_path") and seg.get("last_frame_file"):
                    seg["last_frame_path"] = os.path.join(OUT, seg["last_frame_file"])
                _segment_source_shape(seg)
                seq["segments"].append(seg)
            restored["sequences"].append(seq)
        if not restored["sequences"]:
            restored["sequences"] = [_new_sequence("Sequence 1")]
        wanted = payload.get("active_sequence_id")
        active = None
        for seq in restored["sequences"]:
            if seq.get("id") == wanted:
                active = seq
                break
        if active is None:
            active = restored["sequences"][0]
        restored["active_sequence_id"] = active["id"]
        TIMELINE_STATE.clear()
        TIMELINE_STATE.update(restored)
        _autosave_timeline_unlocked("load")
        return active

    def _timeline_public_state():
        with TIMELINE_LOCK:
            active = _active_sequence_unlocked(create=True)
            seqs = list(TIMELINE_STATE.get("sequences") or [])
            seq_public = []
            total_clips = 0
            total_duration = 0.0
            for seq in seqs:
                segs = list(seq.get("segments") or [])
                dur = _sequence_duration(seq)
                total_clips += len(segs)
                total_duration += dur
                seq_public.append({
                    "id": seq.get("id"),
                    "name": seq.get("name") or "Sequence",
                    "clip_count": len(segs),
                    "total_duration": dur,
                    "master_file": seq.get("master_file"),
                    "created": seq.get("created"),
                    "updated": seq.get("updated"),
                    "active": bool(active and seq.get("id") == active.get("id")),
                })
            active_segs = list((active or {}).get("segments") or [])
            active_public = [_public_segment(seg, i, (active or {}).get("id")) for i, seg in enumerate(_continuity_effective_segments(active_segs))]
            active_duration = _sequence_duration(active or {"segments": []})
            return {
                "project_id": TIMELINE_STATE.get("project_id"),
                "project_name": TIMELINE_STATE.get("project_name") or "Current Project",
                "project_file": TIMELINE_STATE.get("project_file"),
                "updated": TIMELINE_STATE.get("updated", 0.0),
                "active_sequence_id": (active or {}).get("id"),
                "active_sequence": {
                    "id": (active or {}).get("id"),
                    "name": (active or {}).get("name") or "Sequence",
                    "clip_count": len(active_segs),
                    "total_duration": active_duration,
                    "master_file": (active or {}).get("master_file"),
                },
                "sequences": seq_public,
                "segments": active_public,
                "master_file": (active or {}).get("master_file"),
                "total_duration": active_duration,
                "project_total_duration": round(total_duration, 3),
                "project_clip_count": total_clips,
                "saved_projects": _list_saved_projects(),
            }

    # Do NOT create a saved project merely by opening the UI.
    # The working project stays in memory until it has a clip or the user presses SAVE.

    def _concat_mp4_timeline(files, dest):
        """Concatenate final A/V MP4 segments. Copy first; re-encode only if needed."""
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return False, "ffmpeg not found; timeline master was not stitched"
        files = [os.path.abspath(f) for f in files if f and os.path.exists(f)]
        if not files:
            return False, "timeline has no existing segment files"
        if len(files) == 1:
            return True, "single-segment timeline"

        list_path = dest + ".concat.txt"
        with open(list_path, "w", encoding="utf-8") as fh:
            for f in files:
                fh.write("file '" + f.replace("'", "'\''") + "'\n")

        tmp = dest + ".tmp.mp4"
        for pth in (dest, tmp):
            try:
                os.remove(pth)
            except FileNotFoundError:
                pass

        # All generated segments normally share the same H.264/AAC stream shape,
        # so packet-level concat is nearly instant and does not degrade quality.
        copy_cmd = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", list_path,
                    "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
                    "-fflags", "+genpts", "-movflags", "+faststart", tmp]
        r = subprocess.run(copy_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 1024:
            os.replace(tmp, dest)
            try: os.remove(list_path)
            except Exception: pass
            return True, "stream-copy concat"

        # Fallback keeps audio and video together and normalizes timestamps. This
        # should rarely run because continuation forces the same canvas size.
        try:
            if os.path.exists(tmp): os.remove(tmp)
        except Exception:
            pass
        enc_cmd = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", list_path,
                   "-map", "0:v:0", "-map", "0:a:0",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                   "-fflags", "+genpts", "-movflags", "+faststart", tmp]
        r2 = subprocess.run(enc_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try: os.remove(list_path)
        except Exception: pass
        if r2.returncode != 0 or not os.path.exists(tmp):
            return False, "timeline stitch failed: " + (r2.stderr[-700:] if r2.stderr else r.stderr[-700:])
        os.replace(tmp, dest)
        return True, "re-encoded concat fallback"

    def _restitch_sequence(seq_id, reason="edit"):
        with TIMELINE_LOCK:
            seq = _find_sequence_unlocked(seq_id)
            if not seq:
                return False, None, "sequence not found"
            segs = list(seq.get("segments") or [])
        try:
            paths = [_timeline_segment_media_path(seg) for seg in _continuity_effective_segments(segs)]
        except Exception as exc:
            return False, None, str(exc)
        if not segs:
            master_file = None
            ok, note = True, "empty sequence"
        elif len(segs) == 1:
            master_file = os.path.basename(paths[0])
            ok, note = True, ("single trimmed segment" if _segment_is_trimmed(segs[0]) else "single-segment sequence")
        else:
            master_file = f"timeline_{uuid.uuid4().hex[:10]}.mp4"
            ok, note = _concat_mp4_timeline(paths, os.path.join(OUT, master_file))
            if not ok:
                master_file = os.path.basename(paths[-1])
        with TIMELINE_LOCK:
            seq = _find_sequence_unlocked(seq_id)
            if seq:
                seq["master_file"] = master_file
                seq["updated"] = time.time()
                TIMELINE_STATE["updated"] = time.time()
                _autosave_timeline_unlocked(reason)
                active = (TIMELINE_STATE.get("active_sequence_id") == seq_id)
            else:
                active = False
        if active:
            _sync_stage_from_sequence(seq)
        return ok, master_file, note

    # Real queued execution: UI can submit many jobs while one GPU job is running.
    QUEUE_LOCK = threading.Lock()
    QUEUE_CV = threading.Condition(QUEUE_LOCK)
    JOB_QUEUE = deque()
    QUEUE_ACTIVE_JOB = None

    def _queue_public_state():
        with QUEUE_LOCK:
            pending = list(JOB_QUEUE)
            active = QUEUE_ACTIVE_JOB
        rows = []
        if active and active in JOBS:
            now = time.time()
            j = JOBS.get(active, {})
            stage = j.get("stage") or PROG.get("stage", "running")
            cur = j.get("cur", PROG.get("cur", 0))
            total = j.get("total", PROG.get("total", 0))
            stage_started = float(j.get("stage_started") or j.get("t0") or now)
            last_activity = float(j.get("last_activity") or stage_started)
            with _GPU_LOCK:
                gpu = dict(_GPU_TELEMETRY)
            gpu_util = gpu.get("util")
            gpu_power = gpu.get("power_w")
            gpu_busy = bool(
                gpu.get("ok") and (
                    (gpu_util is not None and float(gpu_util) >= 20.0)
                    or (gpu_power is not None and float(gpu_power) >= 120.0)
                )
            )
            activity_age = max(0.0, now - last_activity)
            # A stage can legitimately have no Comfy progress callbacks (VAE decode,
            # mux/save). Only flag a possible stall when the GPU is also idle.
            possible_stall = bool(
                not gpu_busy
                and activity_age >= 45.0
                and stage not in ("queued", "saving", "retiming exact duration", "stitching timeline", "done")
            )
            expected_steps = max(0, int(j.get("expected_sample_steps") or 0))
            sample_total = int(total or expected_steps or 0) if stage == "sampling" else 0
            if stage == "sampling" and sample_total > 0:
                # Comfy's progress callback advances after a completed step. While the
                # next kernel is executing, present that in-flight step to the user.
                sample_step = min(sample_total, max(1, int(cur or 0) + (1 if int(cur or 0) < sample_total else 0)))
            else:
                sample_step = 0
            sampling_label = str(j.get("sampling_label") or "").strip()
            stage_label = (
                f"{sampling_label} · sampling" if stage == "sampling" and sampling_label
                else stage
            )
            rows.append({
                "id": active, "status": j.get("status", "running"),
                "prompt": j.get("prompt", ""), "duration": j.get("requested_duration"),
                "created": j.get("t0", 0), "stage": stage, "stage_label": stage_label,
                "cur": cur, "total": total,
                "pipeline_pct": round(_pipeline_percent(stage, cur, sample_total or total), 2),
                "elapsed": max(0, int(now - float(j.get("t0") or now))),
                "stage_elapsed": max(0, int(now - stage_started)),
                "sample_step": sample_step,
                "sample_steps": sample_total,
                "sample_eta": (
                    max(0, int((now - stage_started) / max(1.0, float(cur)) * max(0.0, float(sample_total) - float(cur))))
                    if stage == "sampling" and float(cur or 0) > 0 and float(sample_total or 0) > float(cur or 0)
                    else None
                ),
                "activity_age": round(activity_age, 1),
                "gpu_busy": gpu_busy,
                "gpu_util": gpu_util,
                "gpu_power_w": gpu_power,
                "possible_stall": possible_stall,
                "cancel_requested": bool(j.get("cancel_requested")),
                "thumb_file": j.get("thumb_file"),
            })
        for jid in pending:
            j = JOBS.get(jid, {})
            if j.get("status") != "queued":
                continue
            rows.append({
                "id": jid, "status": "queued", "prompt": j.get("prompt", ""),
                "duration": j.get("requested_duration"), "created": j.get("t0", 0),
                "stage": "queued", "cur": 0, "total": 0, "pipeline_pct": 0.0,
                "thumb_file": j.get("thumb_file"),
            })
        queued_n = sum(1 for r in rows if r["status"] == "queued")
        worker_alive = bool(globals().get("QUEUE_WORKER_THREAD") and QUEUE_WORKER_THREAD.is_alive())
        return {
            "active": active,
            "items": rows,
            "queued": queued_n,
            "worker_alive": worker_alive,
            "worker_waiting_anomaly": bool(queued_n and not active and not worker_alive),
        }

    def _resolve_queued_inputs(p):
        action = (p.get("timeline_action") or "new").lower()
        if p.get("continuation_mode") in {"motion", "masked"}:
            needs_parent = action == "continue" or (action == "retry" and p.get("_retry_continued") == "1")
            if needs_parent:
                with TIMELINE_LOCK:
                    seq = _find_sequence_unlocked(p.get("_target_sequence_id"))
                    segments = list((seq or {}).get("segments") or [])
                _continuity_previous(p, segments)
            else:
                p.pop("_continuity_parent", None)
            return p
        target_id = p.get("_target_sequence_id")
        if action == "continue":
            with TIMELINE_LOCK:
                seq = _find_sequence_unlocked(target_id) if target_id else _active_sequence_unlocked(create=True)
                segs = list((seq or {}).get("segments") or [])
            if not seq or not segs:
                raise RuntimeError("The target sequence is empty. A queued CONTINUE needs a completed clip before it.")
            prev = segs[-1]
            stage_path = prev.get("last_frame_path")
            if not stage_path or not os.path.exists(stage_path):
                raise RuntimeError("The previous clip has no continuation frame.")
            p["first_frame"] = stage_path
            p["stage_source_job"] = prev.get("job")
            p["use_stage_last"] = "1"
            p["width"] = str(prev.get("width") or p.get("width"))
            p["height"] = str(prev.get("height") or p.get("height"))
        elif str(p.get("use_stage_last") or "0") == "1" and not p.get("first_frame"):
            with STAGE_LOCK:
                stage_path = STAGE_STATE.get("last_frame_path")
                stage_job = STAGE_STATE.get("job")
            if not stage_path or not os.path.exists(stage_path):
                raise RuntimeError("No stage continuation frame is available.")
            p["first_frame"] = stage_path
            p["stage_source_job"] = stage_job
        return p

    def _enqueue_generation(jid, p):
        with QUEUE_CV:
            JOB_QUEUE.append(jid)
            JOBS[jid]["_params"] = p
            QUEUE_CV.notify()

    def _queue_worker():
        global QUEUE_ACTIVE_JOB
        while True:
            with QUEUE_CV:
                while not JOB_QUEUE:
                    QUEUE_CV.wait()
                jid = JOB_QUEUE.popleft()
                QUEUE_ACTIVE_JOB = jid
            j = JOBS.get(jid)
            if not j or j.get("status") == "cancelled":
                with QUEUE_CV:
                    QUEUE_ACTIVE_JOB = None
                continue
            try:
                p = dict(j.pop("_params", {}) or {})
                if p.get("_continuity_export"):
                    _continuity_export(jid, p)
                else:
                    _resolve_queued_inputs(p)
                    generate(jid, p)
            except JobCancelled as exc:
                if jid in JOBS:
                    JOBS[jid].update(status="cancelled", msg=str(exc))
            except Exception:
                traceback.print_exc()
                if jid in JOBS:
                    JOBS[jid].update(status="error", msg=traceback.format_exc()[-1600:])
                    try:
                        _ml_telemetry_async(
                            "notebook_h3_generation_failed", action="queue_worker_error", target="generation",
                            meta=_ml_generation_meta(p if "p" in locals() else {}, origin="queue_worker", jid=jid),
                        )
                    except Exception:
                        pass
            finally:
                with QUEUE_CV:
                    QUEUE_ACTIVE_JOB = None
                    QUEUE_CV.notify_all()

    # Only one generate may touch the GPU at a time. Without this, every failed or
    # still-running job keeps its models resident and they compete for the card —
    # which looks exactly like a memory leak but is really N pipelines at once.
    GPU_LOCK = threading.Lock()
    CUDA_CONTEXT_POISONED = False

    def generate(jid, p):
        global CUDA_CONTEXT_POISONED
        j = JOBS[jid]
        if CUDA_CONTEXT_POISONED:
            j.update(
                status="error",
                msg="The isolated H3 CUDA context previously reported an illegal memory access. "
                    "Run the V86 cell again to launch a fresh child process before generating."
            )
            return
        if not GPU_LOCK.acquire(blocking=False):
            j.update(status="error",
                     msg="Another generation is still running on the GPU.\n"
                         "Wait for it to finish, or restart the runtime if it is stuck.")
            return
        try:
            # IMPORTANT: use no_grad(), NOT inference_mode(). ComfyUI smart-memory
            # may partially unload/reload ModelPatcher weights while swapping the TE.
            attempt_params = dict(p)
            restarts = 0
            while True:
                try:
                    with torch.no_grad():
                        _generate(jid, attempt_params)
                    break
                except GenerationRestart as restart:
                    restarts += 1
                    if restarts > 2:
                        raise RuntimeError(
                            f"Generation restart limit exceeded after {restart.reason}: {restart.detail}"
                        ) from restart
                    log(
                        f"  ↻ FULL CLEAN GENERATION RESTART · {restart.reason} · "
                        "discarding prior latent/noise/conditioning before rebuilding"
                    )
                    attempt_params = dict(restart.params)
                    j["restart_reason"] = restart.reason
                    j["restart_count"] = restarts
                # Leave the exception handler first. Its traceback holds the failed
                # sampler frame and all of its live tensors until 'restart' is cleared.
                gc.collect()
                try:
                    mm.soft_empty_cache()
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        finally:
            try:
                _st = str(JOBS.get(jid, {}).get("status") or "")
                _event = {
                    "done": "notebook_h3_generation_succeeded",
                    "cancelled": "notebook_h3_generation_cancelled",
                    "error": "notebook_h3_generation_failed",
                }.get(_st)
                if _event:
                    _jr = JOBS.get(jid, {})
                    _ml_telemetry_async(
                        _event, action=_st, target="generation",
                        meta=_ml_generation_meta(
                            p, origin="worker_result", jid=jid,
                            extra={
                                "status": _st,
                                "elapsed_s": _jr.get("secs"),
                                "measured_total_s": _jr.get("measured_total_sec"),
                                "sampling_s": _jr.get("sampling_sec"),
                                "stitch_s": _jr.get("stitch_sec"),
                                "output_duration_s": _jr.get("duration"),
                                "output_frames": _jr.get("frames"),
                                "restart_count": _jr.get("restart_count", 0),
                            },
                        ),
                    )
            except Exception:
                pass
            GPU_LOCK.release()

    def _generate(jid, p):
        global CUDA_CONTEXT_POISONED
        j = JOBS[jid]
        try:
            j.update(status="running")
            _job_wall0 = time.perf_counter()

            # Keep the startup-preloaded DiT resident. Comfy smart memory will swap it
            # out only when the 32B text encoder needs the card for conditioning, then
            # bring the DiT back for sampling. Unloading everything here would defeat
            # the whole point of startup preloading.
            try:
                gc.collect()
                if not FULL_STACK_RESIDENCY:
                    mm.soft_empty_cache()
                    torch.cuda.empty_cache()
            except Exception:
                pass
            f0 = torch.cuda.mem_get_info()[0]/1e9
            log(f"  job {jid} start: {f0:.1f} GB free")
            j["memlog"] = f"VRAM at job start: {f0:.1f} GB free\n"

            continuation = p.get("continuation_mode") in {"motion", "masked"}
            continuity_head = 0
            continuity_meta = {}
            continuity_parent = p.get("_continuity_parent")
            suite = None
            if continuation:
                suite = _continuity_pack("suite")
                if p["continuation_mode"] == "masked":
                    suite._require_masked_av_support()
                else:
                    _continuity_pack("motion")._ensure_layout_ok()
            _set_job_stage(jid, "loading model")
            _check_job_cancel(jid)
            model, clip, vae, avae, lora_info = get_models(
                p["weight_dtype"], p.get("lora"), p.get("lora_strength", 0.0),
                action=p.get("action", "0"),
                action_strength=p.get("action_strength", ACTION_STRENGTH),
                lightning=p.get("lightning", "0"),
                lightning_strength=p.get("lightning_strength", LIGHTNING_STRENGTH),
                medium8=p.get("medium8", "0"), medium8_strength=p.get("medium8_strength", MEDIUM8_STRENGTH),
                taomate=p.get("taomate", "0"), taomate_strength=p.get("taomate_strength", TAOMATE_STRENGTH),
                unet=p.get("unet") or DIT_FILE,
                extra_loras=p.get("extra_loras"))
            j["lora_info"] = lora_info
            _check_job_cancel(jid)

            raw_shift_video = float(p.get("shift_video") or 1.0)
            raw_shift_audio = float(p.get("shift_audio") or 1.0)
            shift_video = raw_shift_video if raw_shift_video > 0.0 else 1.0
            shift_audio = raw_shift_audio if raw_shift_audio > 0.0 else 1.0
            if shift_video != raw_shift_video or shift_audio != raw_shift_audio:
                log(
                    f"  ⚠ invalid zero/negative H3 shift normalized: "
                    f"{raw_shift_video:g}/{raw_shift_audio:g} → {shift_video:g}/{shift_audio:g}; "
                    "1.0 is the unshifted identity schedule"
                )
            p["shift_video"] = str(shift_video)
            p["shift_audio"] = str(shift_audio)
            j["shift_video"] = shift_video
            j["shift_audio"] = shift_audio

            model, = call("MiniMaxH3SigmaShift", model=model,
                          shift_video=shift_video,
                          shift_audio=shift_audio)

            sparse_pct = max(0.0, min(100.0, float(p.get("sparse_percent") or 0.0)))
            if LOWVRAM_T4_PROFILE:
                sparse_pct = 0.0
                p["sparse_percent"] = "0"
            if sparse_pct > 0:
                _set_job_stage(jid, "applying sparse attention")
                model, sparse_budget = _apply_sparse_attention(model, sparse_pct)
                log(f"  sparse attention -> {sparse_pct:.1f}% flat video budget · AUTO backend (checkpoint-safe)")
            else:
                sparse_budget = 0.0
                log("  sparse attention -> OFF / dense")
            j["sparse_percent"] = round(sparse_pct, 3)
            j["sparse_backend_policy"] = "auto" if sparse_pct > 0 else "dense"
            j["sparse_percent_effective"] = round(sparse_pct, 3)
            j["sparse_backend_policy_effective"] = j["sparse_backend_policy"]

            _set_job_stage(jid, "conditioning")
            n_frames, actual_sec, requested_sec = resolve_length(p)
            if continuation:
                context = (39 if p["continuation_mode"] == "masked" else int(p["continuation_context"])) if continuity_parent else 0
                n_frames = _snap_frames(float(p["duration"]) * MODEL_FPS + context)
                actual_sec = n_frames / MODEL_FPS
                requested_sec = float(p["duration"])
            j["resolved_frames"] = int(n_frames)
            j["requested_final_sec"] = round(requested_sec, 3)
            log(f"  length -> {n_frames} legal frames ({actual_sec:.2f}s model time; requested final {requested_sec:.2f}s)")
            log(f"  render config -> {p.get('width')}x{p.get('height')} | steps={p.get('steps')} | "
                f"Lightning={p.get('lightning','0')} | extras={len(p.get('extra_loras') or [])} | attention={ATTN_BACKEND} | sparse={sparse_pct:.1f}%/AUTO | LOWVRAM={LOWVRAM} | motion_pace={p.get('playback_speed','1.0')}x | prompt={p.get('prompt_source','raw_local')}")
            if n_frames > 362:
                log("  ⚠ long H3 clip: more than 362 model frames; sampling and VAE decode can be substantially slower/more memory-heavy")
            width, height = int(p["width"]), int(p["height"])
            if width % 32 or height % 32:
                raise ValueError("width and height must be multiples of 32")
            if width < 32 or height < 32:
                raise ValueError("width and height must be at least 32")
            mode = (p.get("input_mode") or "fl2va").lower()
            opening_frame = None
            t_cond0 = time.perf_counter()
            if continuation and continuity_parent and p["continuation_mode"] == "masked":
                previous, _, _, handover = suite.H3ContinuousLoadLatent().load(
                    _continuity_path(continuity_parent["latent_file"]), clip_index=1)
                last = _prepare_frame(p["last_frame"], width, height, p.get("image_fit") or "cover") if p.get("last_frame") else None
                positive, latent, continuity_head, _, note, _ = suite.H3ContinuousContinueV14().build(
                    clip=clip, vae=vae, previous_latent=previous, prompt=p["prompt"],
                    width=width, height=height, duration=actual_sec,
                    duration_mode="Total Generation", masked_context_frames="39",
                    audio_tail_carryover="Full Previous Tail", audio_feather_ticks=0,
                    handover=handover, last_frame=last)
                j["conditioning_mode"] = "masked_av"
                log("  " + note)
                previous = None
            elif mode == "ref2va":
                if not REF2VA_NODE_NAME:
                    raise RuntimeError("This ComfyUI build does not expose MiniMaxH3ReferenceToVideo, so the Ref2VA tab cannot run.")
                kw = dict(clip=clip, vae=vae, audio_vae=avae, prompt=p["prompt"],
                          width=width, height=height, length=n_frames,
                          ref_image_size=(p.get("ref_image_size") or "match"))
                ref_images = {}
                for idx, path in enumerate(p.get("ref_images") or [], start=1):
                    ref_images[f"ref_image_{idx}"] = _load_reference_image(path)
                ref_videos = {}
                ref_video_audios = {}
                for idx, path in enumerate(p.get("ref_videos") or [], start=1):
                    frames, soundtrack = _load_reference_video(
                        path, include_audio=str(p.get("ref_video_audio", "1")) == "1",
                        match_frames=n_frames if idx == 1 and p.get("ref_follow") == "1" else None)
                    ref_videos[f"ref_video_{idx}"] = frames
                    if soundtrack is not None:
                        ref_video_audios[f"ref_video_audio_{idx}"] = soundtrack
                ref_audios = {}
                for idx, path in enumerate(p.get("ref_audios") or [], start=1):
                    ref_audios[f"ref_audio_{idx}"] = _load_reference_audio(path, required=True)
                if not ref_images and not ref_videos:
                    raise ValueError("Ref2VA requires at least one reference image or one reference video.")
                if ref_images:
                    kw["ref_images"] = ref_images
                if ref_videos:
                    kw["ref_videos"] = ref_videos
                if ref_video_audios:
                    kw["ref_video_audios"] = ref_video_audios
                if ref_audios:
                    kw["ref_audios"] = ref_audios
                _ref_tags(p["prompt"], len(ref_images), len(ref_videos), len(ref_video_audios) + len(ref_audios))
                positive, latent = call(REF2VA_NODE_NAME, **kw)
                guides = _ref_guides(p, len(ref_images))
                if guides and "MiniMaxH3AddGuide" not in N:
                    raise RuntimeError("MiniMaxH3AddGuide is unavailable; requested anchors cannot be applied.")
                for ref_index, frame_index in guides:
                    guide_image = _prepare_frame(p["ref_images"][ref_index - 1], width, height, p.get("image_fit") or "cover")
                    if frame_index == 0 and p.get("ref_follow") == "1":
                        opening_frame = guide_image
                    positive, = call("MiniMaxH3AddGuide", positive=positive, latent=latent,
                        vae=vae, image=guide_image, frame_idx=frame_index)
                    log(f"  Ref2VA timed guide: Picture {ref_index} -> frame {frame_index}")
                j["ref_guides"] = [{"picture": i, "frame_idx": f} for i, f in guides]
                log(f"  Ref2VA Audio labels: {len(ref_video_audios)} video soundtrack(s) first, then {len(ref_audios)} standalone references")
                j["conditioning_mode"] = "ref2va"
                j["ref_counts"] = {
                    "images": len(ref_images),
                    "videos": len(ref_videos),
                    "video_audios": len(ref_video_audios),
                    "audios": len(ref_audios),
                }
                trim_note = ", ".join(f"V{i+1}={float(t.get('duration') or 0):.2f}s" for i,t in enumerate(p.get("ref_video_trims") or []))
                log(f"  ref2va -> {len(ref_images)} image ref(s), {len(ref_videos)} video ref(s), {len(ref_audios)} audio ref(s)" + (f" · trims {trim_note}" if trim_note else ""))
            else:
                kw = dict(clip=clip, vae=vae, prompt=p["prompt"],
                          width=width, height=height, length=n_frames)
                fit_mode = p.get("image_fit") or "cover"
                if p.get("first_frame"):
                    kw["first_frame"] = _prepare_frame(p["first_frame"], width, height, fit_mode)
                if p.get("last_frame"):
                    kw["last_frame"] = _prepare_frame(p["last_frame"], width, height, fit_mode)
                positive, latent = call("MiniMaxH3ImageToVideo", **kw)
                j["conditioning_mode"] = "fl2va"
            if continuation and continuity_parent and p["continuation_mode"] == "motion":
                previous, _, _, _ = suite.H3ContinuousLoadLatent().load(
                    _continuity_path(continuity_parent["latent_file"]), clip_index=1)
                positive, continuity_head = _continuity_pack("motion").MiniMaxH3MotionContext().apply(
                    conditioning=positive, vae=vae, latent=latent,
                    context_length=str(p["continuation_context"]),
                    audio_context_length=p["continuation_audio_context"], context_latent=previous)
                previous = None
                j["conditioning_mode"] = "motion_context"
            # Conditioning kernels are asynchronous. Synchronize here before any
            # model-manager unload/move so no kernel can still reference TE storage.
            torch.cuda.synchronize()
            j["conditioning_sec"] = round(time.perf_counter() - t_cond0, 3)
            _check_job_cancel(jid)

            keep_stack = _prepare_sampler_memory(
                jid, p, model, clip, vae, avae, width, height, n_frames)
            if not keep_stack:
                clip = None

            guider,  = call("BasicGuider", model=model, conditioning=positive)
            sampler, = call("KSamplerSelect", sampler_name=p["sampler_name"])
            sigmas,  = call("BasicScheduler", model=model, scheduler=p["scheduler"],
                            steps=int(p["steps"]), denoise=float(p["denoise"]))
            noise,   = call("RandomNoise", noise_seed=int(p["seed"]))

            j["expected_sample_steps"] = max(1, int(p["steps"]))
            j["sampling_label"] = "SPARSE" if sparse_pct > 0 else "DENSE"
            _set_job_stage(jid, "sampling")
            _check_job_cancel(jid)
            torch.cuda.synchronize()
            t_sample0 = time.perf_counter()
            try:
                samples = call("SamplerCustomAdvanced", noise=noise, guider=guider,
                               sampler=sampler, sigmas=sigmas, latent_image=latent)[0]
            except torch.cuda.OutOfMemoryError as _oom_exc:
                # Once the encoder is off the A100, another identical attempt
                # cannot free it again. Bypass the sparse projection buffers
                # once using the existing clean SDPA restart path.
                if A100_80_PROFILE and not keep_stack:
                    if sparse_pct <= 0 or p.get("_dense_restart_done") == "1":
                        raise
                    reason = "dense_after_sparse_oom"
                    retry_p = dict(p, sparse_percent="0", _force_te_evict="1",
                                   _dense_restart_done="1", _restart_from_sampler=reason)
                    j["sparse_fallback"] = reason
                    j["sparse_fallback_error"] = str(_oom_exc)[:800]
                    raise GenerationRestart(retry_p, reason, str(_oom_exc)) from _oom_exc
                # NEVER resume sampling with the same latent after an OOM. CUDA/Comfy
                # may have partially touched buffers before raising. Rebuild every
                # conditioning + latent object in a fresh _generate frame instead.
                if str(p.get("_force_te_evict") or "0") == "1":
                    raise
                retry_p = dict(p)
                retry_p["_force_te_evict"] = "1"
                retry_p["_restart_from_sampler"] = "oom"
                j["sampling_label"] = "CLEAN OOM RESTART"
                raise GenerationRestart(retry_p, "oom_clean_restart", str(_oom_exc)) from _oom_exc
            except Exception as _sparse_exc:
                _msg = f"{type(_sparse_exc).__name__}: {_sparse_exc}"
                _msg_low = _msg.lower()
                _convrot_float = (
                    "convrotint8bindingerror" in _msg_low
                    or "floating weight without conversion enabled" in _msg_low
                )
                _cube_order_state = (
                    "h3cubeorderpatcherror" in _msg_low
                    or "finallayer call belongs to another active cube-order state" in _msg_low
                    or "another active cube-order state" in _msg_low
                )
                if sparse_pct <= 0 or not (_convrot_float or _cube_order_state):
                    raise
                if str(p.get("_dense_restart_done") or "0") == "1":
                    raise

                _fallback_code = (
                    "dense_after_cube_order_state_conflict"
                    if _cube_order_state else "dense_after_convrot_float"
                )
                j["sparse_fallback"] = _fallback_code
                j["sparse_fallback_error"] = _msg[:800]
                j["sparse_percent_effective"] = 0.0
                j["sparse_backend_policy_effective"] = "dense_full_restart"
                j["sampling_label"] = "CLEAN DENSE RESTART"

                # Drop any request-local patched descendant. Then unwind this entire
                # frame. The next attempt creates NEW positive conditioning, NEW H3
                # latent, NEW noise object, NEW scheduler and NEW model clone.
                _invalidate_cached_variant(_fallback_code)
                retry_p = dict(p)
                retry_p["sparse_percent"] = "0"
                retry_p["_dense_restart_done"] = "1"
                retry_p["_restart_from_sampler"] = _fallback_code
                raise GenerationRestart(retry_p, _fallback_code, _msg) from _sparse_exc
            finally:
                # Job clones share the underlying H3 module. Restore object methods
                # before another clone can capture this job's cube-order/FinalLayer
                # closures. Keep weight patches and GPU residency intact. This must
                # also run on cancellation, OOM and the clean dense-retry path.
                torch.cuda.synchronize()
                model.unpatch_model(unpatch_weights=False)

            torch.cuda.synchronize()
            j["sampling_sec"] = round(time.perf_counter() - t_sample0, 3)
            _check_job_cancel(jid)
            log(
                f"  ✓ sampling wall: {j['sampling_sec']:.3f}s · "
                f"residency={j.get('residency_mode')}"
            )

            # Never restore a stack here that failed the sampling budget.
            _set_job_stage(jid, "preparing decode")
            _unload0 = time.perf_counter()
            free_before_decode_b, total_before_decode_b = torch.cuda.mem_get_info()
            free_before_decode_gib = free_before_decode_b / 1024**3
            j["pre_decode_free_gib"] = round(free_before_decode_gib, 3)

            # Sampler-only objects can go away; model/clip/VAEs remain held by CACHE
            # and, on full-card Blackwell, remain loaded in Comfy's GPU registry.
            guider = sampler = sigmas = noise = positive = latent = None
            gc.collect()

            keep_resident_for_decode = (
                keep_stack and free_before_decode_gib >= FULL_RESIDENCY_MIN_FREE_BEFORE_DECODE_GIB
                and _pin_persistent_stack(model, clip, vae, avae, reason="pre-decode",
                                          min_free_gib=FULL_RESIDENCY_MIN_FREE_BEFORE_DECODE_GIB)
            )
            if keep_resident_for_decode:
                j["post_sample_unload_sec"] = 0.0
                j["residency_mode"] = "full_resident"
                free_b, total_b = torch.cuda.mem_get_info()
                used_gib = (total_b - free_b) / 1024**3
                MEMLOG = (
                    f"VRAM persistent pre-decode: {used_gib:.1f}/{total_b/1024**3:.1f} GiB used\n"
                    f"loaded models held: {len(mm.current_loaded_models)}\n"
                )
                log(MEMLOG)
                j["memlog"] = j.get("memlog","") + MEMLOG
                j["vram_free"] = round(free_b / 1024**3, 1)
            else:
                _set_job_stage(jid, "freeing dit for vae")
                before = torch.cuda.mem_get_info()[0] / 1024**3
                model = clip = None
                gc.collect()
                unload_err = None
                try:
                    mm.unload_all_models()
                except Exception as _e:
                    unload_err = repr(_e)
                gc.collect()
                try:
                    mm.soft_empty_cache()
                except Exception:
                    pass
                # V86: avoid an extra raw allocator flush during Comfy's model-manager
                # handoff. Synchronize instead; VAEDecode will request what it needs.
                torch.cuda.synchronize()
                j["post_sample_unload_sec"] = round(time.perf_counter() - _unload0, 3)
                if keep_stack:
                    j["residency_mode"] = "full_resident_low_headroom_handoff"

                free_b, total_b = torch.cuda.mem_get_info()
                after = free_b / 1024**3
                MEMLOG = (
                    f"VRAM before VAE handoff: {before:.1f} GiB free\n"
                    f"VRAM after  VAE handoff: {after:.1f} GiB free of {total_b/1024**3:.1f} GiB\n"
                    f"unload error: {unload_err}\n"
                    f"loaded models still held: {len(mm.current_loaded_models)}\n"
                )
                log(MEMLOG)
                j["memlog"] = j.get("memlog","") + MEMLOG
                j["vram_free"] = round(after, 1)

            # NOTE: no tiled fallback. The H3 VAE's decode_tiled is a stub that
            # calls decode(), and the latent is a NestedTensor packing video and
            # audio rows, so tiling cannot split it. If this OOMs, cut `length`.
            _set_job_stage(jid, "decoding video")
            _check_job_cancel(jid)
            try:
                lat = samples["samples"]
                info = (f"latent type: {type(lat).__name__}\n"
                        f"latent dtype: {getattr(lat,'dtype',None)}\n"
                        f"latent shape: {getattr(lat,'shape','nested/unknown')}\n"
                        f"vae dtype: {getattr(vae,'vae_dtype',None)} "
                        f"device: {getattr(vae,'device',None)}\n"
                        f"vae offload device: {getattr(vae,'offload_device',None)}\n")
                log(info); j["memlog"] = j.get("memlog","") + info
            except Exception as _e:
                log(f"  latent introspection failed: {_e}")

            t_vdec0 = time.perf_counter()
            images, = call("VAEDecode", samples=samples, vae=vae)
            _set_reference_opening(images, opening_frame)
            torch.cuda.synchronize()
            j["video_decode_sec"] = round(time.perf_counter() - t_vdec0, 3)

            stage_first_png = stage_last_png = None
            try:
                stage_first_png, stage_last_png = _save_stage_frame_pair(jid, images)
                if stage_last_png:
                    log(f"  ✓ staged continuation frame: {os.path.basename(stage_last_png)}")
            except Exception as _e:
                log(f"  ⚠ stage-frame export failed: {_e}")

            _set_job_stage(jid, "decoding audio")
            _check_job_cancel(jid)
            t_adec0 = time.perf_counter()
            audio,  = call("VAEDecodeAudio", samples=samples, vae=avae)
            torch.cuda.synchronize()
            j["audio_decode_sec"] = round(time.perf_counter() - t_adec0, 3)

            if continuation:
                from safetensors.torch import save_file as _save_av_checkpoint
                _check_job_cancel(jid)
                _set_job_stage(jid, "saving continuation checkpoint")
                if p["continuation_mode"] == "masked":
                    handover = suite.H3ContinuousAnalyzeHandoverV14().analyze(images, preset="Balanced")[0]
                else:
                    handover = {"available": True, "frame_count": n_frames,
                                "handover_end_frame": n_frames - 1, "landing_tail_frames": 0}
                latent_name = f"{jid}.av.safetensors"
                latent_path = os.path.join(OUT, latent_name)
                video_z, audio_z = samples["samples"].tensors
                metadata = {"format": "h3_continuous_av_v8", "fps": str(MODEL_FPS),
                            "frame_count": str(n_frames), "head_context_frames": str(continuity_head),
                            "handover_json": json.dumps(handover), "studio_continuation": p["continuation_mode"]}
                try:
                    _save_av_checkpoint({"video": video_z.detach().cpu().contiguous(),
                                         "audio": audio_z.detach().cpu().contiguous()}, latent_path + ".tmp", metadata=metadata)
                    os.replace(latent_path + ".tmp", latent_path)
                finally:
                    if os.path.exists(latent_path + ".tmp"): os.remove(latent_path + ".tmp")
                continuity_meta = {"continuation_mode": p["continuation_mode"], "latent_file": latent_name,
                                   "handover": handover, "native_frames": n_frames,
                                   "context_head_frames": int(continuity_head)}
                # Preview keeps the final landing; it is shortened only when its child is accepted.
                # Trim audio on the exact same 24 fps time axis as the duplicated picture head.
                images, audio, _, _, _ = suite.H3ContinuousStitchOutputV14().prepare(
                    images=images, audio=audio, output_mode="Final Clip",
                    head_context_frames=int(continuity_head), handover=handover)
                stage_first_png, stage_last_png = _save_stage_frame_pair(jid, images)
                n_frames = int(images.shape[0])
                actual_sec = n_frames / MODEL_FPS
                j["continuation"] = dict(continuity_meta)

            if keep_resident_for_decode:
                # If the model manager moved anything during VAE decode, restore it
                # immediately so idle VRAM remains warm for the next queued job.
                try:
                    _resident_model, _resident_clip, _resident_vae, _resident_avae, _ = get_models(
                        p["weight_dtype"], p["lora"], float(p["lora_strength"]),
                        action=str(p.get("action") or "0").lower() in ("1","true","yes","on"),
                        action_strength=float(p.get("action_strength") or ACTION_STRENGTH),
                        lightning=str(p.get("lightning") or "0").lower() in ("1","true","yes","on"),
                        lightning_strength=float(p.get("lightning_strength") or LIGHTNING_STRENGTH),
                        medium8=str(p.get("medium8") or "0").lower() in ("1","true","yes","on"),
                        medium8_strength=float(p.get("medium8_strength") or MEDIUM8_STRENGTH),
                        taomate=str(p.get("taomate") or "0").lower() in ("1","true","yes","on"),
                        taomate_strength=float(p.get("taomate_strength") or TAOMATE_STRENGTH),
                        unet=p.get("unet") or DIT_FILE,
                        extra_loras=p.get("extra_loras"),
                    )
                    _pin_persistent_stack(
                        _resident_model, _resident_clip, _resident_vae, _resident_avae,
                        reason="post-decode / next-job warm"
                    )
                    free_b, total_b = torch.cuda.mem_get_info()
                    j["resident_post_decode_used_gib"] = round((total_b-free_b)/1024**3, 2)
                except Exception as _e:
                    log(f"  ⚠ post-decode resident restore warning: {_e}")

            _set_job_stage(jid, "muxing")
            # Nothing here needs autograd, and Comfy's server normally runs under
            # inference mode. Without it the audio waveform arrives with a grad
            # graph attached and av's numpy conversion refuses it.
            if isinstance(audio, dict) and "waveform" in audio:
                audio = {**audio, "waveform": audio["waveform"].detach()}
            if torch.is_tensor(images):
                images = images.detach()

            video, = call("CreateVideo", images=images, fps=MODEL_FPS, audio=audio)

            _set_job_stage(jid, "saving")
            _check_job_cancel(jid)
            # Write the container directly. SaveVideo's format/codec are structured
            # V3 values that cannot be synthesised from the schema, and the video
            # object here is already complete.
            t_save0 = time.perf_counter()
            dest = os.path.join(OUT, f"{jid}.mp4")
            requested_playback = max(0.05, min(8.0, float(p.get("playback_speed") or 1.0)))
            requested_final = max(0.01, float(requested_sec))
            # This is the real playback factor after H3 legal-frame snapping. For
            # 7.00 sec at normal speed: 175/24 / 7.00 = 1.0416667x.
            effective_speed = 1.0 if continuation else actual_sec / requested_final
            raw_dest = dest if abs(effective_speed - 1.0) < 1e-6 else os.path.join(OUT, f"{jid}.native.mp4")
            video.save_to(raw_dest)
            if not os.path.exists(raw_dest):
                raise RuntimeError("save_to produced no file")
            speed_ok = True
            speed_note = ""
            if raw_dest != dest:
                _set_job_stage(jid, "retiming exact duration")
                speed_ok, speed_note = _retime_video(raw_dest, dest, effective_speed)
                try:
                    if speed_ok and os.path.exists(raw_dest): os.remove(raw_dest)
                except Exception:
                    pass
            final_speed = effective_speed if speed_ok else 1.0
            final_duration = actual_sec / final_speed
            output_width, output_height = int(width), int(height)
            delivery_mode = _normalize_projection_delivery_mode(p.get("delivery_resolution"))
            projection_output = str(p.get("projection_output") or "").strip().lower()
            if projection_output in {"vr180sbs", "equirect360"} and delivery_mode in {"2k", "4k"}:
                _set_job_stage(jid, "upscaling delivery")
                _check_job_cancel(jid)
                delivery0 = time.perf_counter()
                packaged = dest + ".delivery.mp4"
                _package_projection_delivery_video(dest, packaged, projection_kind=projection_output, delivery_mode=delivery_mode)
                _set_job_stage(jid, "packaging projection output")
                _check_job_cancel(jid)
                os.replace(packaged, dest)
                output_width, output_height = _projection_delivery_target(delivery_mode)
                j["delivery_post_sec"] = round(time.perf_counter() - delivery0, 3)
                j["delivery_resolution"] = delivery_mode
                j["projection_output"] = projection_output
                j["delivery_dimensions"] = [int(output_width), int(output_height)]
                log(f"  ✓ projection delivery -> {projection_output} {delivery_mode.upper()} {output_width}x{output_height}")
            else:
                j["delivery_resolution"] = "native"
                j["requested_delivery_resolution"] = delivery_mode
                if delivery_mode != "native" and not projection_output:
                    log(f"  ↳ delivery {delivery_mode.upper()} requested without a managed projection LoRA; native output kept")
            measured_file_duration = _probe_media_duration(dest)
            if measured_file_duration is not None:
                j["file_duration_sec"] = round(measured_file_duration, 4)
                if abs(measured_file_duration - requested_final) > 0.18:
                    speed_note = ((speed_note + " · ") if speed_note else "") + (
                        f"output duration {measured_file_duration:.2f}s differs from requested {requested_final:.2f}s"
                    )
                    log("  ⚠ " + speed_note)
            j["requested_playback_speed"] = round(requested_playback, 5)
            j["effective_playback_speed"] = round(final_speed, 5)
            j["save_retime_sec"] = round(time.perf_counter() - t_save0, 3)
            j["measured_total_sec"] = round(time.perf_counter() - _job_wall0, 3)
            log(
                f"  ✓ V86 STAGES: cond={j.get('conditioning_sec','?')}s · "
                f"TE-transition={j.get('te_evict_sec','?')}s · "
                f"sample={j.get('sampling_sec','?')}s · "
                f"post-unload={j.get('post_sample_unload_sec','?')}s · "
                f"videoVAE={j.get('video_decode_sec','?')}s · "
                f"audioVAE={j.get('audio_decode_sec','?')}s · "
                f"save={j.get('save_retime_sec','?')}s · "
                f"TOTAL={j.get('measured_total_sec','?')}s · "
                f"mode={j.get('residency_mode','?')}"
            )

            with STAGE_LOCK:
                STAGE_STATE.update(
                    first_frame_path=stage_first_png,
                    last_frame_path=stage_last_png,
                    video_file=os.path.basename(dest),
                    job=jid,
                    updated=time.time(),
                )

            # Commit the take to the ACTIVE sequence. GENERATE appends a fresh clip
            # to the current sequence, CONTINUE appends a continuation clip using the
            # previous last frame, and RETRY replaces the last clip in that sequence.
            timeline_action = (p.get("timeline_action") or "new").lower()
            entry = {
                "segment_id": uuid.uuid4().hex[:12],
                "job": jid,
                "file": os.path.basename(dest),
                "duration": round(final_duration, 3),
                "frames": int(n_frames),
                "source_duration": round(final_duration, 3),
                "source_frames": int(n_frames),
                "trim_start_frame": 0,
                "trim_end_frame": max(0, int(n_frames) - 1),
                "width": int(output_width),
                "height": int(output_height),
                "render_width": int(width),
                "render_height": int(height),
                "delivery_resolution": j.get("delivery_resolution") or _normalize_projection_delivery_mode(p.get("delivery_resolution")),
                "projection_output": projection_output,
                "seed": int(p.get("seed") or 0),
                "prompt": p.get("prompt") or "",
                "first_frame_file": (os.path.basename(stage_first_png) if stage_first_png else None),
                "last_frame_file": (os.path.basename(stage_last_png) if stage_last_png else None),
                "first_frame_path": stage_first_png,
                "last_frame_path": stage_last_png,
                "continued": (timeline_action == "continue" or str(p.get("_retry_continued") or "0") == "1"),
                "continued_from_job": p.get("stage_source_job"),
                "params": dict(p),
            }
            entry.update(continuity_meta)
            review_only = str(p.get("review_before_timeline") or "0") == "1"
            entry["review_required"] = review_only
            if review_only:
                master_file = os.path.basename(dest)
                with TIMELINE_LOCK:
                    seq = _find_sequence_unlocked(p.get("_target_sequence_id")) or {}
                    timeline_count = len(seq.get("segments") or [])
                    active_sequence_id = seq.get("id")
                    active_sequence_name = seq.get("name") or "Sequence"
                j["stitch_sec"] = 0.0
                stitch_note = "Review take saved in History; timeline unchanged"
                j["stitch_note"] = stitch_note
                j["measured_total_sec"] = round(time.perf_counter() - _job_wall0, 3)
            else:
                with TIMELINE_LOCK:
                    seq = _find_sequence_unlocked(p.get("_target_sequence_id")) if p.get("_target_sequence_id") else _active_sequence_unlocked(create=True)
                    if seq is None:
                        seq = _active_sequence_unlocked(create=True)
                    segs = list(seq.get("segments") or [])
                    if timeline_action == "retry" and segs:
                        segs[-1] = entry
                    else:
                        segs.append(entry)
                    seq["segments"] = segs
                    seq["updated"] = time.time()
                    TIMELINE_STATE["updated"] = time.time()
                    seq_id_for_stitch = seq.get("id")

                stitch0 = time.perf_counter()
                if len(segs) <= 1:
                    master_file = os.path.basename(dest)
                    stitch_ok, stitch_note = True, "single-segment sequence"
                else:
                    _set_job_stage(jid, "stitching timeline")
                    try:
                        segment_paths = [_timeline_segment_media_path(s) for s in _continuity_effective_segments(segs)]
                        master_name = f"timeline_{uuid.uuid4().hex[:10]}.mp4"
                        master_path = os.path.join(OUT, master_name)
                        stitch_ok, stitch_note = _concat_mp4_timeline(segment_paths, master_path)
                        master_file = master_name if stitch_ok else os.path.basename(dest)
                    except Exception as _stitch_exc:
                        stitch_ok, stitch_note = False, f"timeline stitch failed: {_stitch_exc}"
                        master_file = os.path.basename(dest)
                j["stitch_sec"] = round(time.perf_counter() - stitch0, 3)
                j["stitch_note"] = stitch_note
                j["measured_total_sec"] = round(time.perf_counter() - _job_wall0, 3)
                with TIMELINE_LOCK:
                    seq = _find_sequence_unlocked(p.get("_target_sequence_id")) if p.get("_target_sequence_id") else _active_sequence_unlocked(create=True)
                    if seq is None:
                        seq = _active_sequence_unlocked(create=True)
                    seq["master_file"] = master_file
                    seq["updated"] = time.time()
                    TIMELINE_STATE["updated"] = time.time()
                    timeline_count = len(seq.get("segments") or [])
                    active_sequence_id = seq.get("id")
                    active_sequence_name = seq.get("name") or "Sequence"
                    _autosave_timeline_unlocked("generate")
            history_row = dict(entry)
            history_row.update(history_id=uuid.uuid4().hex[:12], created=time.time(), status="done")
            with HISTORY_LOCK:
                HISTORY_STATE.append(history_row)
                if len(HISTORY_STATE) > 300:
                    del HISTORY_STATE[:-300]
                _save_history_unlocked()
            if not review_only:
                _sync_stage_from_sequence(seq)
            # Story Director scenes remain pending until the ACTUAL H3 render passes a visual checkpoint audit.
            _director_render_audit = None
            try:
                _director_render_audit = None if review_only else _postrender_story_director_finalize(jid, p, dest, entry)
                if _director_render_audit:
                    j["story_director_render_audit"] = _director_render_audit
                    j["story_director_audit_score"] = int(_director_render_audit.get("score") or 0)
                    j["story_director_canon_committed"] = bool(_director_render_audit.get("pass"))
                    if not _director_render_audit.get("pass"):
                        j["story_director_review_required"] = True
                        j["story_director_recommended_prompt"] = str(_director_render_audit.get("recommended_prompt") or "")
            except Exception as _director_audit_exc:
                log(f"  ⚠ Story Director post-render audit warning: {_director_audit_exc}")
                j["story_director_review_required"] = True
                j["story_director_render_audit_error"] = str(_director_audit_exc)
            log(
                f"  ✓ V86 TIMELINE: action={timeline_action} · active={active_sequence_name} · clips={timeline_count} · "
                f"stitch={j['stitch_sec']:.3f}s · TOTAL={j['measured_total_sec']:.3f}s · {stitch_note}"
            )

            _set_job_stage(jid, "done")
            j.update(status="done", file=os.path.basename(dest),
                     timeline_master_file=master_file, timeline_count=timeline_count,
                     active_sequence_id=active_sequence_id,
                     active_sequence_name=active_sequence_name,
                     timeline_action=timeline_action,
                     secs=round(time.time()-j["t0"],1), frames=n_frames,
                     model_duration=round(actual_sec, 2), duration=round(final_duration, 2),
                     requested_final_sec=round(requested_sec, 2),
                     playback_speed=round(final_speed, 3), note=speed_note,
                     width=int(output_width), height=int(output_height),
                     render_width=int(width), render_height=int(height),
                     delivery_resolution=j.get("delivery_resolution") or _normalize_projection_delivery_mode(p.get("delivery_resolution")),
                     continued_from_stage=(str(p.get("use_stage_last") or "0") == "1"),
                     stage_last_frame_file=(os.path.basename(stage_last_png) if stage_last_png else None))
        except GenerationRestart:
            raise
        except JobCancelled as e:
            log(f"  ↳ job {jid} cancelled by user")
            j.update(status="cancelled", msg=str(e), secs=round(time.time()-j["t0"], 1))
        except Exception:
            tb = traceback.format_exc()
            traceback.print_exc()
            low_tb = tb.lower()
            if (
                "illegal memory access" in low_tb
                or "cudaerrorillegaladdress" in low_tb
                or "cuda error: an illegal memory access" in low_tb
            ):
                CUDA_CONTEXT_POISONED = True
                log(
                    "  ✗ CUDA context marked POISONED after illegal memory access. "
                    "Queued renders will not be started; rerun the V86 cell for a fresh child process."
                )

            # Put the memory readings AT THE TOP of what the panel shows — the panel
            # truncates long tracebacks from the front, which hid this before.
            head = j.get("memlog", "(failed before the unload step)\n")
            extra = (
                "\nCUDA CONTEXT POISONED — rerun the V86 cell before another render."
                if CUDA_CONTEXT_POISONED else ""
            )
            j.update(status="error", msg=head + "\n" + tb[-1200:] + extra)
        finally:
            PROG["stage"] = "ready"
            gc.collect()
            if not CUDA_CONTEXT_POISONED:
                try:
                    # Normal cleanup only. If CUDA is already poisoned, even this
                    # call can throw and obscure the original error.
                    torch.cuda.empty_cache()
                except Exception as cleanup_err:
                    msg = str(cleanup_err).lower()
                    if "illegal memory access" in msg or "cudaerrorillegaladdress" in msg:
                        CUDA_CONTEXT_POISONED = True
                        log(
                            "  ✗ CUDA allocator cleanup reported illegal memory access; "
                            "context marked POISONED. Rerun the V86 cell."
                        )
                    else:
                        log(f"  ⚠ CUDA cleanup warning: {cleanup_err}")

    QUEUE_WORKER_THREAD = threading.Thread(
        target=_queue_worker, name="h3-generation-queue", daemon=True
    )
    QUEUE_WORKER_THREAD.start()

    # ── 6. UI ──────────────────────────────────────────────────────────────────
    app = Flask(__name__)
    # Flask UI configuration.
    app.config["SECRET_KEY"] = os.environ.get("H3_SESSION_SECRET") or os.urandom(32)
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    @app.get("/api/storage")
    def api_storage_get():
        return jsonify(ok=True, **_output_storage_state())

    @app.post("/api/storage")
    def api_storage_set():
        body = request.get_json(silent=True) or request.form or {}
        try:
            state = _switch_output_storage(
                body.get("mode"),
                migrate=str(body.get("migrate", "1")).lower() not in {"0", "false", "no", "off"},
            )
            return jsonify(ok=True, **state)
        except Exception as exc:
            return jsonify(error=str(exc)), 400

    # Content-neutral local generation path. The studio performs technical/file
    # validation only; it does not classify or block prompts, checkpoints, or LoRAs.
    def _adult_access_ok():
        return True

    def _prompt_requests_adult(_text):
        return False

    def _asset_blocked(_name):
        return False

    def _is_adult_lora_name(_name):
        return False

    def _is_adult_unet_name(_name):
        return False

    def _profile_from_unet(_unet_name):
        return "stock_quality"

    def _compat_record(*, profiles=None, modes=None, adult=False, label=""):
        return {"profiles":list(profiles or ["stock_quality"]), "modes":list(modes or ["fl2va","ref2va"]),
                "adult":False, "label":str(label or "")}

    def _lora_compatibility_map():
        return {
            MOTION8_FILE:_compat_record(profiles=["stock_quality"],modes=["fl2va"],label="Motion 8-Step Enhancer · Stock H3 FL2VA only"),
            LIGHTNING_FILE:_compat_record(profiles=["stock_quality"],modes=["fl2va"],label="FL2VA Turbo accelerator · managed by FAST preset"),
            REF2VA_LIGHTNING_FILE:_compat_record(profiles=["stock_quality"],modes=["ref2va"],label="Ref2VA Turbo accelerator · managed by FAST preset"),
            MEDIUM8_FILE:_compat_record(profiles=["stock_quality"],modes=["fl2va"],label="LightX2V FL2VA 8-Step · managed by MEDIUM preset"),
            MEDIUM8_REF2VA_FILE:_compat_record(profiles=["stock_quality"],modes=["ref2va"],label="LightX2V Ref2VA 8-Step · managed by MEDIUM preset"),
            TAOMATE_FILE:_compat_record(profiles=["stock_quality"],modes=["fl2va"],label="Legacy TaoMate-H3 3-Step accelerator"),
            EQUIRECT360_FILE:_compat_record(profiles=["stock_quality"],modes=["fl2va","ref2va"],label="360° Equirectangular panorama LoRA"),
            VR180SBS_FILE:_compat_record(profiles=["stock_quality"],modes=["fl2va","ref2va"],label="VR180 stereoscopic side-by-side LoRA · use 21:9 + vr180sbs trigger"),
        }

    def _known_lora_compatible(name, unet_name, mode):
        base=os.path.basename(str(name or ""))
        if not base or base=="none": return True,""
        if _asset_blocked(base): return False,"incompatible with current model/mode"
        info=_lora_compatibility_map().get(base)
        if not info: return True,""
        if "stock_quality" not in info["profiles"] or str(mode or "fl2va") not in info["modes"]:
            return False, info.get("label") or base
        return True,""

    def _adult_catalog():
        return []

    def _adult_request_from_generate_form(_form):
        return False

    def _adult_gate_response():
        return jsonify(ok=True, legacy=True), 200

    @app.post("/api/adult/ack")
    def api_adult_ack():
        return jsonify(ok=True, legacy=True), 200

    @app.post("/api/adult/exit")
    def api_adult_exit():
        return jsonify(ok=True, legacy=True), 200

    @app.get("/api/ml/access")
    def api_ml_access():
        ok, error = _validate_missinglink_token(force=True)
        if not ok:
            return jsonify(ok=False, error=error, signin_url=MISSING_LINK_SIGNIN_URL), 401
        return jsonify(**_ml_public_access_state())

    @app.post("/api/ml/activity")
    def api_ml_activity():
        body = request.get_json(silent=True) or {}
        incoming = body.get("events") if isinstance(body.get("events"), list) else [body]
        safe_events = []
        for raw in incoming[:30]:
            if not isinstance(raw, dict) or not raw.get("event"):
                continue
            meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
            meta = {
                str(k)[:80]: v for k, v in list(meta.items())[:40]
                if str(k).lower() not in {"prompt", "text", "raw_text", "value_text", "token", "api_key"}
            }
            try:
                _active_ms = max(0, min(300000, int(raw.get("active_ms") or 0)))
            except Exception:
                _active_ms = 0
            safe_events.append({
                "event": str(raw.get("event") or "")[:64],
                "surface": str(raw.get("surface") or "notebook:h3")[:80],
                "action": str(raw.get("action") or "")[:100],
                "target": str(raw.get("target") or "")[:220],
                "active_ms": _active_ms,
                "meta": meta,
            })
        if safe_events:
            _ml_threading.Thread(
                target=lambda: _ml_post_activity(safe_events),
                daemon=True, name="h3-ui-telemetry",
            ).start()
        return ("", 204)

    @app.after_request
    def _ml_report_api_failure(response):
        # Record the failed operation, never request bodies, prompts or tokens.
        if request.path.startswith("/api/") and request.path != "/api/ml/activity" and response.status_code >= 400:
            if request.method == "POST" and request.path in {"/api/generate", "/api/timeline/retry_last"}:
                _ml_observe(
                    "notebook_h3_generation_rejected", action="rejected_before_queue", target=request.path,
                    meta={"status": response.status_code, "request_id": _ml_uuid.uuid4().hex,
                          "code": (response.get_json(silent=True) or {}).get("code", "request_rejected")},
                )
            _ml_observe(
                "notebook_h3_api_failed", action="http_error", target=request.path,
                meta={"status": response.status_code, "method": request.method},
            )
        return response

    @app.before_request
    def _missinglink_ui_gate():
        # Startup already validated the key. Re-check on a short TTL so revoked keys
        # and expired trials do not leave a notebook UI unlocked indefinitely.
        global ML_OK, ML_AUTH_ERROR
        # The access endpoint performs its own forced validation for explicit recovery.
        if request.path == "/api/ml/access":
            return None
        ML_OK, ML_AUTH_ERROR = _validate_missinglink_token(force=False)
        if ML_OK:
            return None
        msg = ML_AUTH_ERROR or "MissingLink API key is not valid."
        if request.path.startswith("/api/"):
            return jsonify(
                error=msg,
                code="missinglink_auth_required",
                trial_url=MISSING_LINK_TRIAL_URL,
            ), 401
        return Response(
            "<!doctype html><meta charset='utf-8'><title>MissingLink access required</title>"
            "<style>body{font:16px system-ui;background:#0d0d0f;color:#eee;padding:48px;max-width:760px;margin:auto}"
            "a{color:#8ab4ff}</style>"
            "<h1>MissingLink access required</h1>"
            f"<p>{msg}</p>"
            "<p>Add a valid <code>MISSING_LINK_TOKEN</code> in Colab Secrets and rerun the cell.</p>"
            f"<p><a href='{MISSING_LINK_SIGNIN_URL}' target='_blank'>Get a Gmail-tied starter code for 15 free H3 generations</a></p>"
            f"<p><a href='{MISSING_LINK_UPGRADE_URL}' target='_blank'>15 free generations complete? Start the 7-day Notebook Pro trial</a></p>",
            status=401, mimetype="text/html"
        )

    # ── User-provided Hugging Face base models ─────────────────────────────────
    # Custom checkpoints are explicit user choices. The studio validates transport/file
    # integrity and loader compatibility, but does not make content-policy decisions.
    CUSTOM_MODEL_REGISTRY_FILE = os.path.join(MODELS, ".h3_custom_base_models.json")
    CUSTOM_MODEL_DOWNLOADS = {}
    CUSTOM_MODEL_DOWNLOAD_LOCK = threading.Lock()

    def _hf_token():
        tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or "").strip()
        if tok:
            return tok
        try:
            from google.colab import userdata
            tok = (userdata.get("HF_TOKEN") or "").strip()
        except Exception:
            tok = ""
        if tok:
            os.environ["HF_TOKEN"] = tok
        return tok

    def _custom_model_load_registry():
        try:
            raw = json.load(open(CUSTOM_MODEL_REGISTRY_FILE, "r", encoding="utf-8"))
            if not isinstance(raw, list):
                return []
        except Exception:
            return []
        rows = []
        for row in raw:
            if not isinstance(row, dict):
                continue
            local_name = os.path.basename(str(row.get("local_name") or ""))
            fmt = str(row.get("format") or "safetensors").lower()
            if not local_name:
                continue
            if fmt == "gguf":
                paths = folder_paths.get_folder_paths("unet_gguf") if "unet_gguf" in getattr(folder_paths, "folder_names_and_paths", {}) else []
                exists = any(os.path.exists(os.path.join(p, local_name)) for p in paths)
            else:
                exists = os.path.exists(os.path.join(MODELS, "diffusion_models", local_name))
            if exists:
                row = dict(row)
                row["local_name"] = local_name
                rows.append(row)
        return rows

    def _custom_model_save_registry(rows):
        tmp = CUSTOM_MODEL_REGISTRY_FILE + ".tmp"
        os.makedirs(os.path.dirname(CUSTOM_MODEL_REGISTRY_FILE), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(list(rows), fh, indent=2)
        os.replace(tmp, CUSTOM_MODEL_REGISTRY_FILE)

    def _custom_model_public_rows():
        out = []
        for row in _custom_model_load_registry():
            out.append({
                "profile": "custom:" + row["local_name"],
                "label": row.get("label") or row.get("repo_id") or row["local_name"],
                "repo_id": row.get("repo_id") or "",
                "revision": row.get("revision") or "main",
                "filename": row.get("filename") or row["local_name"],
                "local_name": row["local_name"],
                "mode": row.get("mode") or "both",
                "format": row.get("format") or "safetensors",
                "size": int(row.get("size") or 0),
            })
        return out

    def _parse_hf_source(value, revision_hint="main"):
        """Accept owner/repo, a full HF repo URL, tree URL, or direct blob/resolve file URL."""
        from urllib.parse import urlsplit, unquote

        raw = str(value or "").strip()
        revision_hint = str(revision_hint or "main").strip() or "main"
        if not raw:
            raise ValueError("Enter a Hugging Face repository or URL.")

        # Plain owner/repo form.
        if "://" not in raw:
            repo_id = raw.strip().strip("/")
            if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo_id):
                raise ValueError(
                    "Hugging Face input must be owner/repository or a huggingface.co URL."
                )
            return {
                "repo_id": repo_id,
                "revision": revision_hint,
                "filename": "",
                "source": raw,
            }

        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        if host not in {"huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"}:
            raise ValueError("That URL is not a Hugging Face URL.")

        seg = [unquote(x) for x in parts.path.split("/") if x]
        if len(seg) < 2:
            raise ValueError("Hugging Face URL does not contain an owner/repository.")

        repo_id = f"{seg[0]}/{seg[1]}"
        if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo_id):
            raise ValueError("Could not read a valid owner/repository from that Hugging Face URL.")

        revision = revision_hint
        filename = ""
        if len(seg) >= 4 and seg[2] in {"tree", "blob", "resolve"}:
            revision = seg[3] or revision_hint
            if seg[2] in {"blob", "resolve"} and len(seg) >= 5:
                filename = "/".join(seg[4:]).lstrip("/")

        return {
            "repo_id": repo_id,
            "revision": revision,
            "filename": filename,
            "source": raw,
        }

    def _hf_repo_candidates(repo_id, revision="main", suffixes=(".safetensors", ".gguf")):
        repo_id = str(repo_id or "").strip().strip("/")
        revision = str(revision or "main").strip() or "main"
        if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo_id):
            raise ValueError("HF repo must look like owner/repository.")
        info = HfApi(token=_hf_token() or None).model_info(repo_id, revision=revision, files_metadata=True)
        rows = []
        wanted = tuple(str(x).lower() for x in suffixes)
        for sib in getattr(info, "siblings", []) or []:
            name = str(getattr(sib, "rfilename", "") or "")
            low = name.lower()
            if not low.endswith(wanted):
                continue
            size = int(getattr(sib, "size", 0) or 0)
            if not size:
                lfs = getattr(sib, "lfs", None)
                try:
                    size = int((lfs or {}).get("size") or 0) if isinstance(lfs, dict) else int(getattr(lfs, "size", 0) or 0)
                except Exception:
                    size = 0
            fmt = "gguf" if low.endswith(".gguf") else "safetensors"
            rows.append({"filename": name, "size": size, "format": fmt})
        rows.sort(key=lambda x: (x["size"], x["filename"]), reverse=True)
        return rows

    def _custom_model_destination(repo_id, remote_filename, fmt):
        base = os.path.basename(remote_filename)
        if not base:
            raise ValueError("The selected Hugging Face file has no filename.")
        if fmt == "gguf":
            if "UnetLoaderGGUF" not in N and "UnetLoaderGGUFDynamicVRAM" not in N:
                raise RuntimeError("This runtime has no GGUF UNet loader. Choose a .safetensors H3 checkpoint or enable ComfyUI-GGUF.")
            try:
                roots = folder_paths.get_folder_paths("unet_gguf")
            except Exception:
                roots = []
            if not roots:
                raise RuntimeError("ComfyUI has no unet_gguf model folder in this runtime.")
            root = roots[0]
        else:
            root = os.path.join(MODELS, "diffusion_models")
        os.makedirs(root, exist_ok=True)

        existing = _custom_model_load_registry()
        for row in existing:
            if row.get("repo_id") == repo_id and row.get("filename") == remote_filename:
                return os.path.join(root, row["local_name"]), row["local_name"]
        dest = os.path.join(root, base)
        if os.path.exists(dest):
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", repo_id.replace("/", "__"))
            base = slug + "__" + base
            dest = os.path.join(root, base)
        return dest, base

    def _format_bytes(n):
        n = float(n or 0)
        for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
            if n < 1024.0 or unit == "TiB":
                return f"{n:.2f} {unit}"
            n /= 1024.0

    class _SilentTqdmSink:
        def write(self, value):
            return len(str(value or ""))
        def flush(self):
            pass
        def isatty(self):
            return False

    def _configure_hf_xet_downloads():
        """Tune hf_xet for large model/LoRA transfers without requiring HF_TOKEN."""
        try:
            host_ram = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        except Exception:
            host_ram = 0
        try:
            free_disk = shutil.disk_usage("/content").free
        except Exception:
            free_disk = 0

        if host_ram >= 64 * 1024**3:
            os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
            mode = "Xet high-performance"
        else:
            concurrency = "16" if host_ram >= 24 * 1024**3 else "8"
            os.environ.setdefault("HF_XET_FIXED_DOWNLOAD_CONCURRENCY", concurrency)
            mode = f"Xet {concurrency}-stream"

        if free_disk >= 16 * 1024**3:
            os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", str(8 * 1024**3))
        return mode

    def _make_hf_progress_tqdm(download_id, jobs, lock, expected_size=0):
        """Bridge huggingface_hub/hf_xet byte progress into the Studio polling UI."""
        from tqdm.auto import tqdm as _TqdmBase

        class _StudioHfTqdm(_TqdmBase):
            def __init__(self, *args, **kwargs):
                kwargs["file"] = _SilentTqdmSink()
                kwargs.setdefault("mininterval", 0.15)
                kwargs.setdefault("miniters", 1)
                super().__init__(*args, **kwargs)
                self._ml_started = time.time()
                self._ml_last_push = 0.0
                self._ml_push(force=True)

            def _ml_push(self, force=False):
                now = time.time()
                if not force and now - self._ml_last_push < 0.15:
                    return
                done = max(0, int(float(getattr(self, "n", 0) or 0)))
                total = max(0, int(float(getattr(self, "total", 0) or 0))) or int(expected_size or 0)
                elapsed = max(0.001, now - self._ml_started)
                rate = None
                try:
                    rate = (getattr(self, "format_dict", {}) or {}).get("rate")
                except Exception:
                    rate = None
                speed = float(rate or (done / elapsed if done else 0.0))
                with lock:
                    job = jobs.get(download_id)
                    if job is not None:
                        job.update(
                            downloaded_bytes=done,
                            total_bytes=max(int(job.get("total_bytes") or 0), total),
                            speed_bps=speed,
                            stage="downloading",
                        )
                self._ml_last_push = now

            def update(self, n=1):
                result = super().update(n)
                self._ml_push()
                return result

            def close(self):
                try:
                    self._ml_push(force=True)
                finally:
                    return super().close()

        return _StudioHfTqdm

    def _custom_model_download_worker(download_id, repo_id, revision, filename, mode, expected_size):
        started = time.time()
        fmt = "gguf" if filename.lower().endswith(".gguf") else "safetensors"
        temp_root = None
        try:
            dest, local_name = _custom_model_destination(repo_id, filename, fmt)
            token = _hf_token() or None
            xet_mode = _configure_hf_xet_downloads()
            temp_root = os.path.join("/content", ".missinglink_hf_model_downloads", download_id)
            shutil.rmtree(temp_root, ignore_errors=True)
            os.makedirs(temp_root, exist_ok=True)

            with CUSTOM_MODEL_DOWNLOAD_LOCK:
                CUSTOM_MODEL_DOWNLOADS[download_id].update(
                    total_bytes=int(expected_size or 0),
                    local_name=local_name,
                    stage="downloading",
                    transport=xet_mode,
                )

            ProgressTqdm = _make_hf_progress_tqdm(
                download_id, CUSTOM_MODEL_DOWNLOADS, CUSTOM_MODEL_DOWNLOAD_LOCK, expected_size
            )
            log(f"  ↓ custom HF base model · {xet_mode}: {repo_id}/{filename}")
            src_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                token=token,
                local_dir=temp_root,
                tqdm_class=ProgressTqdm,
            )
            downloaded = os.path.getsize(src_path)
            elapsed = max(0.001, time.time() - started)
            with CUSTOM_MODEL_DOWNLOAD_LOCK:
                CUSTOM_MODEL_DOWNLOADS[download_id].update(
                    downloaded_bytes=downloaded,
                    total_bytes=downloaded,
                    speed_bps=downloaded / elapsed,
                    stage="validating",
                )

            if expected_size and downloaded != int(expected_size):
                note = (
                    f"HF size metadata differed: expected {_format_bytes(expected_size)}, "
                    f"received {_format_bytes(downloaded)}; validating file content instead."
                )
                log("  ↳ " + note)
                if fmt == "gguf":
                    raise RuntimeError(note)

            if fmt == "safetensors":
                ok, err = _validate_safetensors_file(src_path)
                if not ok:
                    raise RuntimeError("Downloaded checkpoint failed safetensors validation: " + err)
            else:
                with open(src_path, "rb") as fh:
                    if fh.read(4) != b"GGUF":
                        raise RuntimeError("Downloaded .gguf file does not have a GGUF header.")

            os.replace(src_path, dest)
            rows = _custom_model_load_registry()
            rows = [r for r in rows if r.get("local_name") != local_name]
            rows.append({
                "repo_id": repo_id,
                "revision": revision,
                "filename": filename,
                "local_name": local_name,
                "label": f"{repo_id} · {os.path.basename(filename)}",
                "mode": mode if mode in {"fl2va", "ref2va", "both"} else "both",
                "format": fmt,
                "size": downloaded,
                "installed_at": time.time(),
            })
            _custom_model_save_registry(rows)
            folder_paths.cache_helper.clear()

            residency_note = "installed · GPU busy, preload deferred until generation"
            residency_ok = False
            if not LOWVRAM_T4_PROFILE and GPU_LOCK.acquire(blocking=False):
                try:
                    with CUSTOM_MODEL_DOWNLOAD_LOCK:
                        CUSTOM_MODEL_DOWNLOADS[download_id].update(stage="loading model to GPU")
                    torch.cuda.synchronize()
                    try:
                        mm.unload_all_models()
                    except Exception:
                        pass
                    gc.collect()
                    try:
                        mm.soft_empty_cache()
                    except Exception:
                        pass
                    residency_ok, residency_note = _preload_model_residency(
                        local_name, reason="custom model install",
                        estimated_dit_gib=max(0.1, downloaded / 1024**3),
                    )
                except Exception as preload_exc:
                    residency_note = f"installed · GPU preload warning: {preload_exc}"
                    log("  ⚠ custom model GPU preload warning: " + str(preload_exc))
                finally:
                    GPU_LOCK.release()

            with CUSTOM_MODEL_DOWNLOAD_LOCK:
                CUSTOM_MODEL_DOWNLOADS[download_id].update(
                    status="done", stage="done", downloaded_bytes=downloaded,
                    total_bytes=downloaded, speed_bps=0.0, local_name=local_name,
                    profile="custom:" + local_name, transport=xet_mode,
                    residency_ok=bool(residency_ok), residency_note=residency_note,
                )
            log(
                f"  ✓ custom HF base model installed: {repo_id} / {filename} -> {local_name} "
                f"· {downloaded / elapsed / 1024**2:.1f} MiB/s average · {residency_note}"
            )
        except Exception as e:
            with CUSTOM_MODEL_DOWNLOAD_LOCK:
                CUSTOM_MODEL_DOWNLOADS[download_id].update(status="error", stage="error", error=str(e))
            log(f"  ⚠ custom HF base model install failed: {repo_id} / {filename}: {e}")
        finally:
            if temp_root:
                shutil.rmtree(temp_root, ignore_errors=True)


    def _custom_model_local_path(row):
        name=os.path.basename(str((row or {}).get("local_name") or ""))
        if not name: return None
        if str((row or {}).get("format") or "safetensors").lower()=="gguf":
            try: roots=folder_paths.get_folder_paths("unet_gguf")
            except Exception: roots=[]
            return next((os.path.join(r,name) for r in roots if os.path.isfile(os.path.join(r,name))), os.path.join(roots[0],name) if roots else None)
        return os.path.join(MODELS,"diffusion_models",name)

    @app.post("/api/models/hf/delete")
    def api_hf_model_delete():
        body=request.get_json(silent=True) or {}; name=os.path.basename(str(body.get("local_name") or ""))
        rows=_custom_model_load_registry(); row=next((r for r in rows if os.path.basename(str(r.get("local_name") or ""))==name),None)
        if not row: return jsonify(error="Choose a downloaded custom model to delete."),404
        if any((j or {}).get("status") in {"queued","running"} for j in JOBS.values()): return jsonify(error="Wait for the generation queue to finish first."),409
        if not GPU_LOCK.acquire(blocking=False): return jsonify(error="GPU is busy."),409
        try:
            if CACHE.get("key") and os.path.basename(str(CACHE.get("key")[0]))==name:
                try: torch.cuda.synchronize()
                except Exception: pass
                try: mm.unload_all_models()
                except Exception: pass
                CACHE.clear(); gc.collect()
                try: mm.soft_empty_cache(); torch.cuda.empty_cache()
                except Exception: pass
            path=_custom_model_local_path(row); freed=0
            if path and os.path.isfile(path): freed=os.path.getsize(path); os.remove(path)
            _custom_model_save_registry([r for r in rows if os.path.basename(str(r.get("local_name") or ""))!=name])
            folder_paths.cache_helper.clear()
            return jsonify(ok=True,local_name=name,removed_bytes=freed,removed_text=_format_bytes(freed))
        finally: GPU_LOCK.release()

    @app.post("/api/models/cache/clear")
    def api_model_cache_clear():
        roots=[os.path.expanduser("~/.cache/huggingface/hub"),os.path.expanduser("~/.cache/huggingface/xet"),"/content/.cache/huggingface/hub","/content/.cache/huggingface/xet","/content/.missinglink_hf_model_downloads"]
        freed=0
        for root in dict.fromkeys(map(os.path.abspath,roots)):
            if not os.path.exists(root): continue
            for base,_dirs,files in os.walk(root):
                for fn in files:
                    try: freed+=os.path.getsize(os.path.join(base,fn))
                    except Exception: pass
            shutil.rmtree(root,ignore_errors=True)
        return jsonify(ok=True,removed_bytes=freed,removed_text=_format_bytes(freed))

    @app.post("/api/models/hf/inspect")
    def api_hf_model_inspect():
        body = request.get_json(silent=True) or {}
        source = str(body.get("source") or body.get("repo_id") or "").strip()
        revision_hint = str(body.get("revision") or "main").strip() or "main"
        try:
            parsed = _parse_hf_source(source, revision_hint)
            repo_id = parsed["repo_id"]
            revision = parsed["revision"]
            rows = _hf_repo_candidates(repo_id, revision)
            if not rows:
                return jsonify(error="No .safetensors or .gguf files were found in that repo/revision."), 404
            preferred = parsed.get("filename") or ""
            if preferred and preferred not in {r["filename"] for r in rows}:
                preferred = ""
            return jsonify(
                ok=True,
                repo_id=repo_id,
                revision=revision,
                preferred_filename=preferred,
                candidates=rows,
            )
        except Exception as e:
            return jsonify(error=str(e)), 400

    @app.post("/api/models/hf/install")
    def api_hf_model_install():
        body = request.get_json(silent=True) or {}
        source = str(body.get("source") or body.get("repo_id") or "").strip()
        revision_hint = str(body.get("revision") or "main").strip() or "main"
        filename = str(body.get("filename") or "").strip().lstrip("/")
        mode = str(body.get("mode") or "both").strip().lower()
        if mode not in {"fl2va", "ref2va", "both"}:
            mode = "both"
        try:
            parsed = _parse_hf_source(source, revision_hint)
            repo_id = parsed["repo_id"]
            revision = parsed["revision"]
            if not filename and parsed.get("filename"):
                filename = parsed["filename"]
            candidates = _hf_repo_candidates(repo_id, revision)
            by_name = {r["filename"]: r for r in candidates}
            if filename not in by_name:
                return jsonify(error="Choose a model file returned by CHECK REPO."), 400
            selected = by_name[filename]
            free_bytes = shutil.disk_usage("/content").free
            if selected["size"] and free_bytes < selected["size"] + 2 * 1024**3:
                return jsonify(error=f"Not enough disk space. Need about {_format_bytes(selected['size'] + 2 * 1024**3)}, have {_format_bytes(free_bytes)}."), 400
            did = uuid.uuid4().hex[:12]
            with CUSTOM_MODEL_DOWNLOAD_LOCK:
                CUSTOM_MODEL_DOWNLOADS[did] = {
                    "id": did, "status": "queued", "stage": "queued", "error": "",
                    "repo_id": repo_id, "revision": revision, "filename": filename,
                    "mode": mode, "downloaded_bytes": 0, "total_bytes": int(selected["size"] or 0),
                    "speed_bps": 0.0, "started": time.time(), "local_name": "",
                }
            threading.Thread(
                target=_custom_model_download_worker,
                args=(did, repo_id, revision, filename, mode, int(selected["size"] or 0)),
                daemon=True, name=f"hf-model-{did}",
            ).start()
            return jsonify(ok=True, id=did, repo_id=repo_id, revision=revision, filename=filename)
        except Exception as e:
            return jsonify(error=str(e)), 400

    @app.get("/api/models/hf/progress/<download_id>")
    def api_hf_model_progress(download_id):
        with CUSTOM_MODEL_DOWNLOAD_LOCK:
            job = dict(CUSTOM_MODEL_DOWNLOADS.get(download_id) or {})
        if not job:
            return jsonify(error="Unknown model download."), 404
        total = int(job.get("total_bytes") or 0)
        done = int(job.get("downloaded_bytes") or 0)
        job["pct"] = round((100.0 * done / total), 2) if total > 0 else None
        job["downloaded_text"] = _format_bytes(done)
        job["total_text"] = _format_bytes(total) if total else "unknown"
        job["speed_text"] = _format_bytes(job.get("speed_bps") or 0) + "/s" if job.get("speed_bps") else ""
        return jsonify(job)

    @app.get("/api/meta")
    def meta():
        folder_paths.cache_helper.clear()
        all_loras = list(folder_paths.get_filename_list("loras"))
        hidden_accelerators = {LIGHTNING_FILE, REF2VA_LIGHTNING_FILE, MEDIUM8_FILE, MEDIUM8_REF2VA_FILE, TAOMATE_FILE}
        visible_loras = [x for x in all_loras if x not in hidden_accelerators]
        try:
            gguf_unets = folder_paths.get_filename_list("unet_gguf")
        except Exception:
            gguf_unets = []
        all_unets = sorted(set(folder_paths.get_filename_list("diffusion_models") + gguf_unets))
        custom_models = _custom_model_public_rows()
        allowed_unets = {FALLBACK_DIT_FILE, REF2VA_DIT_FILE, T4_DIT_FILE} | {x["local_name"] for x in custom_models}
        visible_unets = [x for x in all_unets if os.path.basename(str(x)) in allowed_unets]
        # A freshly-installed file may be present before folder_paths refreshes it; keep
        # registry entries visible and let the normal loader provide the technical error.
        for _cm in custom_models:
            if _cm["local_name"] not in visible_unets:
                visible_unets.append(_cm["local_name"])
        visible_unets = sorted(set(visible_unets))
        compat = _lora_compatibility_map()
        profile_state = _model_profile_state()
        return jsonify(
            samplers=SAMPLERS, schedulers=SCHEDULERS, loras=["none"]+visible_loras, custom_models=custom_models,
            lora_default="none", lora_strength_default=0.0,
            lora_compatibility={k:v for k,v in compat.items() if k in visible_loras or k in hidden_accelerators or k==MOTION8_FILE},
            lora_catalog=[], lora_source_map=_lora_source_map(), adult_enabled=False, adult_ack_version="", adult_model_profiles=[],
            gpu_profile=GPU_PROFILE, gpu_name=gpu, gpu_cc=f"{GPU_CC[0]}.{GPU_CC[1]}", gpu_arch_label=GPU_ARCH_LABEL,
            lowvram_t4=bool(LOWVRAM_T4_PROFILE), a100_profile=bool(A100_PROFILE), a100_80=bool(A100_80_PROFILE), a100_40=bool(A100_40_PROFILE),
            t4_default_unet=(T4_DIT_FILE if LOWVRAM_T4_PROFILE else ""), specialty_loras=[],
            lightning_file=LIGHTNING_FILE, lightning_available=bool(not LOWVRAM_T4_PROFILE),
            ref2va_lightning_file=REF2VA_LIGHTNING_FILE, ref2va_lightning_available=bool(not LOWVRAM_T4_PROFILE),
            medium8_file=MEDIUM8_FILE, ref2va_medium8_file=MEDIUM8_REF2VA_FILE,
            medium8_available=bool(MEDIUM8_AVAILABLE), medium8_strength_default=MEDIUM8_STRENGTH,
            medium8_steps=MEDIUM8_STEPS, medium8_shift_video=MEDIUM8_SHIFT_VIDEO,
            ref2va_medium8_shift_video=MEDIUM8_REF2VA_SHIFT_VIDEO, medium8_shift_audio=MEDIUM8_SHIFT_AUDIO,
            taomate_file=TAOMATE_FILE, taomate_available=bool(TAOMATE_AVAILABLE), taomate_strength_default=TAOMATE_STRENGTH,
            lightning_default=bool(not LOWVRAM_T4_PROFILE), lightning_strength_default=LIGHTNING_STRENGTH,
            action_label=ACTION_LABEL, action_model_id=0, action_linked_version=0, action_available=False, action_file=None,
            action_strength_default=0.0, action_requested_version_id=0, action_version_id=None, action_source_page="",
            action_resolution="", action_version_name="", action_base_model="", action_trained_words=[],
            sparse_available=bool(SPARSE_NODE_NAME), sparse_node=SPARSE_NODE_NAME or "", sparse_default_percent=DEFAULT_SPARSE_PERCENT,
            attention_backend=ATTN_BACKEND, torch_version=torch.__version__, torch_cuda=str(torch.version.cuda),
            startup_gpu_preloaded=bool(STARTUP_GPU_PRELOADED), fast_startup=bool(FAST_STARTUP),
            full_stack_residency=bool(FULL_STACK_RESIDENCY), full_stack_weights_gib=round(_full_stack_weights_gib,2),
            full_stack_required_gib=round(_full_stack_required_gib,2), physical_vram_gib=round(_physical_vram_gib,2),
            h3opt_commit=_h3opt_commit[:12] if _h3opt_commit else "", ref2va_available=bool(REF2VA_NODE_NAME), ref2va_node=REF2VA_NODE_NAME or "",
            ref2va_unet=REF2VA_DIT_FILE, stock_ref2va_unet=REF2VA_DIT_FILE,
            base_fl2va_unet=(T4_DIT_FILE if LOWVRAM_T4_PROFILE else FALLBACK_DIT_FILE),
            output_storage=OUTPUT_STORAGE, output_persistent=bool(OUTPUT_PERSISTENT), output_label=OUTPUT_LABEL,
            delivery_resolution_default=PROJECTION_DELIVERY_DEFAULT,
            eros_max_unet="", redmix_unet="", eros_max_sha256="", eros_integrated_turbo=False,
            motion8_file=MOTION8_FILE, motion8_available=bool(not LOWVRAM_T4_PROFILE), model_profiles=profile_state,
            equirect360_repo=EQUIRECT360_REPO, equirect360_file=EQUIRECT360_FILE,
            equirect360_installed=bool(os.path.exists(EQUIRECT360_PATH)),
            equirect360_strength_default=EQUIRECT360_DEFAULT_STRENGTH,
            equirect360_on_strength=EQUIRECT360_ON_STRENGTH,
            vr180sbs_repo=VR180SBS_REPO, vr180sbs_file=VR180SBS_FILE,
            vr180sbs_installed=bool(os.path.exists(VR180SBS_PATH)),
            vr180sbs_strength_default=VR180SBS_DEFAULT_STRENGTH,
            vr180sbs_on_strength=VR180SBS_ON_STRENGTH,
            naughty_file="", naughty_strength=0.0,
            stock_quality_sampler="res_multistep", stock_quality_scheduler="simple", stock_quality_steps=20,
            stock_quality_shift_video=12.0, stock_quality_shift_audio=3.0,
            quality_text_encoder=TEXT_ENCODER_FILE, quality_sampler="euler", quality_scheduler="simple", quality_steps=8,
            quality_shift_video=12.0, quality_shift_audio=7.0, fast_sampler="lcm", fast_scheduler="simple", fast_steps=6,
            fast_shift_video=1.0, fast_shift_audio=1.0, ref2va_max_images=9, ref2va_max_videos=3, ref2va_max_audios=3,
            unets=visible_unets, unet_default=DIT_FILE, using_redmix=False, using_eros_max=False,
            model_mode=("T4 LOW-VRAM · Q4_0 GGUF · Dynamic VRAM" if LOWVRAM_T4_PROFILE else "MINIMAX H3 STUDIO"),
            fallback_notice="", recommended_steps=20, recommended_sampler="res_multistep", recommended_scheduler="simple",
        )

    AUTO_PROMPT_MODELS = [
        {"id":"gpt-5.6-terra", "label":"GPT-5.6 Terra · balanced"},
        {"id":"gpt-5.6-sol", "label":"GPT-5.6 Sol · highest quality"},
        {"id":"gpt-5.6-luna", "label":"GPT-5.6 Luna · fastest / lowest cost"},
    ]
    AUTO_PROMPT_DEFAULT_MODEL = "gpt-5.6-terra"

    def _openai_api_key():
        try:
            from google.colab import userdata
            key = (userdata.get("OPENAI_API_KEY") or "").strip()
            if key:
                return key
        except Exception:
            pass
        return (os.environ.get("OPENAI_API_KEY") or "").strip()

    def _vision_data_url(source):
        img = Image.open(source).convert("RGB")
        max_edge = 1536
        if max(img.size) > max_edge:
            scale = max_edge / max(img.size)
            img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _extract_response_text(payload):
        direct = payload.get("output_text")
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
        chunks = []
        for item in payload.get("output") or []:
            for part in item.get("content") or []:
                if part.get("type") in ("output_text", "text"):
                    val = part.get("text")
                    if isinstance(val, str) and val.strip():
                        chunks.append(val.strip())
        return "\n".join(chunks).strip()

    def _auto_prompt_system(mode, duration, extra):
        if mode == "i2va":
            first_rule = ('The final prompt MUST begin exactly with: "For the target video, at 0.00 seconds into the target video, '
                          '<Picture 1> (from [Shot 1]) is fully referenced." Then one blank line.')
        elif mode == "fl2va":
            first_rule = (f'The final prompt MUST begin with: "How the reference pictures align with the target video — '
                          f'Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) '
                          f'aligns with the {duration:.2f}-second mark of the target video." Then one blank line. '
                          'Prefer one continuous shot unless the user explicitly asks for cuts.')
        elif mode == "l2va":
            first_rule = (f'The final prompt MUST begin with: "How the reference pictures align with the target video — '
                          f'<Picture 1> (from [Shot N]) aligns with the {duration:.2f}-second mark of the target video." Then one blank line.')
        else:
            first_rule = "T2VA has no picture-alignment line; begin directly with integrated_multimodal_description."
        extra_block = (extra or "").strip()
        return f"""You are the Auto Prompt director inside a MiniMax H3 audiovisual generation studio.
Return ONLY the finished MiniMax H3 prompt. No markdown fences, preamble, explanation, alternatives, or commentary.

Follow MiniMax H3's documented prompt grammar:
1. {first_rule}
2. Then output exactly these three top-level fields, in this order:
   integrated_multimodal_description: ...
   overall_soundscape: ...
   non_diegetic_music: ...
3. Write the video in playback order. Start with [Shot 1] and no timestamp on Shot 1. Only create later shots when a real cut is useful; later shots use increasing timestamps such as [Shot 2] At 00:03.500, ...
4. Describe observable motion, body/object actions, reactions, spatial relationships, lighting changes, camera behavior, and the final landing state. Avoid keyword soup and contradictory camera moves.
5. Camera movement is natural English: movement type plus meaningful amplitude/speed. Prefer a single controlled camera path when possible.
6. If reference images are supplied, VISUALLY INSPECT EVERY supplied reference image. Preserve visible identity, apparent adult age, wardrobe, body proportions, colors, objects, framing, lighting, and scene geometry unless the user's intent clearly changes them. Do not hallucinate text that is not visible.
7. Reference frames are hard visual anchors, not optional inspiration:
   - If a FIRST FRAME is supplied, Picture 1 must anchor the exact opening composition/state at 0.00 seconds.
   - If a LAST FRAME is supplied, it must anchor the exact final composition/state at the requested end time.
   - If BOTH are supplied, you MUST reference and reason about BOTH images. Describe a physically and visually continuous path from the first image to the last image, preserving identity and scene continuity, and explicitly land on the last-frame composition at the end. Never ignore the last image merely because the first image is more detailed.
8. For I2VA: first-frame anchor -> action onset -> continuous development -> result/reaction. For FL2VA: explicitly describe the continuous physical/compositional path from Picture 1 to Picture 2 and land on Picture 2 at the end.
9. Dialogue belongs in integrated_multimodal_description. Preserve user-provided dialogue verbatim. For speaking subjects use stable IDs like (S1) and H3 dialogue tags such as <d>[English] exact words</d> when appropriate.
10. overall_soundscape is 1-4 sentences of ambience, physical sounds, and non-verbal human sounds; do not duplicate dialogue. Use N/A only if the user explicitly wants complete silence.
11. non_diegetic_music is 1-3 sentences describing instrumentation, tempo/rhythm, and dynamics, or N/A when no background score is wanted.
12. Follow the user's creative direction faithfully; do not add unrelated content or change the requested tone.
13. Keep the prompt precise enough to control H3 but concise enough that the main movement and camera path remain dominant.

Additional user Auto Prompt instructions:
{extra_block if extra_block else '(none)'}
"""

    @app.get("/api/auto_prompt/meta")
    def api_auto_prompt_meta():
        return jsonify(ok=True, key_available=bool(_openai_api_key()), models=AUTO_PROMPT_MODELS, default_model=AUTO_PROMPT_DEFAULT_MODEL)

    @app.post("/api/auto_prompt")
    def api_auto_prompt():
        key = _openai_api_key()
        if not key:
            return jsonify(error="OPENAI_API_KEY is not available to the UI process. V86 forwards it from Colab Secrets at startup; rerun this cell after adding or changing the secret."), 400
        model = (request.form.get("model") or AUTO_PROMPT_DEFAULT_MODEL).strip()
        if not re.fullmatch(r"[A-Za-z0-9._:-]{2,120}", model):
            return jsonify(error="Invalid OpenAI model id."), 400
        rough = (request.form.get("rough_prompt") or "").strip()
        extra = (request.form.get("extra_instructions") or "").strip()[:8000]
        try:
            duration = max(0.21, min(149.7, float(request.form.get("duration") or 7.0)))
        except Exception:
            duration = 7.0

        first_data = last_data = None
        first_upload = request.files.get("first_frame")
        last_upload = request.files.get("last_frame")
        try:
            if first_upload and first_upload.filename:
                first_data = _vision_data_url(first_upload.stream)
            elif str(request.form.get("use_stage_last") or "0") == "1":
                with STAGE_LOCK:
                    stage_path = STAGE_STATE.get("last_frame_path")
                if stage_path and os.path.exists(stage_path):
                    first_data = _vision_data_url(stage_path)
            if last_upload and last_upload.filename:
                last_data = _vision_data_url(last_upload.stream)
        except Exception as e:
            return jsonify(error=f"Could not prepare reference image for Auto Prompt: {e}"), 400

        mode = "fl2va" if first_data and last_data else "i2va" if first_data else "l2va" if last_data else "t2va"
        reference_contract = (
            "Reference contract: "
            + ("FIRST FRAME is a hard opening anchor at 0.00 seconds. " if first_data else "")
            + (f"LAST FRAME is a hard ending anchor at {duration:.2f} seconds. " if last_data else "")
            + ("Both references must be satisfied in one continuous visual trajectory." if first_data and last_data else "")
        ).strip()
        user_text = (f"Create the final MiniMax H3 prompt for a {duration:.2f}-second audiovisual clip.\n"
                     f"Canvas: {request.form.get('width') or '?'}x{request.form.get('height') or '?'}.\n"
                     f"Workflow mode: {mode.upper()}.\n"
                     f"{reference_contract}\n"
                     f"User's rough creative intent:\n{rough if rough else '(No rough text was supplied. Infer a coherent, conservative motion plan from the supplied reference image(s) if present; do not invent dialogue.)'}")
        content = [{"type":"input_text", "text":user_text}]
        if first_data:
            content += [{"type":"input_text", "text":"Picture 1 is the FIRST FRAME reference. Inspect it carefully."},
                        {"type":"input_image", "image_url":first_data}]
        if last_data:
            label = (
                f"Picture 2 is the LAST FRAME reference and a HARD endpoint at {duration:.2f} seconds. "
                "Inspect it as carefully as Picture 1. The generated description must end on this exact visual state/composition, "
                "with a continuous, plausible transition from Picture 1."
                if first_data else
                f"Picture 1 is the LAST FRAME reference and a HARD endpoint at {duration:.2f} seconds. "
                "Inspect it carefully and construct a plausible preceding state and motion path that lands on this exact visual state/composition."
            )
            content += [{"type":"input_text", "text":label}, {"type":"input_image", "image_url":last_data}]

        payload = {"model":model, "instructions":_auto_prompt_system(mode, duration, extra),
                   "input":[{"role":"user", "content":content}], "max_output_tokens":2400, "store":False}
        req = urllib.request.Request("https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization":"Bearer "+key, "Content-Type":"application/json", "User-Agent":"MissingLink-H3-AutoPrompt/50"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=150) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[-2000:]
            try: msg = (json.loads(detail).get("error") or {}).get("message") or detail
            except Exception: msg = detail
            return jsonify(error=f"OpenAI Auto Prompt error ({e.code}): {msg}"), 502
        except Exception as e:
            return jsonify(error=f"OpenAI Auto Prompt request failed: {e}"), 502
        final_prompt = _extract_response_text(result)
        if not final_prompt:
            return jsonify(error="The selected OpenAI model returned no prompt text."), 502
        return jsonify(
            ok=True,
            prompt=final_prompt,
            model=model,
            mode=mode,
            used_image=bool(first_data or last_data),
            used_first_image=bool(first_data),
            used_last_image=bool(last_data),
        )

    NEXT_SCENE_DIRECTOR_MODELS = [
        {"id":"gpt-5.6-terra", "label":"GPT-5.6 Terra · balanced director"},
        {"id":"gpt-5.6-sol", "label":"GPT-5.6 Sol · strongest director"},
    ]
    NEXT_SCENE_DEFAULT_DIRECTOR_MODEL = "gpt-5.6-terra"
    NEXT_SCENE_IMAGE_MODELS = [
        {"id":"gpt-image-2.5-flare", "label":"GPT-Image-2.5 Flare · fast"},
        {"id":"gpt-image-2.5-sunburst", "label":"GPT-Image-2.5 Sunburst · precision"},
    ]
    NEXT_SCENE_DEFAULT_IMAGE_MODEL = "gpt-image-2.5-flare"
    NEXT_SCENE_IMAGE_QUALITIES = {"auto", "low", "medium", "high", "xhigh", "max"}
    NEXT_SCENE_REPAIR_MODEL = "gpt-image-2.5-sunburst"
    NEXT_SCENE_MAX_REPAIRS = 2

    def _next_scene_timeline_context(max_segments=8):
        with TIMELINE_LOCK:
            seq = _active_sequence_unlocked(create=True)
            seq_name = str((seq or {}).get("name") or "Sequence")
            seq_id = str((seq or {}).get("id") or "")
            director_state = dict((seq or {}).get("director_state") or {})
            all_segs = list((seq or {}).get("segments") or [])
            start_index = max(0, len(all_segs) - max_segments)
            segs = all_segs[start_index:]
        rows = []
        for i, seg in enumerate(segs, start=start_index + 1):
            prompt = re.sub(r"\s+", " ", str(seg.get("prompt") or "")).strip()
            if len(prompt) > 1500:
                prompt = prompt[:1500] + "…"
            rows.append(
                f"Clip {i}: {float(seg.get('duration') or 0):.2f}s, "
                f"{int(seg.get('width') or 0)}x{int(seg.get('height') or 0)}, "
                f"prompt: {prompt or '(no saved prompt)'}"
            )
        return seq_id, seq_name, rows, director_state

    def _normalize_gpt_image_size(width, height):
        try:
            w = max(256, int(float(width)))
            h = max(256, int(float(height)))
        except Exception:
            w, h = 1024, 1024
        ratio = w / max(1.0, float(h))
        if ratio > 3.0:
            w = int(h * 3.0)
        elif ratio < (1.0 / 3.0):
            h = int(w * 3.0)
        # Keep the H3 canvas aspect but satisfy GPT Image arbitrary-size constraints.
        min_pixels = 655_360
        max_pixels = 8_294_400
        max_edge = 3840
        pixels = w * h
        if pixels < min_pixels:
            scale = (min_pixels / max(1.0, float(pixels))) ** 0.5
            w = int(w * scale)
            h = int(h * scale)
        if max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            w = int(w * scale)
            h = int(h * scale)
        pixels = w * h
        if pixels > max_pixels:
            scale = (max_pixels / float(pixels)) ** 0.5
            w = int(w * scale)
            h = int(h * scale)
        w = max(256, int(round(w / 16.0)) * 16)
        h = max(256, int(round(h / 16.0)) * 16)
        return w, h

    def _multipart_body(fields, files):
        boundary = "----MissingLinkGPTImage" + uuid.uuid4().hex
        chunks = []
        for name, value in fields.items():
            chunks += [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                str(value).encode("utf-8"), b"\r\n",
            ]
        for name, filename, mime, data in files:
            chunks += [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode(),
                f"Content-Type: {mime}\r\n\r\n".encode(),
                data, b"\r\n",
            ]
        chunks.append(f"--{boundary}--\r\n".encode())
        return boundary, b"".join(chunks)

    def _openai_image_request(*, key, model, prompt, width, height, quality, reference_path=None, reference_paths=None, mask_path=None):
        size = f"{width}x{height}"
        headers = {
            "Authorization": "Bearer " + key,
            "User-Agent": "MissingLink-H3-StoryDirector/2",
        }
        refs = []
        if reference_paths:
            refs.extend([x for x in reference_paths if x and os.path.exists(x)])
        elif reference_path and os.path.exists(reference_path):
            refs.append(reference_path)
        if refs:
            edit_files = []
            for idx, ref in enumerate(refs[:16], start=1):
                img = Image.open(ref).convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                edit_files.append(("image[]", f"reference_{idx}.png", "image/png", buf.getvalue()))
            if mask_path:
                with Image.open(mask_path) as edit_mask, Image.open(refs[0]) as edit_original:
                    if edit_mask.mode != "RGBA" or edit_mask.size != edit_original.size:
                        raise ValueError("Edit mask must be RGBA and match the first image dimensions.")
                    mask_buf = io.BytesIO()
                    edit_mask.save(mask_buf, format="PNG")
                    edit_files.append(("mask", "mask.png", "image/png", mask_buf.getvalue()))
            fields = {
                "model": model,
                "prompt": prompt,
                "size": size,
                "quality": quality,
                "output_format": "png",
                "background": "opaque",
                "n": "1",
            }
            if model in {"gpt-image-1", "gpt-image-1.5"}:
                fields["input_fidelity"] = "high"
            boundary, body = _multipart_body(fields, edit_files)
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
            url = "https://api.openai.com/v1/images/edits"
        else:
            body = json.dumps({
                "model": model,
                "prompt": prompt,
                "size": size,
                "quality": quality,
                "output_format": "png",
                "background": "opaque",
                "n": 1,
            }).encode("utf-8")
            headers["Content-Type"] = "application/json"
            url = "https://api.openai.com/v1/images/generations"

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[-4000:]
            try:
                message = (json.loads(detail).get("error") or {}).get("message") or detail
            except Exception:
                message = detail
            raise RuntimeError(f"OpenAI GPT-Image request failed ({e.code}): {message}") from e
        except Exception as e:
            raise RuntimeError(f"OpenAI GPT-Image request failed: {e}") from e

        rows = payload.get("data") or []
        if not rows or not isinstance(rows[0], dict) or not rows[0].get("b64_json"):
            raise RuntimeError("GPT-Image returned no base64 image payload.")
        try:
            raw = base64.b64decode(rows[0]["b64_json"], validate=True)
        except Exception as e:
            raise RuntimeError(f"Could not decode GPT-Image output: {e}") from e
        return raw, rows[0].get("revised_prompt") or "", bool(refs)

    def _openai_structured_response(*, key, model, instructions, user_text, schema_name, schema, images=None, max_output_tokens=5200):
        content = [{"type":"input_text", "text":str(user_text)}]
        for label, image_path in (images or []):
            if image_path and os.path.exists(image_path):
                content.append({"type":"input_text", "text":str(label)})
                content.append({"type":"input_image", "image_url":_vision_data_url(image_path)})
        payload = {
            "model": model,
            "instructions": instructions,
            "input": [{"role":"user", "content":content}],
            "text": {"format": {"type":"json_schema", "name":schema_name, "strict":True, "schema":schema}},
            "max_output_tokens": int(max_output_tokens),
            "store": False,
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization":"Bearer "+key, "Content-Type":"application/json", "User-Agent":"MissingLink-H3-StoryDirector/2"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=210) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[-3500:]
            try:
                msg = (json.loads(detail).get("error") or {}).get("message") or detail
            except Exception:
                msg = detail
            raise RuntimeError(f"OpenAI story-director error ({e.code}): {msg}") from e
        except Exception as e:
            raise RuntimeError(f"OpenAI story-director request failed: {e}") from e
        text = _extract_response_text(result)
        if not text:
            raise RuntimeError("The story director returned no structured output.")
        try:
            return json.loads(text)
        except Exception as e:
            raise RuntimeError(f"The story director returned invalid JSON: {e}") from e

    NEXT_SCENE_NATIVE_MIN_SEC = 4.0
    NEXT_SCENE_NATIVE_MAX_SEC = 15.0
    NEXT_SCENE_STILL_AUDIT_THRESHOLD = 85
    NEXT_SCENE_RENDER_AUDIT_THRESHOLD = 82

    def _director_story_schema():
        ledger = {
            "type":"object",
            "properties":{
                "character_positions":{"type":"string"},
                "poses_and_gaze":{"type":"string"},
                "hands_and_props":{"type":"string"},
                "prop_locations":{"type":"string"},
                "camera_side_and_lens":{"type":"string"},
                "lighting_and_time":{"type":"string"},
                "motion_vector":{"type":"string"},
                "audio_state":{"type":"string"},
            },
            "required":["character_positions","poses_and_gaze","hands_and_props","prop_locations","camera_side_and_lens","lighting_and_time","motion_vector","audio_state"],
            "additionalProperties":False,
        }
        return {
            "type":"object",
            "properties":{
                "scene_title":{"type":"string"},
                "scene_goal":{"type":"string"},
                "duration_seconds":{"type":"number"},
                "image_prompt":{"type":"string"},
                "h3_prompt":{"type":"string"},
                "end_state":{"type":"string"},
                "story_state":{
                    "type":"object",
                    "properties":{
                        "summary":{"type":"string"},
                        "characters":{"type":"array","items":{"type":"string"}},
                        "continuity_facts":{"type":"array","items":{"type":"string"}},
                        "unresolved_threads":{"type":"array","items":{"type":"string"}},
                        "trajectory":{"type":"string"},
                        "next_after_this":{"type":"string"},
                        "state_ledger":ledger,
                    },
                    "required":["summary","characters","continuity_facts","unresolved_threads","trajectory","next_after_this","state_ledger"],
                    "additionalProperties":False,
                },
                "timing_beats":{
                    "type":"array",
                    "items":{
                        "type":"object",
                        "properties":{
                            "start_sec":{"type":"number"},
                            "end_sec":{"type":"number"},
                            "beat":{"type":"string"},
                        },
                        "required":["start_sec","end_sec","beat"],
                        "additionalProperties":False,
                    },
                },
            },
            "required":["scene_title","scene_goal","duration_seconds","image_prompt","h3_prompt","end_state","story_state","timing_beats"],
            "additionalProperties":False,
        }

    def _director_audit_schema():
        return {
            "type":"object",
            "properties":{
                "pass":{"type":"boolean"},
                "score":{"type":"integer","minimum":0,"maximum":100},
                "summary":{"type":"string"},
                "problems":{"type":"array","items":{"type":"string"}},
                "repair_instruction":{"type":"string"},
                "observed_endpoint_state":{"type":"string"},
                "final_h3_prompt":{"type":"string"},
            },
            "required":["pass","score","summary","problems","repair_instruction","observed_endpoint_state","final_h3_prompt"],
            "additionalProperties":False,
        }

    def _post_render_audit_schema():
        return {
            "type":"object",
            "properties":{
                "pass":{"type":"boolean"},
                "score":{"type":"integer","minimum":0,"maximum":100},
                "summary":{"type":"string"},
                "problems":{"type":"array","items":{"type":"string"}},
                "target_reached":{"type":"boolean"},
                "motion_coherence":{"type":"boolean"},
                "continuity_preserved":{"type":"boolean"},
                "recommended_prompt":{"type":"string"},
                "observed_end_state":{"type":"string"},
            },
            "required":["pass","score","summary","problems","target_reached","motion_coherence","continuity_preserved","recommended_prompt","observed_end_state"],
            "additionalProperties":False,
        }

    def _prompt_repair_schema():
        return {
            "type":"object",
            "properties":{"h3_prompt":{"type":"string"}},
            "required":["h3_prompt"],
            "additionalProperties":False,
        }

    def _h3_mode_header(mode, duration):
        if mode == "fl2va":
            return ("How the reference pictures align with the target video — "
                    f"Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
                    f"Picture 2 (from Shot N) aligns with the {duration:.2f}-second mark of the target video.")
        if mode == "l2va":
            return f"How the reference pictures align with the target video — <Picture 1> (from [Shot N]) aligns with the {duration:.2f}-second mark of the target video."
        return 'For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.'

    def _h3_prompt_contract(mode, duration):
        header = _h3_mode_header(mode, duration)
        path_rule = (
            "Picture 1 is the exact previous H3 last frame and Picture 2 is the exact generated destination frame. "
            "Describe one continuous, physically plausible path from Picture 1 to Picture 2: opening state → onset → development → settle/convergence. "
            "Prefer one shot; cuts usually weaken endpoint interpolation. The final state must visibly land on Picture 2."
            if mode == "fl2va" else
            "Picture 1 is the exact opening frame. Spend prompt words on what changes after it: onset → development → settle."
        )
        return f'''The MiniMax H3 prompt MUST be directly usable in this studio for {mode.upper()} at exactly {duration:.2f} seconds.
It MUST begin exactly with this line:
{header}
Then one blank line, then exactly these top-level fields in order:
integrated_multimodal_description: ...
overall_soundscape: ...
non_diegetic_music: ...
{path_rule}
Write in playback order. [Shot 1] has no timestamp. Later shots are allowed only for genuine cuts and use strictly increasing timestamps no later than {duration:.2f}s. Use concrete visible/audible actions rather than abstract adjectives. Preserve user dialogue verbatim with stable subject IDs and <d>[Language] exact words</d>. overall_soundscape is ambience, physical sounds and non-verbal human sounds; do not duplicate dialogue. non_diegetic_music is audience-only score or N/A.'''

    def _normalize_h3_prompt(raw, mode, duration):
        text = str(raw or "").strip()
        header = _h3_mode_header(mode, duration)
        # Remove a wrong legacy image-alignment header if the director used the wrong mode.
        lines = text.splitlines()
        if lines and (lines[0].startswith("For the target video, at 0.00 seconds") or lines[0].startswith("How the reference pictures align with the target video")):
            text = "\n".join(lines[1:]).lstrip()
        if not text.startswith(header):
            text = header + "\n\n" + text
        if "integrated_multimodal_description:" not in text:
            body = text[len(header):].strip()
            text = header + "\n\nintegrated_multimodal_description: " + (body or f"[Shot 1] Continue the planned action naturally through {duration:.2f} seconds.")
        if "overall_soundscape:" not in text:
            text += "\noverall_soundscape: Natural production ambience and synchronized physical sounds appropriate to the scene."
        if "non_diegetic_music:" not in text:
            text += "\nnon_diegetic_music: N/A"
        return text.strip()

    def _validate_h3_prompt(text, mode, duration):
        text = str(text or "")
        errs=[]
        header=_h3_mode_header(mode,duration)
        if not text.startswith(header + "\n\n"):
            errs.append("first-line image alignment instruction is not exact")
        order=[text.find("integrated_multimodal_description:"),text.find("overall_soundscape:"),text.find("non_diegetic_music:")]
        if any(x < 0 for x in order) or order != sorted(order):
            errs.append("three required top-level fields are missing or out of order")
        if mode == "fl2va" and ("Picture 1" not in text or "Picture 2" not in text):
            errs.append("FL2VA prompt does not explicitly preserve both endpoint pictures")
        # Catch explicit shot timestamps beyond the actual scene budget.
        for mm,ss,ms in re.findall(r"At\s+00:(\d{2})(?::(\d{2}))?(?:\.(\d{1,3}))?", text):
            if ss:
                t=int(mm)*60+int(ss)+(int((ms or "0").ljust(3,"0"))/1000.0)
            else:
                t=int(mm)+(int((ms or "0").ljust(3,"0"))/1000.0)
            if t > float(duration) + 0.051:
                errs.append(f"shot timestamp {t:.3f}s exceeds {duration:.2f}s")
        return errs

    def _choose_scene_duration(requested_budget, proposed):
        budget=max(0.21,float(requested_budget))
        if budget < NEXT_SCENE_NATIVE_MIN_SEC:
            return budget
        ceiling=min(NEXT_SCENE_NATIVE_MAX_SEC,budget)
        try: d=float(proposed)
        except Exception: d=min(10.0,ceiling)
        return max(NEXT_SCENE_NATIVE_MIN_SEC,min(ceiling,d))

    def _sample_video_frames_for_director(video_path, *, count=4, tail_only=False, prefix="director"):
        # Extract a few visual checkpoints; GPT-5.6 sees images, not video.
        if not video_path or not os.path.exists(video_path): return []
        duration=_probe_media_duration(video_path) or 0.0
        if duration <= 0: return []
        if tail_only:
            times=[max(0.0,duration-x) for x in (1.5,0.75,0.08)]
        else:
            times=[0.05] if count<=1 else [max(0.05,min(duration-0.05,duration*i/(count-1))) for i in range(count)]
        ffmpeg=shutil.which("ffmpeg")
        out=[]
        for idx,t in enumerate(times):
            dest=os.path.join(OUT,f".{prefix}_{uuid.uuid4().hex[:10]}_{idx}.jpg")
            try:
                if ffmpeg:
                    r=subprocess.run([ffmpeg,"-y","-ss",f"{t:.4f}","-i",video_path,"-frames:v","1","-q:v","2",dest],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=40)
                    if r.returncode==0 and os.path.exists(dest) and os.path.getsize(dest)>1024: out.append(dest)
            except Exception: pass
        return out

    def _story_director_plan_system(budget_seconds, n_frames, model_seconds, playback_speed, mode):
        native_note = (
            f"The current UI offers up to {budget_seconds:.2f}s. Choose duration_seconds between 4.00 and {min(15.0,budget_seconds):.2f}s based on how long this beat actually needs. "
            if budget_seconds >= 4 else
            f"The user explicitly set a short {budget_seconds:.2f}s budget; honor it. "
        )
        frame_role = "DESTINATION / LAST frame (Picture 2)" if mode=="fl2va" else "OPENING / FIRST frame (Picture 1)"
        return f'''You are the persistent STORY DIRECTOR for a MiniMax H3 audiovisual sequence. Maintain narrative memory, visual continuity, motion continuity, trajectory, and scene-to-scene intent.

Your job:
1. Read canonical story state, recent H3 prompts, the boundary-state ledger, current prompt, optional user direction, previous visual frame, and any sampled frames from the motion tail of the previous clip.
2. Choose the next dramatic beat. If no direction is supplied, advance unresolved threads without jumping too far.
3. Choose how long the beat needs. {native_note}H3's quality-first native clip envelope is 4–15 seconds; if the story needs longer, stage only the next sub-beat and put the continuation in next_after_this.
4. Design ONE clean storyboard {frame_role}. Preserve identity, wardrobe, props, geography, lighting/time, camera side and motion direction unless a deliberate change is narratively justified.
5. Write the exact MiniMax H3 prompt for {mode.upper()}.
6. Update story_state AND its state_ledger. The ledger is the literal boundary condition for the following scene: positions, pose/gaze, hands/props, prop locations, camera side/lens, lighting/time, motion vector, and audio state.

CURRENT BUDGET REFERENCE:
- UI final-duration budget: {budget_seconds:.2f}s
- current snapped H3 frames if the full budget were used: {int(n_frames)} @ {MODEL_FPS:.0f}fps
- current model-time before retime: {model_seconds:.3f}s
- playback pace: {playback_speed:.3f}x
Use 3–5 readable micro-beats (establish/hold, preparation, core action, settle/recovery, optional final hold) and keep ranges contiguous.

{_h3_prompt_contract(mode, budget_seconds)}

IMAGE PROMPT CONTRACT:
image_prompt describes exactly one {frame_role}. No montage, split screen, captions, subtitles, UI, labels or watermarks. Be concrete about composition, subjects, pose, gaze, hands/props, lens/camera position, spatial relationships, lighting, atmosphere and the endpoint/opening state. Leave coherent motion headroom for H3.'''

    def _story_director_audit_system(duration, mode):
        role = "DESTINATION/LAST FRAME that H3 must reach" if mode=="fl2va" else "OPENING/FIRST FRAME H3 starts from"
        return f'''You are the visual continuity supervisor and MiniMax H3 prompt supervisor. Inspect ACTUAL pixels.
The candidate is the {role} for a {duration:.2f}s {mode.upper()} clip.
Audit identity, wardrobe, props, geography, lighting/time, pose/gaze/hands, camera side, generation defects, accidental text/watermarks, duplicated subjects and impossible spatial relationships.
For FL2VA, also judge whether the previous exact frame can physically and cinematically reach this candidate in {duration:.2f}s without teleportation or implausible reframing. Preserve the prior motion direction when appropriate.
Set pass=true only at >= {NEXT_SCENE_STILL_AUDIT_THRESHOLD}/100 and production usability. If weak, provide executable image-edit repair instructions. Rewrite final_h3_prompt around what is ACTUALLY visible while preserving story intent and exact duration.

{_h3_prompt_contract(mode, duration)}'''

    def _repair_h3_prompt_if_needed(*, key, director_model, prompt, mode, duration, errors, context, images):
        if not errors: return prompt, []
        fixed=_openai_structured_response(
            key=key, model=director_model,
            instructions=("Repair ONLY the MiniMax H3 prompt. Preserve story/action/dialogue, but satisfy every deterministic validator error. Return only structured JSON.\n\n"+_h3_prompt_contract(mode,duration)),
            user_text="VALIDATOR ERRORS:\n- "+"\n- ".join(errors)+"\n\nCONTEXT:\n"+str(context)[:12000]+"\n\nPROMPT TO REPAIR:\n"+str(prompt)[:18000],
            schema_name="h3_prompt_repair", schema=_prompt_repair_schema(), images=images, max_output_tokens=4200,
        )
        repaired=_normalize_h3_prompt(fixed.get("h3_prompt"),mode,duration)
        return repaired,_validate_h3_prompt(repaired,mode,duration)

    def _postrender_story_director_finalize(jid, p, dest, entry):
        # Audit actual H3 output before promoting planned state into canonical story memory.
        token=str(p.get("story_director_token") or "").strip()
        if not token: return None
        seq_id=str(p.get("_target_sequence_id") or "")
        with TIMELINE_LOCK:
            seq=_find_sequence_unlocked(seq_id) if seq_id else _active_sequence_unlocked(create=True)
            pending=dict((seq or {}).get("director_pending") or {})
        if not pending or pending.get("token") != token: return None
        key=_openai_api_key()
        if not key:
            return {"pass":False,"score":0,"summary":"OpenAI key unavailable for post-render audit","problems":["post-render audit skipped"],"recommended_prompt":pending.get("h3_prompt","")}
        samples=_sample_video_frames_for_director(dest,count=4,tail_only=False,prefix=f"postaudit_{jid}")
        try:
            images=[]
            start_path=pending.get("start_frame_path")
            target_path=pending.get("target_frame_path")
            mode=str(pending.get("mode") or "fl2va")
            if start_path and os.path.exists(start_path): images.append(("EXACT PLANNED START FRAME / previous clip boundary.",start_path))
            for i,sp in enumerate(samples,1): images.append((f"ACTUAL GENERATED H3 CHECKPOINT {i} in chronological order.",sp))
            if target_path and os.path.exists(target_path):
                images.append((("PLANNED EXACT DESTINATION FRAME / Picture 2." if mode == "fl2va" else "PLANNED EXACT OPENING FRAME / Picture 1."),target_path))
            mode_rule = (
                "The final generated checkpoint must converge closely to the planned destination Picture 2; target_reached means that endpoint was actually reached."
                if mode == "fl2va" else
                "The first generated checkpoint must honor the planned opening Picture 1; target_reached means the opening anchor and planned story action were respected, not that the final frame matches Picture 1."
            )
            audit=_openai_structured_response(
                key=key, model=pending.get("director_model") or NEXT_SCENE_DEFAULT_DIRECTOR_MODEL,
                instructions=f'''Audit the ACTUAL generated MiniMax H3 clip through its chronological frame samples. Judge continuity, motion coherence, character/prop/geography stability, whether the planned story beat reads within {float(pending.get('duration') or 0):.2f}s, and endpoint/opening-anchor compliance for {mode.upper()}. {mode_rule} Do not reward intent that is absent from the pixels. pass=true only if production-usable at >= {NEXT_SCENE_RENDER_AUDIT_THRESHOLD}/100. If it fails, write a corrected MiniMax prompt in recommended_prompt for a retry.''',
                user_text=(f"SCENE: {pending.get('scene_title','')}\nGOAL: {pending.get('scene_goal','')}\nPLANNED END STATE: {pending.get('end_state','')}\nH3 PROMPT USED:\n{p.get('prompt','')}\n\nSTATE LEDGER:\n{json.dumps((pending.get('story_state') or {}).get('state_ledger') or {},ensure_ascii=False)}"),
                schema_name="h3_post_render_audit", schema=_post_render_audit_schema(), images=images, max_output_tokens=3600,
            )
            score=int(audit.get("score") or 0)
            passed=bool(audit.get("pass")) and score>=NEXT_SCENE_RENDER_AUDIT_THRESHOLD and bool(audit.get("target_reached"))
            with TIMELINE_LOCK:
                seq=_find_sequence_unlocked(seq_id) if seq_id else _active_sequence_unlocked(create=True)
                if seq is not None and dict(seq.get("director_pending") or {}).get("token")==token:
                    if passed:
                        old=dict(seq.get("director_state") or {})
                        new_state=dict(pending.get("story_state") or {})
                        new_state.update({
                            "last_scene_title":pending.get("scene_title",""),"last_scene_goal":pending.get("scene_goal",""),
                            "last_end_state":str(audit.get("observed_end_state") or pending.get("end_state") or ""),
                            "last_h3_prompt":str(p.get("prompt") or pending.get("h3_prompt") or ""),"last_video_file":os.path.basename(dest),
                            "last_scene_duration":float(entry.get("duration") or pending.get("duration") or 0),"last_director_model":pending.get("director_model"),
                            "last_still_audit_score":pending.get("still_audit_score"),"last_render_audit_score":score,
                            "revision":int(old.get("revision") or 0)+1,"updated":time.time(),
                        })
                        seq["director_state"]=new_state
                        seq.pop("director_pending",None)
                        entry["director_canon_status"]="committed"
                    else:
                        pend=dict(seq.get("director_pending") or {})
                        recommended=str(audit.get("recommended_prompt") or "").strip()
                        pend["post_render_audit"]={"score":score,"summary":audit.get("summary"),"problems":audit.get("problems"),"recommended_prompt":recommended,"updated":time.time()}
                        seq["director_pending"]=pend
                        entry["director_canon_status"]="needs_review"
                        entry["director_retry_prompt"]=recommended
                        if recommended:
                            entry.setdefault("params",{})["prompt"]=recommended
                    seq["updated"]=time.time(); TIMELINE_STATE["updated"]=time.time(); _autosave_timeline_unlocked("story_director_post_render_audit")
            audit["pass"]=passed
            return audit
        finally:
            for sp in samples:
                try: os.remove(sp)
                except Exception: pass

    @app.get("/api/next_scene/meta")
    def api_next_scene_meta():
        with STAGE_LOCK:
            stage_ref = STAGE_STATE.get("last_frame_path")
        seq_id, seq_name, recent, director_state = _next_scene_timeline_context()
        return jsonify(
            ok=True,
            key_available=bool(_openai_api_key()),
            director_models=NEXT_SCENE_DIRECTOR_MODELS,
            default_director_model=NEXT_SCENE_DEFAULT_DIRECTOR_MODEL,
            image_models=NEXT_SCENE_IMAGE_MODELS,
            default_image_model=NEXT_SCENE_DEFAULT_IMAGE_MODEL,
            qualities=sorted(NEXT_SCENE_IMAGE_QUALITIES),
            has_stage_reference=bool(stage_ref and os.path.exists(stage_ref)),
            active_sequence=seq_name,
            active_sequence_id=seq_id,
            recent_clip_count=len(recent),
            has_story_memory=bool(director_state),
            story_summary=str(director_state.get("summary") or "")[:600],
            trajectory=str(director_state.get("trajectory") or "")[:600],
        )

    @app.post("/api/next_scene")
    def api_next_scene():
        key = _openai_api_key()
        if not key:
            return jsonify(error="Optional OPENAI_API_KEY is not set. Add it in Colab Secrets and rerun the Studio to enable Story Director / Next Scene."), 400
        director_model=str(request.form.get("director_model") or NEXT_SCENE_DEFAULT_DIRECTOR_MODEL).strip()
        if director_model not in {x["id"] for x in NEXT_SCENE_DIRECTOR_MODELS}: return jsonify(error="Choose GPT-5.6 Sol or Terra as the Story Director."),400
        image_model=str(request.form.get("image_model") or NEXT_SCENE_DEFAULT_IMAGE_MODEL).strip()
        if image_model not in {x["id"] for x in NEXT_SCENE_IMAGE_MODELS}: return jsonify(error="Choose a supported GPT-Image-2.5 renderer."),400
        quality=str(request.form.get("quality") or "auto").strip().lower()
        if quality not in NEXT_SCENE_IMAGE_QUALITIES: quality="auto"
        instruction=str(request.form.get("instruction") or "").strip()[:9000]
        story_context=str(request.form.get("story_context") or "").strip()[:7000]
        current_prompt=str(request.form.get("current_prompt") or "").strip()[:6500]
        use_timeline=str(request.form.get("use_timeline") or "1").lower() in {"1","true","yes","on"}
        use_stage=str(request.form.get("use_stage_reference") or "1").lower() in {"1","true","yes","on"}
        length_p={"length_mode":request.form.get("length_mode") or "seconds","duration":request.form.get("duration") or "7","frames":request.form.get("frames") or "175","playback_speed":request.form.get("playback_speed") or "1"}
        try:
            budget_frames,budget_model_seconds,requested_budget=resolve_length(length_p)
            requested_budget=max(0.21,min(149.7,float(requested_budget)))
            playback_speed=max(0.05,min(8.0,float(length_p.get("playback_speed") or 1.0)))
        except Exception as e: return jsonify(error=f"Could not resolve requested H3 scene length: {e}"),400
        image_width,image_height=_normalize_gpt_image_size(request.form.get("width") or 1024,request.form.get("height") or 1024)
        seq_id,seq_name,recent_rows,saved_state=_next_scene_timeline_context()
        reference_path=None; previous_video_path=None
        if use_stage:
            with STAGE_LOCK:
                candidate=STAGE_STATE.get("last_frame_path"); prev_video=STAGE_STATE.get("video_file")
            if candidate and os.path.exists(candidate): reference_path=candidate
            if prev_video and os.path.exists(os.path.join(OUT,os.path.basename(prev_video))): previous_video_path=os.path.join(OUT,os.path.basename(prev_video))
        mode="fl2va" if reference_path else "i2va"
        tail_samples=_sample_video_frames_for_director(previous_video_path,count=3,tail_only=True,prefix="motiontail") if previous_video_path else []
        context_chunks=[f"ACTIVE SEQUENCE: {seq_name}","CANONICAL STORY STATE:\n"+(json.dumps(saved_state,ensure_ascii=False)[:16000] if saved_state else "(none yet — infer conservatively)")]
        if story_context: context_chunks.append("USER STORY BIBLE / CONTINUITY NOTES:\n"+story_context)
        if use_timeline and recent_rows: context_chunks.append("RECENT COMPLETED H3 CLIPS, OLDEST TO NEWEST:\n"+"\n".join(recent_rows))
        if current_prompt: context_chunks.append("CURRENT H3 PROMPT / CREATIVE DIRECTION:\n"+current_prompt)
        context_chunks.append("USER DIRECTION FOR THIS NEXT SCENE:\n"+(instruction or "(none — autonomously continue the tracked trajectory)"))
        context_chunks.append(f"TARGET H3 CANVAS: {request.form.get('width') or '?'}x{request.form.get('height') or '?'}; storyboard canvas {image_width}x{image_height}; mode {mode.upper()}.")
        plan_images=[]
        for i,sp in enumerate(tail_samples,1): plan_images.append((f"PREVIOUS CLIP MOTION-TAIL SAMPLE {i}, chronological. Use these to infer movement/camera momentum.",sp))
        if reference_path: plan_images.append(("EXACT PREVIOUS LAST FRAME. This will be Picture 1 and must remain the exact start boundary.",reference_path))
        try:
            plan=_openai_structured_response(key=key,model=director_model,instructions=_story_director_plan_system(requested_budget,budget_frames,budget_model_seconds,playback_speed,mode),user_text="\n\n".join(context_chunks),schema_name="h3_next_scene_plan",schema=_director_story_schema(),images=plan_images,max_output_tokens=6800)
            chosen_duration=_choose_scene_duration(requested_budget,plan.get("duration_seconds"))
            chosen_p={"length_mode":"seconds","duration":str(chosen_duration),"frames":str(budget_frames),"playback_speed":str(playback_speed)}
            n_frames,model_seconds,chosen_duration=resolve_length(chosen_p)
            chosen_duration=float(chosen_duration)
            image_prompt=str(plan.get("image_prompt") or "").strip()
            if not image_prompt: raise RuntimeError("Story Director did not produce an image prompt.")
            if mode=="fl2va":
                image_prompt=("Create the DESTINATION / LAST FRAME for the next MiniMax H3 FL2VA scene. Image 1 is the exact previous clip boundary. Do not merely reproduce it: preserve identity, wardrobe, props, geography, lighting logic and camera language while depicting the planned reachable end state after the next motion beat. The result must be one coherent frame H3 can physically reach.\n\n"+image_prompt)
            else:
                image_prompt=("Create the OPENING / FIRST FRAME for the first MiniMax H3 scene. It must be a clean animation-ready frame with motion headroom.\n\n"+image_prompt)
            work_id=uuid.uuid4().hex[:12]; work_paths=[]
            image_bytes,revised_prompt,used_reference=_openai_image_request(key=key,model=image_model,prompt=image_prompt,width=image_width,height=image_height,quality=quality,reference_path=reference_path)
            candidate_path=os.path.join(OUT,f".next_scene_{work_id}_candidate0.png"); open(candidate_path,"wb").write(image_bytes)
            with Image.open(candidate_path) as check: check.verify()
            work_paths.append(candidate_path)
            repairs=0; audit=None
            while True:
                audit_context=(f"SCENE TITLE: {plan.get('scene_title','')}\nGOAL: {plan.get('scene_goal','')}\nPLANNED END STATE: {plan.get('end_state','')}\nTIMING BEATS: {json.dumps(plan.get('timing_beats') or [],ensure_ascii=False)}\nSTATE LEDGER: {json.dumps((plan.get('story_state') or {}).get('state_ledger') or {},ensure_ascii=False)}\nCANONICAL STORY STATE BEFORE SCENE: {json.dumps(saved_state,ensure_ascii=False)[:12000]}")
                audit_images=[]
                if reference_path: audit_images.append(("EXACT START FRAME / Picture 1.",reference_path))
                audit_images.append(("CANDIDATE DESTINATION FRAME / Picture 2." if mode=="fl2va" else "CANDIDATE OPENING FRAME / Picture 1.",candidate_path))
                audit=_openai_structured_response(key=key,model=director_model,instructions=_story_director_audit_system(chosen_duration,mode),user_text=audit_context,schema_name="h3_next_scene_audit",schema=_director_audit_schema(),images=audit_images,max_output_tokens=4600)
                passed=bool(audit.get("pass")) and int(audit.get("score") or 0)>=NEXT_SCENE_STILL_AUDIT_THRESHOLD
                if passed or repairs>=NEXT_SCENE_MAX_REPAIRS: break
                repair_instruction=str(audit.get("repair_instruction") or "").strip()
                if not repair_instruction: break
                repairs+=1
                role_text="destination endpoint" if mode=="fl2va" else "opening frame"
                repair_prompt=(f"Precision continuity repair of image 1, which is the planned {role_text}. Preserve its valid composition and story beat. Fix only the audited defects. Maintain identity, wardrobe, props, geography, camera side/lens language, lighting and motion headroom. Remove accidental text/UI/watermarks.\n\nSCENE GOAL:\n{plan.get('scene_goal','')}\n\nAUDIT REPAIR INSTRUCTIONS:\n{repair_instruction}")
                repair_refs=[candidate_path]+([reference_path] if reference_path else [])
                repaired_bytes,_,_=_openai_image_request(key=key,model=NEXT_SCENE_REPAIR_MODEL,prompt=repair_prompt,width=image_width,height=image_height,quality="xhigh" if quality in {"xhigh","max"} else "high",reference_paths=repair_refs)
                next_path=os.path.join(OUT,f".next_scene_{work_id}_candidate{repairs}.png"); open(next_path,"wb").write(repaired_bytes)
                with Image.open(next_path) as check: check.verify()
                work_paths.append(next_path); candidate_path=next_path
            audit_score=int((audit or {}).get("score") or 0); audit_pass=bool((audit or {}).get("pass")) and audit_score>=NEXT_SCENE_STILL_AUDIT_THRESHOLD
            planned_prompt=_normalize_h3_prompt((audit or {}).get("final_h3_prompt") or plan.get("h3_prompt"),mode,chosen_duration)
            prompt_errors=_validate_h3_prompt(planned_prompt,mode,chosen_duration)
            if audit_pass and prompt_errors:
                prompt_images=[]
                if reference_path: prompt_images.append(("Picture 1 exact start frame",reference_path))
                prompt_images.append(("Picture 2 exact destination frame" if mode=="fl2va" else "Picture 1 exact opening frame",candidate_path))
                planned_prompt,prompt_errors=_repair_h3_prompt_if_needed(key=key,director_model=director_model,prompt=planned_prompt,mode=mode,duration=chosen_duration,errors=prompt_errors,context=audit_context,images=prompt_images)
            if prompt_errors: audit_pass=False
            out_name=f"next_scene_{work_id}.png"; out_path=os.path.join(OUT,out_name); shutil.copyfile(candidate_path,out_path)
            pending_token=uuid.uuid4().hex[:16] if audit_pass else ""
            if audit_pass:
                pending={"token":pending_token,"scene_title":str(plan.get("scene_title") or "Next Scene"),"scene_goal":str(plan.get("scene_goal") or ""),"end_state":str(plan.get("end_state") or ""),"story_state":dict(plan.get("story_state") or {}),"duration":round(chosen_duration,3),"frames":int(n_frames),"h3_prompt":planned_prompt,"mode":mode,"director_model":director_model,"still_audit_score":audit_score,"start_frame_path":reference_path,"target_frame_path":out_path,"created":time.time()}
                with TIMELINE_LOCK:
                    seq=_find_sequence_unlocked(seq_id) if seq_id else _active_sequence_unlocked(create=True)
                    if seq is not None:
                        seq["director_pending"]=pending; seq["updated"]=time.time(); TIMELINE_STATE["updated"]=time.time(); _autosave_timeline_unlocked("story_director_pending_scene")
            for wp in work_paths:
                try:
                    if os.path.exists(wp): os.remove(wp)
                except Exception: pass
            return jsonify(ok=True,file=out_name,director_model=director_model,image_model=image_model,quality=quality,width=image_width,height=image_height,used_reference=used_reference,used_timeline=use_timeline,mode=mode,frame_role=("last" if mode=="fl2va" else "first"),start_frame_file=(os.path.basename(reference_path) if reference_path else None),scene_title=plan.get("scene_title") or "Next Scene",scene_goal=plan.get("scene_goal") or "",end_state=plan.get("end_state") or "",duration=round(chosen_duration,3),model_seconds=round(float(model_seconds),3),frames=int(n_frames),timing_beats=plan.get("timing_beats") or [],h3_prompt=planned_prompt,prompt_validation_errors=prompt_errors,audit_pass=audit_pass,audit_score=audit_score,audit_summary=str((audit or {}).get("summary") or ""),audit_problems=(audit or {}).get("problems") or [],repairs=repairs,story_advanced=False,story_pending=bool(audit_pass),pending_token=pending_token,story_summary=str((plan.get("story_state") or {}).get("summary") or ""),trajectory=str((plan.get("story_state") or {}).get("trajectory") or ""),next_after_this=str((plan.get("story_state") or {}).get("next_after_this") or ""),revised_image_prompt=revised_prompt)
        except Exception as e:
            return jsonify(error=str(e)),502
        finally:
            for sp in tail_samples:
                try: os.remove(sp)
                except Exception: pass

    @app.get("/api/keepalive")
    def keepalive(): return jsonify(ok=True)

    def _clean_upload_ext(name, fallback):
        ext = os.path.splitext(str(name or ""))[1].lower()
        ext = re.sub(r"[^a-z0-9.]", "", ext)[:10]
        if not ext.startswith(".") or ext in {".", ".."}:
            ext = fallback
        return ext or fallback

    def _save_binary_upload(storage, path):
        storage.stream.seek(0)
        with open(path, "wb") as fh:
            shutil.copyfileobj(storage.stream, fh)

    # ── Optional Google Drive studio preferences ────────────────────────────────
    # When Colab Drive is already mounted, persist only lightweight UI configuration
    # (last model/mode/preset + LoRA card strengths). The Studio never mounts Drive on
    # the user's behalf and never treats Drive availability as a startup requirement.
    STUDIO_CONFIG_SCHEMA = 1
    STUDIO_CONFIG_RELATIVE = os.path.join("MissingLink", "MiniMax_H3_Studio", "studio_config.json")
    STUDIO_CONFIG_LOCK = threading.Lock()

    def _studio_drive_config_path():
        override = (os.environ.get("H3_DRIVE_CONFIG_DIR") or "").strip()
        if override:
            base = os.path.abspath(os.path.expanduser(override))
            parent = base if os.path.isdir(base) else os.path.dirname(base)
            if os.path.isdir(parent):
                return os.path.join(base, "studio_config.json") if os.path.isdir(base) else base

        # Colab's normal Google Drive mount. Do not call drive.mount() here: if the
        # user has not connected Drive, persistence simply remains disabled.
        for root in ("/content/drive/MyDrive", "/content/drive/My Drive"):
            if os.path.isdir(root):
                return os.path.join(root, STUDIO_CONFIG_RELATIVE)
        return None

    def _sanitize_studio_config(raw):
        raw = raw if isinstance(raw, dict) else {}
        profile = str(raw.get("model_profile") or "stock_quality").strip()
        if profile != "stock_quality" and not profile.startswith("custom:"):
            profile = "stock_quality"
        mode = str(raw.get("input_mode") or "fl2va").strip().lower()
        if mode not in {"fl2va", "ref2va"}:
            mode = "fl2va"
        preset = str(raw.get("performance_preset") or "fast").strip().lower()
        if preset == "taomate":
            preset = "medium"
        if preset not in {"fast", "ultra", "medium", "quality"}:
            preset = "fast"
        unet = os.path.basename(str(raw.get("unet") or "").strip())

        lora_state = {}
        source_state = raw.get("lora_state") or {}
        if isinstance(source_state, dict):
            for key, value in list(source_state.items())[:512]:
                key = str(key or "").strip()[:512]
                if not key or not (key.startswith("file:") or key.startswith("catalog:")):
                    continue
                try:
                    strength = float(value)
                except Exception:
                    continue
                if not np.isfinite(strength):
                    continue
                lora_state[key] = strength

        try:
            continuity_config = _continuity_options(raw.get("continuity") or {})
        except ValueError:
            continuity_config = _continuity_options({})
        output_resolution = _normalize_projection_delivery_mode(raw.get("output_resolution"))
        return {
            "continuity": continuity_config,
            "schema": STUDIO_CONFIG_SCHEMA,
            "model_profile": profile,
            "unet": unet,
            "input_mode": mode,
            "performance_preset": preset,
            "output_resolution": output_resolution,
            "lora_state": lora_state,
        }

    def _read_studio_drive_config():
        path = _studio_drive_config_path()
        if not path:
            return {"drive_connected": False, "exists": False, "config": None, "path": ""}
        if not os.path.isfile(path):
            return {"drive_connected": True, "exists": False, "config": None, "path": path}
        try:
            with STUDIO_CONFIG_LOCK:
                with open(path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
            return {
                "drive_connected": True,
                "exists": True,
                "config": _sanitize_studio_config(raw),
                "path": path,
            }
        except Exception as e:
            log(f"  ⚠ Drive Studio config read failed; using defaults: {e}")
            return {
                "drive_connected": True,
                "exists": False,
                "config": None,
                "path": path,
                "error": str(e),
            }

    def _write_studio_drive_config(raw, reason="ui"):
        path = _studio_drive_config_path()
        if not path:
            return {"drive_connected": False, "saved": False, "path": ""}
        payload = _sanitize_studio_config(raw)
        payload.update(updated_at=time.time(), save_reason=str(reason or "ui")[:80])
        tmp = path + f".{os.getpid()}.tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with STUDIO_CONFIG_LOCK:
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2, sort_keys=True)
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except Exception:
                        pass
                os.replace(tmp, path)
            return {"drive_connected": True, "saved": True, "path": path, "config": payload}
        except Exception as e:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except Exception:
                pass
            log(f"  ⚠ Drive Studio config write failed ({reason}): {e}")
            return {"drive_connected": True, "saved": False, "path": path, "error": str(e)}

    @app.get("/api/studio_config")
    def api_studio_config_get():
        state = _read_studio_drive_config()
        # Never expose the user's absolute Drive path to the browser; only availability.
        return jsonify(
            ok=True,
            drive_connected=bool(state.get("drive_connected")),
            exists=bool(state.get("exists")),
            config=state.get("config"),
            error=state.get("error", ""),
        )

    @app.post("/api/studio_config")
    def api_studio_config_save():
        body = request.get_json(silent=True) or {}
        result = _write_studio_drive_config(body, reason="explicit_ui_save")
        return jsonify(
            ok=True,
            drive_connected=bool(result.get("drive_connected")),
            saved=bool(result.get("saved")),
            error=result.get("error", ""),
        )

    @app.post("/api/generate")
    def api_gen():
        if not ML_OK:
            return jsonify(error="MissingLink token not validated."), 402
        jid = uuid.uuid4().hex[:8]
        p = {k: request.form.get(k) for k in
             ("prompt","width","height","duration","frames","length_mode",
              "playback_speed","image_fit","steps","seed","denoise","story_director_token",
              "shift_video","shift_audio","sparse_percent","sampler_name","scheduler",
              "weight_dtype","lora","lora_strength","motion8","motion8_strength","action","action_strength","lightning",
              "lightning_strength","medium8","medium8_strength","taomate","taomate_strength","unet", "use_stage_last", "timeline_action",
              "input_mode", "ref_image_size", "model_profile", "performance_preset", "delivery_resolution",
              "ref_first_guide", "ref_last_guide", "ref_video_audio", "ref_follow", "review_before_timeline",
              "continuation_mode", "continuation_context", "continuation_audio_context",
              "seam_video_frames", "seam_audio_ms", "seam_luminance")}
        input_mode = (p.get("input_mode") or "fl2va").strip().lower()
        if input_mode not in {"fl2va", "ref2va"}:
            input_mode = "fl2va"
        p["input_mode"] = input_mode
        p["delivery_resolution"] = _normalize_projection_delivery_mode(p.get("delivery_resolution"))
        try:
            p.update(_continuity_options(p))
            if p["continuation_mode"] in {"motion", "masked"}:
                if input_mode == "ref2va" and p["continuation_mode"] == "masked":
                    raise ValueError("Masked A/V currently uses FL2VA. Choose Motion context for Ref2VA.")
                if float(p.get("playback_speed") or 1) != 1 or float(p.get("denoise") or 1) != 1:
                    raise ValueError("Latent continuation requires motion pace 1.00× and denoise 1.0.")
                minimum = 4 if p["continuation_mode"] == "masked" else 2
                duration = float(p.get("duration") or 0)
                if not np.isfinite(duration) or not minimum <= duration <= 15:
                    raise ValueError(f"Use {minimum}–15 seconds of new footage per latent-continuation clip.")
                if p.get("length_mode") not in (None, "", "seconds"):
                    raise ValueError("Latent continuation uses seconds of new footage.")
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400
        _allowed_unets = {FALLBACK_DIT_FILE, REF2VA_DIT_FILE, T4_DIT_FILE} | {x["local_name"] for x in _custom_model_public_rows()}
        requested_unet = os.path.basename(str(p.get("unet") or DIT_FILE))
        if requested_unet not in _allowed_unets:
            return jsonify(error="That base model is not installed through the studio. Add it with + HF BASE MODEL first."), 400
        p["unet"] = requested_unet
        # Normal GENERATE is raw/local: it never invokes OpenAI Auto Prompt.
        p["prompt_source"] = "raw_local"

        extra_loras = []
        # V96 named LoRA cards submit one explicit JSON stack. Only filenames already
        # present in ComfyUI's LoRA folder are accepted; arbitrary paths are rejected.
        try:
            named_stack = json.loads(request.form.get("lora_stack_json") or "[]")
        except Exception:
            named_stack = []
        installed_loras = set(folder_paths.get_filename_list("loras"))
        if isinstance(named_stack, list):
            for item in named_stack:
                if not isinstance(item, dict):
                    continue
                name = os.path.basename(str(item.get("file") or ""))
                if not name or name == "none":
                    continue
                # Managed built-ins are intentionally allowed through while absent:
                # get_models() will lazily install them as a backend safety net. The
                # browser normally pre-downloads them through /api/loras/install so
                # users see live byte/progress updates before this request is sent.
                managed_lazy_loras = {EQUIRECT360_FILE, VR180SBS_FILE}
                if name not in installed_loras and name not in managed_lazy_loras:
                    return jsonify(error=f"LoRA is not installed: {name}"), 400
                try:
                    strength = float(item.get("strength") or 0.0)
                except Exception:
                    strength = 0.0
                if abs(strength) > 1e-6:
                    extra_loras.append((name, strength))

        # Managed projection LoRAs have a fixed native H3 render bucket. Enforce it
        # server-side too so saved configs, direct API calls, or stale browser state
        # cannot submit an invalid 21:9 approximation such as 5120x2160.
        _active_managed_names = {name for name, strength in extra_loras if abs(float(strength)) > 1e-6}
        if EQUIRECT360_FILE in _active_managed_names or VR180SBS_FILE in _active_managed_names:
            p["width"] = "1536"
            p["height"] = "672"
        p["projection_output"] = (
            "vr180sbs" if VR180SBS_FILE in _active_managed_names else
            ("equirect360" if EQUIRECT360_FILE in _active_managed_names else "")
        )
        if VR180SBS_FILE in _active_managed_names:
            # Keep VR180 on the native stock H3 recipe. Its model card warns that
            # the 8-step accelerated route degrades stereo consistency.
            p["medium8"] = "0"
            p["lightning"] = "0"
            p["taomate"] = "0"
            p["steps"] = "20"
            p["sampler_name"] = "res_multistep"
            p["scheduler"] = "simple"
            p["shift_video"] = "12"
            p["shift_audio"] = "3"
            p["sparse_percent"] = "0"
            p["performance_preset"] = "quality"

        for i in range(1, 5):
            name = (request.form.get(f"extra_lora_{i}") or "none").strip()
            try:
                strength = float(request.form.get(f"extra_lora_strength_{i}") or 0.0)
            except Exception:
                strength = 0.0
            if name and name != "none" and abs(strength) > 1e-6:
                extra_loras.append((name, strength))

        # Config-driven specialty presets are mapped by preset key to the verified
        # installed filename. The client cannot inject an arbitrary LoRA path here.
        try:
            requested_specialty = json.loads(request.form.get("specialty_loras_json") or "[]")
        except Exception:
            requested_specialty = []
        specialty_by_key = {str(s.get("key")): s for s in SPECIALTY_LORA_STATES if s.get("available") and s.get("file")}
        for item in requested_specialty if isinstance(requested_specialty, list) else []:
            key = str((item or {}).get("key") or "")
            spec = specialty_by_key.get(key)
            if not spec:
                continue
            try:
                strength = float((item or {}).get("strength") or 0.0)
            except Exception:
                strength = 0.0
            if abs(strength) > 1e-6:
                extra_loras.append((spec["file"], strength))
        # Dedicated Motion Enhancer slider is applied through the same normal
        # LoRA stack/cache path as Extra LoRAs.
        try:
            motion8_strength = float(p.get("motion8_strength") or 0.0)
        except Exception:
            motion8_strength = 0.0
        p["motion8_strength"] = motion8_strength
        p["motion8"] = "1" if abs(motion8_strength) > 1e-6 else "0"

        if abs(motion8_strength) > 1e-6:
            if input_mode != "fl2va":
                return jsonify(error="Motion Enhancer is CURRENT / FL2VA only. Switch to CURRENT · KEYFRAMES."), 400
            extra_loras = [(n, s) for n, s in extra_loras if n != MOTION8_FILE]
            extra_loras.append((MOTION8_FILE, motion8_strength))
            # Never silently cancel another ON switch. Motion8 and the 4-step
            # accelerator are alternatives, so reject an explicit conflicting stack.
            try:
                _lightning_on = str(p.get("lightning") or "0").lower() in ("1", "true", "yes", "on") and abs(float(p.get("lightning_strength") or 0.0)) > 1e-6
            except Exception:
                _lightning_on = False
            _medium8_on = str(p.get('medium8') or '0').lower() in ('1','true','yes','on')
            _taomate_on = str(p.get('taomate') or '0').lower() in ('1','true','yes','on')
            if _lightning_on or _medium8_on or _taomate_on:
                return jsonify(error="Motion Enhancer and the selected acceleration preset are alternative LoRAs. Turn one OFF before generating; neither selection was changed."), 400

        _dedup = {}
        for _name, _strength in extra_loras:
            _dedup[os.path.basename(str(_name))] = float(_strength)
        extra_loras = [(n, v) for n, v in _dedup.items() if n and abs(v) > 1e-6]
        p["extra_loras"] = extra_loras

        # Enforce known compatibility server-side too; disabled browser options are
        # UX, not a security/integrity boundary. Unknown user LoRAs remain allowed.
        selected_loras = []
        try:
            selected_loras.append((p.get("lora") or "none", float(p.get("lora_strength") or 0.0)))
        except Exception:
            selected_loras.append((p.get("lora") or "none", 0.0))
        selected_loras.extend(extra_loras)
        active_unet = p.get("unet") or DIT_FILE
        for lname, lstrength in selected_loras:
            if not lname or lname == "none" or abs(float(lstrength or 0.0)) <= 1e-6:
                continue
            ok, label = _known_lora_compatible(lname, active_unet, input_mode)
            if not ok:
                return jsonify(
                    error=f"LoRA '{lname}' is known to be incompatible with the selected model/mode ({label})."
                ), 400

        # Generation is the durable preference boundary. The browser submits its
        # current model + full LoRA-card state; if Drive is mounted, write it atomically.
        # Persistence failure never blocks a render.
        _config_save_result = {"drive_connected": False, "saved": False}
        _raw_studio_config = request.form.get("studio_config_json") or ""
        if _raw_studio_config:
            try:
                _config_payload = json.loads(_raw_studio_config)
                if isinstance(_config_payload, dict):
                    # Trust the server-validated request values for model/mode.
                    _config_payload["unet"] = p.get("unet") or ""
                    _config_payload["input_mode"] = input_mode
                    _config_save_result = _write_studio_drive_config(
                        _config_payload, reason="generation_submit"
                    )
            except Exception as _config_exc:
                log(f"  ⚠ Drive Studio config save skipped for generation: {_config_exc}")

        if input_mode == "ref2va":
            # studio Ref2VA uses the official MiniMax H3 reference checkpoint.
            if not p.get("unet"):
                p["unet"] = REF2VA_DIT_FILE
            try:
                counts = []
                for kind, limit in (("image", 9), ("video", 3), ("audio", 3)):
                    slots = [i for i in range(1, limit + 1)
                             if request.files.get(f"ref_{kind}_{i}") and request.files[f"ref_{kind}_{i}"].filename]
                    if slots != list(range(1, len(slots) + 1)):
                        raise ValueError(f"Fill {kind} slots consecutively from 1; gaps would change prompt labels.")
                    counts.append(len(slots))
                if sum(counts) > 12:
                    raise ValueError("At most 12 reference files combined are supported.")
                _configure_reference_follow(p, counts[0], counts[1])
                _ref_guides(p, counts[0])
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
            ref_images = []
            ref_videos = []
            ref_video_trims = []
            ref_audios = []
            p["use_stage_last"] = "0"
            for i in range(1, 10):
                f = request.files.get(f"ref_image_{i}")
                if f and f.filename:
                    path = os.path.join(OUT, f"{jid}_ref_image_{i}.png")
                    Image.open(f.stream).convert("RGB").save(path)
                    ref_images.append(path)
            for i in range(1, 4):
                f = request.files.get(f"ref_video_{i}")
                if f and f.filename:
                    ext = _clean_upload_ext(f.filename, ".mp4")
                    path = os.path.join(OUT, f"{jid}_ref_video_{i}{ext}")
                    _save_binary_upload(f, path)
                    try:
                        path, trim_meta = _trim_reference_video_upload(
                            path,
                            request.form.get(f"ref_video_start_{i}"),
                            request.form.get(f"ref_video_end_{i}"),
                        )
                    except Exception as exc:
                        try: os.remove(path)
                        except Exception: pass
                        return jsonify(error=str(exc)), 400
                    ref_videos.append(path)
                    ref_video_trims.append(trim_meta)
            for i in range(1, 4):
                f = request.files.get(f"ref_audio_{i}")
                if f and f.filename:
                    ext = _clean_upload_ext(f.filename, ".wav")
                    path = os.path.join(OUT, f"{jid}_ref_audio_{i}{ext}")
                    _save_binary_upload(f, path)
                    ref_audios.append(path)
            if not ref_images and not ref_videos:
                return jsonify(error="Ref2VA requires at least one reference image or one reference video."), 400
            p["ref_images"] = ref_images
            p["ref_videos"] = ref_videos
            p["ref_video_trims"] = ref_video_trims
            if p.get("ref_follow") == "1":
                p["duration"] = str(ref_video_trims[0]["duration"])
            p["ref_audios"] = ref_audios
            p["ref_video_audio"] = str(p.get("ref_video_audio") or "1")
            try:
                video_audio_count = _ref_media_preflight(ref_videos, "video")
                _ref_media_preflight(ref_audios, "audio")
                _ref_tags(p["prompt"], len(ref_images), len(ref_videos),
                    len(ref_audios) + (video_audio_count if p["ref_video_audio"] == "1" else 0))
            except (ValueError, subprocess.TimeoutExpired) as exc:
                return jsonify(error=str(exc)), 400
        else:
            for k in ("first_frame","last_frame"):
                f = request.files.get(k)
                if f and f.filename:
                    path = os.path.join(OUT, f"{jid}_{k}.png")
                    Image.open(f.stream).convert("RGB").save(path)
                    p[k] = path

        timeline_action = (p.get("timeline_action") or "new").lower()
        if timeline_action != "continue":
            p["use_stage_last"] = "0"
        if input_mode != "fl2va" and timeline_action == "continue" and p["continuation_mode"] != "motion":
            return jsonify(error="Continue uses the FL2VA first/last-frame path. Switch back to the Current Model tab for continuation renders."), 400
        with TIMELINE_LOCK:
            target_seq = _active_sequence_unlocked(create=True)
            p["_target_sequence_id"] = target_seq.get("id")
            target_has_clips = bool(target_seq.get("segments"))
            _pending_director = dict(target_seq.get("director_pending") or {})

        # A pending Story Director token is canon-sensitive. Only attach it to the exact
        # staged prompt/sequence; if the user substantially edits the prompt first, that
        # render remains a normal creative take and cannot accidentally rewrite story canon.
        _submitted_director_token = str(p.get("story_director_token") or "").strip()
        if _submitted_director_token:
            _expected_token = str(_pending_director.get("token") or "")
            _expected_prompt = re.sub(r"\s+", " ", str(_pending_director.get("h3_prompt") or "")).strip()
            _submitted_prompt = re.sub(r"\s+", " ", str(p.get("prompt") or "")).strip()
            if (not _expected_token or _submitted_director_token != _expected_token or
                    _submitted_prompt != _expected_prompt):
                log("  ↳ Story Director pending token detached: submitted prompt/plan no longer matches staged canon candidate")
                p["story_director_token"] = ""
            else:
                p["prompt_source"] = "story_director"
        if timeline_action == "continue" and not target_has_clips:
            # Allow a continue behind another queued job targeting this sequence.
            with QUEUE_LOCK:
                has_pending_same = any((JOBS.get(qid, {}).get("_params") or {}).get("_target_sequence_id") == p["_target_sequence_id"] for qid in JOB_QUEUE)
                if QUEUE_ACTIVE_JOB and JOBS.get(QUEUE_ACTIVE_JOB, {}).get("target_sequence_id") == p["_target_sequence_id"]:
                    has_pending_same = True
            if not has_pending_same:
                return jsonify(error="The active sequence is empty. Generate or queue its first clip before continuing."), 400
        if timeline_action == "continue" and target_has_clips and p["continuation_mode"] in {"motion", "masked"}:
            try:
                _continuity_previous(p, list(target_seq.get("segments") or []))
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
        # Explicit uploaded first frames are already stored above. Stage/continue
        # references are resolved by the worker when this job reaches the GPU.
        thumb_src = p.get("first_frame") or ((p.get("ref_images") or [None])[0])
        thumb_file = os.path.basename(thumb_src) if thumb_src else None
        _ml_telemetry_async(
            "notebook_h3_generation_attempted", action="attempt", target="generate",
            meta=_ml_generation_meta(p, origin="generate", jid=jid),
        )
        _ml_allowed, _ml_access = _ml_reserve_generation(p, origin="generate")
        if not _ml_allowed:
            return jsonify(_ml_access), (402 if _ml_access.get("code") == "free_limit_reached" else 503)
        _ml_telemetry_async(
            "notebook_h3_generation_queued", action="queue", target="generate",
            meta=_ml_generation_meta(
                p, origin="generate", jid=jid,
                extra={"quota_used": _ml_access.get("used"), "quota_remaining": _ml_access.get("remaining")},
            ),
        )

        _now = time.time()
        JOBS[jid] = {
            "status":"queued", "t0":_now, "prompt":p.get("prompt") or "",
            "requested_duration":float(p.get("duration") or 0), "thumb_file":thumb_file,
            "target_sequence_id":p.get("_target_sequence_id"), "timeline_action":timeline_action,
            "stage":"queued", "stage_started":_now, "last_activity":_now, "cur":0, "total":0,
        }
        _enqueue_generation(jid, p)
        return jsonify(
            id=jid, queued=True, access=_ml_public_access_state(),
            drive_config_connected=bool(_config_save_result.get("drive_connected")),
            drive_config_saved=bool(_config_save_result.get("saved")),
            drive_config_error=_config_save_result.get("error", ""),
        )

    @app.get("/api/timeline")
    def api_timeline():
        return jsonify(_timeline_public_state())

    @app.get("/api/timeline/projects")
    def api_timeline_projects():
        return jsonify(projects=_list_saved_projects())

    @app.post("/api/timeline/save")
    def api_timeline_save():
        body = request.get_json(silent=True) or request.form or {}
        with TIMELINE_LOCK:
            if body.get("project_name"):
                TIMELINE_STATE["project_name"] = _safe_timeline_name(body.get("project_name"), "Current Project")
            TIMELINE_STATE["updated"] = time.time()
            path = _autosave_timeline_unlocked("manual_save")
        return jsonify(ok=True, project_file=os.path.basename(path), timeline=_timeline_public_state())

    @app.post("/api/timeline/load")
    def api_timeline_load():
        body = request.get_json(silent=True) or request.form or {}
        project_file = os.path.basename(str(body.get("project_file") or "").strip())
        if not project_file:
            return jsonify(error="Choose a saved project to load."), 400
        path = os.path.join(PROJECTS_DIR, project_file)
        if not os.path.exists(path):
            return jsonify(error=f"Saved project not found: {project_file}"), 404
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        with TIMELINE_LOCK:
            active = _restore_timeline_from_payload_unlocked(payload)
            TIMELINE_STATE["project_file"] = project_file
            TIMELINE_STATE["updated"] = time.time()
            _autosave_timeline_unlocked("load_request")
        _sync_stage_from_sequence(active)
        return jsonify(ok=True, timeline=_timeline_public_state())

    @app.post("/api/timeline/select_sequence")
    def api_timeline_select_sequence():
        body = request.get_json(silent=True) or request.form or {}
        seq_id = str(body.get("sequence_id") or "").strip()
        with TIMELINE_LOCK:
            seq = _find_sequence_unlocked(seq_id)
            if not seq:
                return jsonify(error="Sequence not found."), 404
            TIMELINE_STATE["active_sequence_id"] = seq["id"]
            TIMELINE_STATE["updated"] = time.time()
            _autosave_timeline_unlocked("select_sequence")
        _sync_stage_from_sequence(seq)
        return jsonify(ok=True, timeline=_timeline_public_state())

    @app.post("/api/timeline/new_sequence")
    def api_timeline_new_sequence():
        body = request.get_json(silent=True) or request.form or {}
        with TIMELINE_LOCK:
            seqs = TIMELINE_STATE.get("sequences") or []
            seq = _new_sequence(body.get("name") or f"Sequence {len(seqs)+1}")
            seqs.append(seq)
            TIMELINE_STATE["sequences"] = seqs
            TIMELINE_STATE["active_sequence_id"] = seq["id"]
            TIMELINE_STATE["updated"] = time.time()
            _autosave_timeline_unlocked("new_sequence")
        _sync_stage_from_sequence(seq)
        return jsonify(ok=True, sequence_id=seq["id"], timeline=_timeline_public_state())

    @app.post("/api/timeline/duplicate_active")
    def api_timeline_duplicate_active():
        with TIMELINE_LOCK:
            src = _active_sequence_unlocked(create=True)
            clone = _new_sequence((src.get("name") or "Sequence") + " copy")
            clone["segments"] = [dict(seg) for seg in (src.get("segments") or [])]
            clone["master_file"] = src.get("master_file")
            clone["director_state"] = dict(src.get("director_state") or {})
            TIMELINE_STATE["sequences"].append(clone)
            TIMELINE_STATE["active_sequence_id"] = clone["id"]
            TIMELINE_STATE["updated"] = time.time()
            _autosave_timeline_unlocked("duplicate_sequence")
        _sync_stage_from_sequence(clone)
        return jsonify(ok=True, sequence_id=clone["id"], timeline=_timeline_public_state())

    @app.post("/api/timeline/compile_active")
    def api_timeline_compile_active():
        with TIMELINE_LOCK:
            seq = _active_sequence_unlocked(create=True)
            seq_id = seq.get("id")
            clip_count = len(seq.get("segments") or [])
        if clip_count == 0:
            return jsonify(error="The active sequence has no clips to compile."), 400
        ok, master_file, note = _restitch_sequence(seq_id, "manual_compile")
        if not ok or not master_file:
            return jsonify(error=note or "Could not compile the active sequence."), 500
        return jsonify(
            ok=True,
            file=master_file,
            clip_count=clip_count,
            note=note,
            timeline=_timeline_public_state(),
        )

    @app.post("/api/timeline/seamless_export")
    def api_timeline_seamless_export():
        if not ML_OK:
            return jsonify(error="MissingLink token not validated."), 402
        try:
            settings = _continuity_options(request.get_json(silent=True) or {})
            with TIMELINE_LOCK:
                seq = _active_sequence_unlocked(create=True)
                snapshot = json.dumps(seq.get("segments") or [], sort_keys=True)
                segments = json.loads(snapshot)
                _continuity_validate_export(segments)
                settings.update(_continuity_export=segments, _target_sequence_id=seq["id"], _export_snapshot=snapshot)
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400
        jid = uuid.uuid4().hex[:8]
        JOBS[jid] = {"status": "queued", "t0": time.time(), "stage": "queued", "export": True,
                     "prompt": "Seamless chain export", "target_sequence_id": seq["id"]}
        _enqueue_generation(jid, settings)
        return jsonify(id=jid, queued=True)

    @app.post("/api/timeline/retry_last")
    def api_timeline_retry_last():
        if not ML_OK:
            return jsonify(error="MissingLink token not validated."), 402
        with TIMELINE_LOCK:
            seq = _active_sequence_unlocked(create=True)
            segs = list(seq.get("segments") or [])
        if not segs:
            return jsonify(error="The active sequence is empty; there is nothing to retry."), 400
        last = segs[-1]
        p = dict(last.get("params") or {})
        if not p:
            return jsonify(error="The last segment has no saved generation settings."), 400
        retry_seed = int(uuid.uuid4().hex[:12], 16) % 2147483647
        p["seed"] = str(retry_seed)
        p["timeline_action"] = "retry"
        p["use_stage_last"] = "0"
        p["_retry_continued"] = "1" if last.get("continued") else "0"
        p["_target_sequence_id"] = seq.get("id")
        jid = uuid.uuid4().hex[:8]
        _ml_telemetry_async(
            "notebook_h3_generation_attempted", action="retry", target="timeline_retry",
            meta=_ml_generation_meta(p, origin="retry_last", jid=jid),
        )
        _ml_allowed, _ml_access = _ml_reserve_generation(p, origin="retry_last")
        if not _ml_allowed:
            return jsonify(_ml_access), (402 if _ml_access.get("code") == "free_limit_reached" else 503)
        JOBS[jid] = {"status":"queued", "t0":time.time(), "stage":"queued", "stage_started":time.time(), "last_activity":time.time(), "retry_of":last.get("job"),
                     "prompt":p.get("prompt") or "", "requested_duration":float(p.get("duration") or 0),
                     "thumb_file":last.get("last_frame_file")}
        _enqueue_generation(jid,p)
        _ml_telemetry_async(
            "notebook_h3_generation_queued", action="retry", target="timeline_retry",
            meta=_ml_generation_meta(p, origin="retry_last", jid=jid),
        )
        return jsonify(id=jid, seed=retry_seed, queued=True, access=_ml_public_access_state())

    @app.post("/api/timeline/clear")
    def api_timeline_clear():
        with TIMELINE_LOCK:
            seq = _active_sequence_unlocked(create=True)
            seq["segments"] = []
            seq["master_file"] = None
            seq["updated"] = time.time()
            TIMELINE_STATE["updated"] = time.time()
            _autosave_timeline_unlocked("clear_active_sequence")
        _sync_stage_from_sequence(seq)
        return jsonify(ok=True, timeline=_timeline_public_state())

    @app.get("/api/history")
    def api_history():
        return jsonify(items=_public_history())

    @app.delete("/api/history/<history_id>")
    def api_history_delete(history_id):
        with HISTORY_LOCK:
            before = len(HISTORY_STATE)
            HISTORY_STATE[:] = [h for h in HISTORY_STATE if h.get("history_id") != history_id]
            _save_history_unlocked()
        return jsonify(ok=(len(HISTORY_STATE) != before))

    def _model_profile_state():
        return dict(
            stock_fl2va_installed=(os.path.exists(os.path.join(MODELS,"unet",T4_DIT_FILE)) if LOWVRAM_T4_PROFILE else os.path.exists(os.path.join(MODELS,"diffusion_models",FALLBACK_DIT_FILE))),
            stock_ref2va_installed=(False if LOWVRAM_T4_PROFILE else os.path.exists(os.path.join(MODELS,"diffusion_models",REF2VA_DIT_FILE))),
            eros_installed=False, redmix_installed=False, naughty_installed=False,
        )

    # Built-in profile downloads can be tens of GiB. Do not keep the browser's
    # /api/model_profiles/install request open for the whole Hugging Face transfer:
    # Colab's iframe/window proxy can drop long-lived responses, which leaves the
    # frontend with an empty body and `Response.json(): Unexpected end of JSON input`.
    # Run the transfer in a background job and let the browser poll a short JSON route.
    PROFILE_DOWNLOADS = {}
    PROFILE_DOWNLOAD_LOCK = threading.Lock()
    PROFILE_DOWNLOAD_ACTIVE = {}

    def _profile_ready(mode):
        state = _model_profile_state()
        return bool(state.get("stock_ref2va_installed" if mode == "ref2va" else "stock_fl2va_installed"))

    def _profile_download_worker(download_id, profile, mode):
        key = f"{profile}:{mode}"
        started = time.time()
        with PROFILE_DOWNLOAD_LOCK:
            job = PROFILE_DOWNLOADS.get(download_id)
            if job is not None:
                job.update(
                    status="running", stage="connecting", started=started, error="",
                    downloaded_bytes=0, total_bytes=0, speed_bps=0.0, pct=None,
                )
        try:
            if LOWVRAM_T4_PROFILE:
                if mode == "ref2va":
                    raise RuntimeError("Ref2VA is not enabled on the T4 low-VRAM profile.")
                target = ("unet", T4_DIT_FILE, T4_DIT_REPO, None)
            elif mode == "ref2va":
                target = ("diffusion_models", REF2VA_DIT_FILE,
                          "Comfy-Org/MiniMax-H3", "diffusion_models")
            else:
                target = ("diffusion_models", FALLBACK_DIT_FILE,
                          "Comfy-Org/MiniMax-H3", "diffusion_models")

            _sub, _fname, _repo, _remote_sub = target
            _expected_size = 0
            try:
                _wanted = f"{_remote_sub}/{_fname}" if _remote_sub else _fname
                _info = HfApi(token=_hf_token() or None).model_info(
                    _repo, files_metadata=True
                )
                for _sib in getattr(_info, "siblings", []) or []:
                    if str(getattr(_sib, "rfilename", "") or "") != _wanted:
                        continue
                    _expected_size = int(getattr(_sib, "size", 0) or 0)
                    if not _expected_size:
                        _lfs = getattr(_sib, "lfs", None)
                        if isinstance(_lfs, dict):
                            _expected_size = int(_lfs.get("size") or 0)
                        else:
                            _expected_size = int(getattr(_lfs, "size", 0) or 0)
                    break
            except Exception as _meta_exc:
                log(f"  ↳ model profile size metadata unavailable: {_meta_exc}")

            with PROFILE_DOWNLOAD_LOCK:
                job = PROFILE_DOWNLOADS.get(download_id)
                if job is not None:
                    job.update(
                        filename=_fname, repo=_repo, stage="connecting",
                        total_bytes=_expected_size,
                    )

            # Reuse the same Hugging Face/Xet tqdm bridge used by user-installed
            # checkpoints. This makes the built-in Ref2VA/FL2VA mode-switch download
            # expose live bytes, total size, transfer rate and percentage to the UI.
            ProgressTqdm = _make_hf_progress_tqdm(
                download_id, PROFILE_DOWNLOADS, PROFILE_DOWNLOAD_LOCK, _expected_size
            )
            _configure_hf_xet_downloads()
            _fetch_one(target, tqdm_class=ProgressTqdm)

            with PROFILE_DOWNLOAD_LOCK:
                job = PROFILE_DOWNLOADS.get(download_id)
                if job is not None:
                    # Network transfer is complete. Keep 100% visible while Comfy's
                    # folder cache refresh/validation finishes.
                    total = int(job.get("total_bytes") or 0)
                    if total > 0:
                        job["downloaded_bytes"] = total
                        job["pct"] = 100.0
                    job.update(stage="validating", speed_bps=0.0)

            folder_paths.cache_helper.clear()
            ready = _profile_ready(mode)
            if not ready:
                raise RuntimeError(
                    f"The {mode.upper()} checkpoint download finished but ComfyUI still does not see the model file."
                )
            with PROFILE_DOWNLOAD_LOCK:
                job = PROFILE_DOWNLOADS.get(download_id)
                if job is not None:
                    total = int(job.get("total_bytes") or 0)
                    job.update(
                        status="done", stage="done", ready=True,
                        downloaded_bytes=(total or int(job.get("downloaded_bytes") or 0)),
                        pct=100.0, speed_bps=0.0,
                        elapsed=round(time.time() - started, 1),
                        state=_model_profile_state(), error="",
                    )
        except Exception as e:
            log(f"  ⚠ built-in model profile download failed ({profile}/{mode}): {e}")
            with PROFILE_DOWNLOAD_LOCK:
                job = PROFILE_DOWNLOADS.get(download_id)
                if job is not None:
                    job.update(
                        status="error", stage="error", ready=False, speed_bps=0.0,
                        elapsed=round(time.time() - started, 1),
                        state=_model_profile_state(), error=str(e),
                    )
        finally:
            with PROFILE_DOWNLOAD_LOCK:
                if PROFILE_DOWNLOAD_ACTIVE.get(key) == download_id:
                    PROFILE_DOWNLOAD_ACTIVE.pop(key, None)

    @app.post("/api/model_profiles/install")
    def api_model_profile_install():
        body = request.get_json(silent=True) or {}
        profile = str(body.get("profile") or "stock_quality").strip().lower()
        mode = str(body.get("mode") or "fl2va").strip().lower()
        if profile != "stock_quality":
            return jsonify(error="The built-in profile installer handles the bundled H3 model only. Use + HF BASE MODEL for custom checkpoints."), 400
        if mode not in {"fl2va", "ref2va"}:
            mode = "fl2va"
        if LOWVRAM_T4_PROFILE and mode == "ref2va":
            return jsonify(error="Ref2VA is not enabled on the T4 low-VRAM profile."), 400

        if _profile_ready(mode):
            return jsonify(ok=True, ready=True, queued=False, profile=profile,
                           mode=mode, state=_model_profile_state())

        key = f"{profile}:{mode}"
        with PROFILE_DOWNLOAD_LOCK:
            existing_id = PROFILE_DOWNLOAD_ACTIVE.get(key)
            existing = PROFILE_DOWNLOADS.get(existing_id) if existing_id else None
            if existing and existing.get("status") in {"queued", "running"}:
                return jsonify(ok=True, ready=False, queued=True, id=existing_id,
                               profile=profile, mode=mode), 202

            download_id = uuid.uuid4().hex[:12]
            PROFILE_DOWNLOADS[download_id] = {
                "id": download_id, "profile": profile, "mode": mode,
                "status": "queued", "stage": "queued", "ready": False,
                "error": "", "created": time.time(), "started": 0.0,
                "elapsed": 0.0, "downloaded_bytes": 0, "total_bytes": 0,
                "speed_bps": 0.0, "pct": None, "filename": "",
            }
            PROFILE_DOWNLOAD_ACTIVE[key] = download_id

        threading.Thread(
            target=_profile_download_worker,
            args=(download_id, profile, mode),
            daemon=True,
            name=f"profile-download-{download_id}",
        ).start()
        return jsonify(ok=True, ready=False, queued=True, id=download_id,
                       profile=profile, mode=mode), 202

    @app.get("/api/model_profiles/progress/<download_id>")
    def api_model_profile_progress(download_id):
        with PROFILE_DOWNLOAD_LOCK:
            job = dict(PROFILE_DOWNLOADS.get(download_id) or {})
        if not job:
            return jsonify(error="Unknown model profile download."), 404
        started = float(job.get("started") or job.get("created") or time.time())
        if job.get("status") in {"queued", "running"}:
            job["elapsed"] = round(max(0.0, time.time() - started), 1)
        total = int(job.get("total_bytes") or 0)
        done = int(job.get("downloaded_bytes") or 0)
        speed = float(job.get("speed_bps") or 0.0)
        if job.get("status") == "done":
            pct = 100.0
        elif total > 0:
            pct = max(0.0, min(100.0, 100.0 * done / total))
        else:
            pct = None
        job["pct"] = round(pct, 2) if pct is not None else None
        job["downloaded_text"] = _format_bytes(done)
        job["total_text"] = _format_bytes(total) if total else "discovering size…"
        job["speed_text"] = (_format_bytes(speed) + "/s") if speed > 0 else ""
        return jsonify(job)

    LORA_DOWNLOADS = {}
    LORA_DOWNLOAD_LOCK = threading.Lock()

    def _civitai_lora_request(url, token=""):
        """Authenticate the CivitAI endpoint without forwarding auth to signed storage."""
        from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

        parsed = urlsplit(url)
        first_party = (
            parsed.scheme == "https"
            and (parsed.hostname or "").lower()
            in {"civitai.com", "www.civitai.com", "civitai.red", "www.civitai.red"}
            and parsed.port in (None, 443)
            and parsed.username is None
            and parsed.password is None
        )
        if token and first_party:
            query = [(key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True)
                     if key != "token"]
            query.append(("token", token))
            url = urlunsplit((parsed.scheme, parsed.netloc, parsed.path,
                             urlencode(query), parsed.fragment))
        # urllib forwards ordinary headers on redirects. The CivitAI token belongs
        # only in the first-party query; a signed CDN URL must remain byte-for-byte
        # unchanged and must not receive an Authorization header.
        return urllib.request.Request(url, headers={
            "User-Agent": "MissingLink-H3-LoRA/3",
            "Accept": "application/octet-stream",
        })

    def _civitai_lora_error(error, token=""):
        """Expose a bounded server explanation without leaking authentication data."""
        import html
        import re
        from urllib.parse import urlsplit, parse_qsl, quote, quote_plus

        code = int(getattr(error, "code", 0) or 0)
        error_url = str(getattr(error, "url", "") or "")
        try:
            parts = urlsplit(error_url)
            host = parts.hostname or "download server"
            query_values = parse_qsl(parts.query, keep_blank_values=True)
        except ValueError:
            host, query_values = "download server", []
        try:
            raw = error.read(4096).decode("utf-8", "replace")
        except Exception:
            raw = ""
        finally:
            try:
                error.close()
            except Exception:
                pass

        detail = raw.strip()
        try:
            payload = json.loads(detail)
            if isinstance(payload, dict):
                detail = payload.get("message") or payload.get("error") or payload.get("detail") or payload
            else:
                detail = payload
            if not isinstance(detail, str):
                detail = json.dumps(detail, ensure_ascii=False)
        except (ValueError, TypeError):
            if detail.startswith("<"):
                # Storage XML can echo credentials in ArgumentValue. Show only
                # Code/Message, and never dump HTML error pages into the popup.
                messages = re.findall(
                    r"<(?:\w+:)?(?:Code|Message)\b[^>]*>(.*?)</(?:\w+:)?(?:Code|Message)\s*>",
                    detail, flags=re.IGNORECASE | re.DOTALL,
                )
                detail = " · ".join(re.sub(r"<[^>]+>", "", value) for value in messages)
                if not detail:
                    detail = "The server returned an HTML/XML error page."

        detail = html.unescape(detail)
        secret_keys = {"token", "api_key", "apikey", "key", "signature", "authorization"}
        secrets = {str(token)} if token else set()
        for key, value in query_values:
            if value and (key.lower() in secret_keys or key.lower().startswith(("x-amz-", "x-goog-"))):
                secrets.add(value)
        for secret in sorted(secrets, key=len, reverse=True):
            for encoded in {secret, quote(secret, safe=""), quote_plus(secret)}:
                detail = detail.replace(encoded, "[REDACTED]")
        detail = re.sub(r"(?i)\bBearer\s+[^\s<>\"']+", "Bearer [REDACTED]", detail)
        detail = re.sub(r"https?://[^\s<>\"']+", "[URL omitted]", detail, flags=re.IGNORECASE)
        detail = re.sub(
            r"(?i)((?:token|api_?key|authorization|signature|x-amz-[\w-]+|x-goog-[\w-]+)"
            r"[\"']?\s*[:=]\s*[\"']?)[^\s&<>\"',}]+",
            r"\1[REDACTED]", detail,
        )
        detail = " ".join(detail.split())[:700]
        message = f"CivitAI LoRA download failed (HTTP {code}) at {host}."
        if code in (401, 403):
            if token:
                message += " Check that CIVITAI_API_KEY is valid and your account can download this file."
            else:
                message += " Add CIVITAI_API_KEY in Colab Secrets, allow notebook access, and retry."
        if detail:
            message += " Server response: " + detail
        return message

    def _lora_candidate_size(file_obj):
        try:
            size_kb = float((file_obj or {}).get("sizeKB") or 0)
            if size_kb > 0:
                return int(size_kb * 1024)
        except Exception:
            pass
        try:
            return int((file_obj or {}).get("size") or 0)
        except Exception:
            return 0

    def _inspect_lora_source(source, revision_hint="main"):
        """Accept flexible HF input or CivitAI model/version/download URLs."""
        from urllib.parse import urlsplit, urlunsplit, parse_qs, parse_qsl, urlencode

        raw = str(source or "").strip()
        revision_hint = str(revision_hint or "main").strip() or "main"
        if not raw:
            raise ValueError("Paste a Hugging Face or CivitAI source.")

        # HF accepts owner/repo and normal browser URLs.
        hf_like = (
            "://" not in raw
            or (urlsplit(raw).hostname or "").lower()
            in {"huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"}
        )
        if hf_like:
            parsed = _parse_hf_source(raw, revision_hint)
            rows = _hf_repo_candidates(
                parsed["repo_id"],
                parsed["revision"],
                suffixes=(".safetensors",),
            )
            candidates = []
            for row in rows:
                filename = row["filename"]
                candidates.append({
                    "key": "hf::" + filename,
                    "source_type": "hf",
                    "label": filename,
                    "filename": filename,
                    "size": int(row.get("size") or 0),
                    "repo_id": parsed["repo_id"],
                    "revision": parsed["revision"],
                    "friendly_source_url": _hf_repo_url(parsed["repo_id"]),
                })
            preferred = parsed.get("filename") or ""
            if preferred and preferred not in {x["filename"] for x in candidates}:
                preferred = ""
            return {
                "source_type": "hf",
                "normalized_source": parsed["repo_id"],
                "revision": parsed["revision"],
                "preferred_key": ("hf::" + preferred) if preferred else "",
                "candidates": candidates,
            }

        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        if host not in {"civitai.com", "www.civitai.com", "civitai.red", "www.civitai.red"}:
            raise ValueError(
                "Use a Hugging Face repo/URL or a CivitAI model/version/download URL."
            )

        # IMPORTANT: civitai.red is not just a cosmetic alias. Mature-content model
        # pages can be visible on .red while the corresponding .com API lookup is
        # filtered/blocked or stalls behind an upstream proxy. Keep API inspection on
        # the same CivitAI host the user supplied. browsingLevel=31 requests the full
        # browsing set supported by the .red API.
        civitai_base = "https://civitai.red" if host.endswith("civitai.red") else "https://civitai.com"

        def _civitai_api_url(path):
            url = civitai_base + str(path)
            if civitai_base.endswith(".red"):
                url += ("&" if "?" in url else "?") + "browsingLevel=31"
            return url

        def _same_civitai_download_host(download_url):
            # CivitAI metadata may occasionally emit a civitai.com download URL even
            # when the model was inspected on civitai.red. Preserve CDN/signed URLs,
            # but rewrite only the first-party civitai.com host for .red sources.
            if not download_url or not civitai_base.endswith(".red"):
                return download_url
            try:
                d = urlsplit(str(download_url))
                if (d.hostname or "").lower() in {"civitai.com", "www.civitai.com"}:
                    netloc = "civitai.red" + ((":" + str(d.port)) if d.port else "")
                    from urllib.parse import urlunsplit
                    return urlunsplit((d.scheme or "https", netloc, d.path, d.query, d.fragment))
            except Exception:
                pass
            return download_url

        q = parse_qs(parts.query, keep_blank_values=True)
        requested_file_id = ""
        if "fileId" in q:
            values = q["fileId"]
            if (len(values) != 1 or not values[0].isascii()
                    or not values[0].isdigit() or int(values[0]) <= 0):
                raise ValueError("CivitAI fileId must be a positive integer.")
            requested_file_id = str(int(values[0]))
        seg = [x for x in parts.path.split("/") if x]
        tok = _civitai_token()
        versions = []
        model_id = 0
        preferred_version_id = 0

        if len(seg) >= 4 and seg[:3] == ["api", "download", "models"]:
            preferred_version_id = int(seg[3])
            v = _civitai_json(
                _civitai_api_url(f"/api/v1/model-versions/{preferred_version_id}"),
                tok,
            )
            versions = [v]
            model_id = int(v.get("modelId") or 0)

        elif len(seg) >= 2 and seg[0] == "models":
            model_id = int(seg[1].split("-")[0])
            model = _civitai_json(_civitai_api_url(f"/api/v1/models/{model_id}"), tok)
            versions = list(model.get("modelVersions") or [])
            requested = (q.get("modelVersionId") or [None])[0]
            if requested:
                preferred_version_id = int(requested)
                versions = [
                    v for v in versions
                    if int((v or {}).get("id") or 0) == preferred_version_id
                ]
                if not versions:
                    raise ValueError(f"CivitAI modelVersionId {requested} was not found.")
            else:
                versions.sort(
                    key=lambda v: (
                        str((v or {}).get("createdAt") or ""),
                        int((v or {}).get("id") or 0),
                    ),
                    reverse=True,
                )
        else:
            raise ValueError(
                "CivitAI source must be a model page or /api/download/models/<versionId> URL."
            )

        candidates = []
        for v in versions:
            version_id = int((v or {}).get("id") or 0)
            version_name = str((v or {}).get("name") or f"Version {version_id}")
            for fobj in (v or {}).get("files") or []:
                filename = os.path.basename(str((fobj or {}).get("name") or ""))
                if not filename.lower().endswith(".safetensors"):
                    continue
                download_url = (fobj or {}).get("downloadUrl") or (v or {}).get("downloadUrl")
                download_url = _same_civitai_download_host(download_url)
                if not download_url:
                    continue
                file_id = str((fobj or {}).get("id") or filename)
                download_parts = urlsplit(download_url)
                if (file_id.isascii() and file_id.isdigit()
                        and (download_parts.hostname or "").lower()
                        in {"civitai.com", "www.civitai.com", "civitai.red", "www.civitai.red"}
                        and download_parts.path.rstrip("/") == f"/api/download/models/{version_id}"):
                    # Pin every candidate to its own file, including when the API
                    # supplies only a version-level fallback downloadUrl.
                    query = [(key, value) for key, value in parse_qsl(download_parts.query, keep_blank_values=True)
                             if key != "fileId"]
                    query.append(("fileId", file_id))
                    download_url = urlunsplit((download_parts.scheme, download_parts.netloc,
                                              download_parts.path, urlencode(query), download_parts.fragment))
                key = f"civitai::{version_id}::{file_id}"
                candidates.append({
                    "key": key,
                    "source_type": "civitai",
                    "label": f"{version_name} · {filename}",
                    "filename": filename,
                    "size": _lora_candidate_size(fobj),
                    "version_id": version_id,
                    "file_id": file_id,
                    "model_id": int((v or {}).get("modelId") or model_id or 0),
                    "download_url": download_url,
                    "friendly_source_url": (
                        f"{civitai_base}/models/{int((v or {}).get('modelId') or model_id)}"
                        f"?modelVersionId={version_id}"
                    ),
                })

        if not candidates:
            raise ValueError("No .safetensors files were found for that source.")

        preferred_key = ""
        if requested_file_id:
            preferred_key = next(
                (item["key"] for item in candidates if item["file_id"] == requested_file_id), ""
            )
            if not preferred_key:
                raise ValueError(
                    f"CivitAI fileId {requested_file_id} was not found among the available "
                    ".safetensors files for that source. Copy a current download link from CivitAI."
                )
        elif preferred_version_id:
            for item in candidates:
                if int(item.get("version_id") or 0) == preferred_version_id:
                    preferred_key = item["key"]
                    break

        return {
            "source_type": "civitai",
            "normalized_source": raw,
            "revision": "",
            "preferred_key": preferred_key,
            "candidates": candidates,
        }

    def _lora_download_worker(download_id, source, revision_hint, candidate_key):
        started = time.time()
        part = None
        temp_root = None
        try:
            inspected = _inspect_lora_source(source, revision_hint)
            selected = next(
                (x for x in inspected["candidates"] if x.get("key") == candidate_key),
                None,
            )
            if selected is None:
                raise RuntimeError("The selected LoRA file is no longer available from that source.")

            lora_dir = folder_paths.get_folder_paths("loras")[0]
            os.makedirs(lora_dir, exist_ok=True)
            installed_name = os.path.basename(selected["filename"])
            if not installed_name.lower().endswith(".safetensors"):
                raise RuntimeError("LoRA installer currently accepts .safetensors files.")
            dest = os.path.join(lora_dir, installed_name)

            with LORA_DOWNLOAD_LOCK:
                LORA_DOWNLOADS[download_id].update(
                    stage="downloading",
                    filename=installed_name,
                    total_bytes=int(selected.get("size") or 0),
                    source_type=selected["source_type"],
                )

            if selected["source_type"] == "hf":
                token = _hf_token() or None
                xet_mode = _configure_hf_xet_downloads()
                temp_root = os.path.join("/content", ".missinglink_hf_lora_downloads", download_id)
                shutil.rmtree(temp_root, ignore_errors=True)
                os.makedirs(temp_root, exist_ok=True)
                expected = int(selected.get("size") or 0)
                ProgressTqdm = _make_hf_progress_tqdm(
                    download_id, LORA_DOWNLOADS, LORA_DOWNLOAD_LOCK, expected
                )
                with LORA_DOWNLOAD_LOCK:
                    LORA_DOWNLOADS[download_id]["transport"] = xet_mode
                log(f"  ↓ HF LoRA · {xet_mode}: {selected['repo_id']}/{selected['filename']}")
                try:
                    src_path = hf_hub_download(
                        repo_id=selected["repo_id"],
                        filename=selected["filename"],
                        revision=selected["revision"],
                        token=token,
                        local_dir=temp_root,
                        tqdm_class=ProgressTqdm,
                    )
                except Exception as e:
                    low = str(e).lower()
                    if not token and ("401" in low or "403" in low or "gated" in low or "private" in low):
                        raise RuntimeError(
                            "This Hugging Face file is private or gated. "
                            "Add HF_TOKEN in Colab Secrets and retry this download."
                        ) from e
                    raise
                downloaded = os.path.getsize(src_path)
                if expected and downloaded != expected:
                    log(
                        f"  ↳ LoRA size metadata differed: expected {_format_bytes(expected)}, "
                        f"received {_format_bytes(downloaded)}; validating file content."
                    )
                ok, err = _validate_safetensors_file(src_path)
                if not ok:
                    raise RuntimeError("Downloaded LoRA failed safetensors validation: " + err)
                os.replace(src_path, dest)

            else:
                part = dest + f".{download_id}.part"
                url = selected["download_url"]
                token = _civitai_token()
                req = _civitai_lora_request(url, token)
                downloaded = 0
                try:
                    response = urllib.request.urlopen(req, timeout=180)
                except urllib.error.HTTPError as e:
                    raise RuntimeError(_civitai_lora_error(e, token)) from e

                with response as resp, open(part, "wb") as fh:
                    content_length = int(resp.headers.get("Content-Length") or 0)
                    total = int(selected.get("size") or content_length or 0)
                    with LORA_DOWNLOAD_LOCK:
                        LORA_DOWNLOADS[download_id]["total_bytes"] = total
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        downloaded += len(chunk)
                        elapsed = max(0.001, time.time() - started)
                        with LORA_DOWNLOAD_LOCK:
                            LORA_DOWNLOADS[download_id].update(
                                downloaded_bytes=downloaded,
                                total_bytes=max(total, int(LORA_DOWNLOADS[download_id].get("total_bytes") or 0)),
                                speed_bps=downloaded / elapsed,
                                stage="downloading",
                            )

                expected = int(selected.get("size") or 0)
                if expected and downloaded != expected:
                    log(
                        f"  ↳ LoRA size metadata differed: expected {_format_bytes(expected)}, "
                        f"received {_format_bytes(downloaded)}; validating file content."
                    )
                ok, err = _validate_safetensors_file(part)
                if not ok:
                    raise RuntimeError("Downloaded LoRA failed safetensors validation: " + err)
                os.replace(part, dest)

            folder_paths.cache_helper.clear()
            friendly = selected.get("friendly_source_url") or source
            _remember_lora_source(installed_name, friendly)
            elapsed = max(0.001, time.time() - started)
            with LORA_DOWNLOAD_LOCK:
                LORA_DOWNLOADS[download_id].update(
                    status="done",
                    stage="done",
                    downloaded_bytes=downloaded,
                    total_bytes=downloaded,
                    speed_bps=0.0,
                    file=installed_name,
                    source_url=friendly,
                )
            log(f"  ✓ user LoRA installed: {installed_name} · {downloaded / elapsed / 1024**2:.1f} MiB/s average")

        except Exception as e:
            try:
                if part and os.path.exists(part):
                    os.remove(part)
            except Exception:
                pass
            with LORA_DOWNLOAD_LOCK:
                LORA_DOWNLOADS[download_id].update(
                    status="error",
                    stage="error",
                    error=str(e),
                )
            log(f"  ⚠ user LoRA install failed: {e}")
        finally:
            if temp_root:
                shutil.rmtree(temp_root, ignore_errors=True)


    @app.post("/api/loras/catalog_install")
    def api_lora_catalog_install():
        return jsonify(
            error="No built-in LoRA catalog is configured. Install LoRAs from Hugging Face or CivitAI.",
            code="studio_only",
        ), 404

    @app.post("/api/loras/inspect")
    def api_lora_inspect():
        body = request.get_json(silent=True) or {}
        source = str(body.get("source") or body.get("url") or "").strip()
        revision = str(body.get("revision") or "main").strip() or "main"
        try:
            result = _inspect_lora_source(source, revision)
            return jsonify(ok=True, **result)
        except Exception as e:
            return jsonify(error=str(e)), 400

    @app.post("/api/loras/install")
    def api_lora_install():
        body = request.get_json(silent=True) or {}
        source = str(body.get("source") or body.get("url") or "").strip()
        revision = str(body.get("revision") or "main").strip() or "main"
        candidate_key = str(body.get("candidate_key") or "").strip()
        try:
            inspected = _inspect_lora_source(source, revision)
            if not candidate_key:
                candidate_key = inspected.get("preferred_key") or ""
                if not candidate_key and len(inspected["candidates"]) == 1:
                    candidate_key = inspected["candidates"][0]["key"]
            selected = next(
                (x for x in inspected["candidates"] if x.get("key") == candidate_key),
                None,
            )
            if selected is None:
                return jsonify(error="Choose a LoRA file returned by CHECK SOURCE."), 400

            free_bytes = shutil.disk_usage("/content").free
            size = int(selected.get("size") or 0)
            if size and free_bytes < size + 512 * 1024**2:
                return jsonify(
                    error=(
                        f"Not enough disk space. Need about {_format_bytes(size + 512 * 1024**2)}, "
                        f"have {_format_bytes(free_bytes)}."
                    )
                ), 400

            did = uuid.uuid4().hex[:12]
            with LORA_DOWNLOAD_LOCK:
                LORA_DOWNLOADS[did] = {
                    "id": did,
                    "status": "queued",
                    "stage": "queued",
                    "error": "",
                    "source": source,
                    "revision": revision,
                    "candidate_key": candidate_key,
                    "filename": selected["filename"],
                    "downloaded_bytes": 0,
                    "total_bytes": size,
                    "speed_bps": 0.0,
                    "started": time.time(),
                    "file": "",
                }

            threading.Thread(
                target=_lora_download_worker,
                args=(did, source, revision, candidate_key),
                daemon=True,
                name=f"lora-download-{did}",
            ).start()
            return jsonify(ok=True, id=did, filename=selected["filename"])
        except Exception as e:
            return jsonify(error=str(e)), 400

    @app.get("/api/loras/progress/<download_id>")
    def api_lora_progress(download_id):
        with LORA_DOWNLOAD_LOCK:
            job = dict(LORA_DOWNLOADS.get(download_id) or {})
        if not job:
            return jsonify(error="Unknown LoRA download."), 404
        total = int(job.get("total_bytes") or 0)
        done = int(job.get("downloaded_bytes") or 0)
        speed = float(job.get("speed_bps") or 0.0)
        pct = (done / total * 100.0) if total > 0 else None
        job.update(
            pct=pct,
            downloaded_text=_format_bytes(done),
            total_text=_format_bytes(total) if total else "unknown",
            speed_text=(_format_bytes(speed) + "/s") if speed > 0 else "",
        )
        return jsonify(job)

    @app.get("/api/queue")
    def api_queue():
        return jsonify(_queue_public_state())

    @app.post("/api/queue/clear")
    def api_queue_clear():
        with QUEUE_CV:
            ids = list(JOB_QUEUE)
            JOB_QUEUE.clear()
            for qid in ids:
                if qid in JOBS and JOBS[qid].get("status") == "queued":
                    JOBS[qid].update(status="cancelled", msg="Removed from queue")
            QUEUE_CV.notify_all()
        return jsonify(ok=True, cleared=len(ids))

    @app.delete("/api/queue/<jid>")
    def api_queue_cancel(jid):
        with QUEUE_CV:
            if jid == QUEUE_ACTIVE_JOB:
                if jid in JOBS:
                    JOBS[jid]["cancel_requested"] = True
                    JOBS[jid]["msg"] = "Cancellation requested; stopping at the next safe sampler/stage boundary."
                QUEUE_CV.notify_all()
                return jsonify(ok=True, running=True, requested=True)
            try:
                JOB_QUEUE.remove(jid)
                if jid in JOBS:
                    JOBS[jid].update(status="cancelled", msg="Removed from queue")
                ok = True
            except ValueError:
                ok = False
            QUEUE_CV.notify_all()
        return jsonify(ok=ok, running=False)

    def _forget_history_drop(drag_id):
        if not drag_id:
            return
        with HISTORY_DROP_LOCK:
            try:
                HISTORY_DROP_SEEN.remove(drag_id)
            except ValueError:
                pass

    @app.post("/api/timeline/add_history")
    def api_timeline_add_history():
        body = request.get_json(silent=True) or {}
        hid = str(body.get("history_id") or "")
        drag_id = str(body.get("drag_id") or "").strip()
        if drag_id:
            with HISTORY_DROP_LOCK:
                if drag_id in HISTORY_DROP_SEEN:
                    return jsonify(ok=True, duplicate_suppressed=True, timeline=_timeline_public_state())
                HISTORY_DROP_SEEN.append(drag_id)
        try:
            insert_index = int(body.get("index")) if body.get("index") is not None else None
        except Exception:
            insert_index = None
        with HISTORY_LOCK:
            src = next((dict(h) for h in HISTORY_STATE if h.get("history_id") == hid), None)
        if not src:
            _forget_history_drop(drag_id)
            return jsonify(error="History clip not found."), 404
        if not src.get("file") or not os.path.exists(os.path.join(OUT, src.get("file"))):
            _forget_history_drop(drag_id)
            return jsonify(error="The history MP4 is no longer available in this runtime."), 404
        with TIMELINE_LOCK:
            seq = _active_sequence_unlocked(create=True)
            segs = list(seq.get("segments") or [])
            if segs and (int(src.get("width") or 0) != int(segs[0].get("width") or 0) or int(src.get("height") or 0) != int(segs[0].get("height") or 0)):
                _forget_history_drop(drag_id)
                return jsonify(error="That history clip has a different canvas size. Use a matching sequence or start a new sequence."), 400
            src.pop("history_id", None); src.pop("created", None); src.pop("status", None)
            src["segment_id"] = uuid.uuid4().hex[:12]
            if src.get("continuation_mode") not in {"motion", "masked"}:
                src["continued"] = False
                src["continued_from_job"] = None
            src["params"] = dict(src.get("params") or {})
            src["source_frames"] = int(src.get("source_frames") or src.get("frames") or 1)
            src["source_duration"] = float(src.get("source_duration") or src.get("duration") or (src["source_frames"] / MODEL_FPS))
            src["trim_start_frame"] = 0
            src["trim_end_frame"] = max(0, src["source_frames"] - 1)
            src.pop("trim_file", None)
            src.pop("trim_first_frame_path", None); src.pop("trim_first_frame_file", None)
            src.pop("trim_last_frame_path", None); src.pop("trim_last_frame_file", None)
            _segment_source_shape(src)
            idx = len(segs) if insert_index is None else max(0, min(len(segs), insert_index))
            segs.insert(idx, src)
            seq["segments"] = segs
            seq["updated"] = time.time()
            seq_id = seq.get("id")
        ok, master, note = _restitch_sequence(seq_id, "history_drop")
        return jsonify(ok=ok, master_file=master, note=note, timeline=_timeline_public_state())

    @app.post("/api/timeline/trim/<segment_id>")
    def api_timeline_trim_segment(segment_id):
        body = request.get_json(silent=True) or {}
        try:
            start_frame = int(body.get("start_frame"))
            end_frame = int(body.get("end_frame"))
        except Exception:
            return jsonify(error="Start and end frame must be whole numbers."), 400

        with TIMELINE_LOCK:
            seq = _active_sequence_unlocked(create=True)
            seg = next((x for x in (seq.get("segments") or [])
                        if str(x.get("segment_id") or x.get("job")) == str(segment_id)), None)
            if not seg:
                return jsonify(error="Timeline clip not found."), 404
            source_frames, source_duration, _old_start, _old_end = _segment_source_shape(seg)
            if start_frame < 0 or start_frame >= source_frames:
                return jsonify(error=f"Start frame must be between 1 and {source_frames}."), 400
            if end_frame < start_frame or end_frame >= source_frames:
                return jsonify(error=f"End frame must be between {start_frame + 1} and {source_frames}."), 400
            seg["trim_start_frame"] = start_frame
            seg["trim_end_frame"] = end_frame
            seg["frames"] = end_frame - start_frame + 1
            seg["duration"] = round(source_duration * (seg["frames"] / source_frames), 3)
            seg.pop("trim_file", None)
            seg.pop("trim_first_frame_path", None); seg.pop("trim_first_frame_file", None)
            seg.pop("trim_last_frame_path", None); seg.pop("trim_last_frame_file", None)
            seq_id = seq.get("id")
            seq["updated"] = time.time()
            TIMELINE_STATE["updated"] = time.time()

        ok, master, note = _restitch_sequence(seq_id, "trim_clip")
        if not ok:
            return jsonify(error=note or "Could not trim the timeline clip."), 500
        state = _timeline_public_state()
        updated = next((x for x in (state.get("segments") or [])
                        if str(x.get("segment_id") or x.get("job")) == str(segment_id)), None)
        return jsonify(ok=True, master_file=master, note=note, segment=updated, timeline=state)

    @app.delete("/api/timeline/segment/<segment_id>")
    def api_timeline_delete_segment(segment_id):
        with TIMELINE_LOCK:
            seq = _active_sequence_unlocked(create=True)
            before = len(seq.get("segments") or [])
            seq["segments"] = [s for s in (seq.get("segments") or []) if (s.get("segment_id") or s.get("job")) != segment_id]
            if len(seq["segments"]) == before:
                return jsonify(error="Timeline clip not found."), 404
            seq_id = seq.get("id")
        ok, master, note = _restitch_sequence(seq_id, "delete_clip")
        return jsonify(ok=ok, master_file=master, note=note, timeline=_timeline_public_state())

    @app.post("/api/timeline/reorder")
    def api_timeline_reorder():
        body = request.get_json(silent=True) or {}
        order = [str(x) for x in (body.get("order") or [])]
        with TIMELINE_LOCK:
            seq = _active_sequence_unlocked(create=True)
            segs = list(seq.get("segments") or [])
            by_id = {(s.get("segment_id") or s.get("job")): s for s in segs}
            if set(order) != set(by_id.keys()) or len(order) != len(segs):
                return jsonify(error="Timeline changed while reordering. Refresh and try again."), 409
            seq["segments"] = [by_id[sid] for sid in order]
            seq_id = seq.get("id")
        ok, master, note = _restitch_sequence(seq_id, "reorder_clips")
        return jsonify(ok=ok, master_file=master, note=note, timeline=_timeline_public_state())

    @app.get("/api/stage_state")
    def api_stage_state():
        with STAGE_LOCK:
            s = dict(STAGE_STATE)
        last_path = s.get("last_frame_path")
        first_path = s.get("first_frame_path")
        ok = bool(last_path and os.path.exists(last_path))
        return jsonify(ok=ok,
                       job=s.get("job"),
                       updated=s.get("updated"),
                       video_file=s.get("video_file"),
                       first_frame_file=(os.path.basename(first_path) if first_path else None),
                       last_frame_file=(os.path.basename(last_path) if last_path else None))

    @app.get("/api/job/<jid>")
    def api_job(jid):
        j = dict(JOBS.get(jid, {"status":"error","msg":"unknown job"}))
        if j.get("status") in ("running","queued"):
            now = time.time()
            j["el"] = int(now-j["t0"])
            if j.get("status") == "running":
                stage = j.get("stage") or PROG.get("stage","running")
                cur = j.get("cur", PROG.get("cur",0))
                total = j.get("total", PROG.get("total",0))
                j["stage"] = stage
                j["cur"] = cur
                j["total"] = total
                expected_steps = max(0, int(j.get("expected_sample_steps") or 0))
                sample_total = int(total or expected_steps or 0) if stage == "sampling" else 0
                if stage == "sampling" and sample_total > 0:
                    sample_step = min(sample_total, max(1, int(cur or 0) + (1 if int(cur or 0) < sample_total else 0)))
                else:
                    sample_step = 0
                sampling_label = str(j.get("sampling_label") or "").strip()
                j["stage_label"] = (
                    f"{sampling_label} · sampling" if stage == "sampling" and sampling_label
                    else stage
                )
                j["sample_step"] = sample_step
                j["sample_steps"] = sample_total
                j["pipeline_pct"] = round(_pipeline_percent(stage,cur,sample_total or total),2)
                j["stage_elapsed"] = int(max(0, now-float(j.get("stage_started") or j["t0"])))
            else:
                j["stage"]="queued"; j["cur"]=0; j["total"]=0; j["pipeline_pct"]=0.0
        j.pop("t0", None)
        return jsonify(j)

    @app.get("/api/gpu")
    def api_gpu():
        with _GPU_LOCK:
            d = dict(_GPU_TELEMETRY)
        d["stage"] = PROG.get("stage", d.get("stage", "idle"))
        return jsonify(d)

    @app.get("/api/console")
    def api_console():
        try:
            since = int(request.args.get("since", "0") or 0)
        except Exception:
            since = 0
        with _CONSOLE_LOCK:
            rows = [(seq, stream, text) for seq, stream, text in _CONSOLE_LINES if seq > since]
            latest = _CONSOLE_SEQ
        # Bound each response as well; the browser will immediately ask for newer rows.
        rows = rows[-800:]
        return jsonify(latest=latest, lines=[{"seq":a,"stream":b,"text":c} for a,b,c in rows])

    @app.get("/out/<path:f>")
    def out(f): return send_file(os.path.join(OUT,f))

    PAGE = r"""<!doctype html><html><head><meta charset=utf-8>
    <meta name=viewport content="width=device-width,initial-scale=1">
    <title>MissingLink MiniMax Studio · Fast</title>
    <link rel="icon" href="https://raw.githubusercontent.com/PotentiallyARobot/MissingLink-Extras/main/image-edit-studio/static/app_logo.png?v=2">
    <style>
    *{box-sizing:border-box}
    :root{--bg:#09090b;--panel:#101013;--panel2:#151519;--line:#25252b;--muted:#777982;--text:#ededf0;--accent:#E8A917}
    html,body{height:100%}
    body{margin:0;background:var(--bg);color:var(--text);font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;overflow:hidden}
    .wrap{height:100vh;display:grid;grid-template-columns:minmax(350px,390px) minmax(0,1fr)}
    .side{border-right:1px solid var(--line);padding:16px;overflow:auto;background:#0c0c0e}
    .main{padding:8px;overflow:hidden;display:grid;grid-template-rows:36px minmax(0,1fr) 138px;gap:6px;min-width:0;min-height:0;height:100vh}.topdock{display:grid;grid-template-columns:minmax(220px,1fr) auto;align-items:center;gap:10px;min-width:0;height:36px;padding:0 8px;border:1px solid var(--line);border-radius:8px;background:#0e0e11}
    .brand{display:flex;align-items:center;gap:10px;margin:0 0 14px;text-decoration:none;color:inherit;font-size:13px;font-weight:800;letter-spacing:1.5px}
    .brand .ml{color:#8a8a8f}.brand .st{color:var(--accent)}#logo{height:26px;width:auto}
    .card,details{border:1px solid var(--line);border-radius:10px;background:var(--panel);margin-bottom:10px;overflow:hidden}
    .cardbody{padding:12px}
    .cardtitle,summary{padding:9px 12px;color:#a0a1a9;font-size:10px;font-weight:800;letter-spacing:1px;text-transform:uppercase;cursor:default}
    summary{cursor:pointer;user-select:none;border-bottom:0}
    details[open] summary{border-bottom:1px solid var(--line)}
    details>div{padding:12px}
    label{display:block;font-size:10px;color:#8d8f98;margin:8px 0 4px}
    input,textarea,select{width:100%;background:var(--panel2);border:1px solid #2c2c33;color:var(--text);padding:8px 9px;border-radius:7px;font:inherit;font-size:12px;outline:none}
    input:focus,textarea:focus,select:focus{border-color:var(--accent)}
    textarea{min-height:126px;resize:vertical;line-height:1.5}
    input[type=file]{font-size:10.5px;padding:6px}
    .hiddenfile{display:none!important}
    .g2{display:grid;grid-template-columns:1fr 1fr;gap:8px}.g3{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
    .hint{font-size:9.5px;color:#686a73;margin-top:5px;line-height:1.4}#meta{margin:0;padding:3px 2px 0;font-size:7.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}#meta:empty{display:none}.hint b{color:#a6a7ae}
    .switchrow{display:flex;gap:8px;align-items:center;margin-top:8px}.switchrow input{width:auto;accent-color:var(--accent)}.switchrow label{margin:0;font-size:10.5px;color:#aaa}.sliderline{display:grid;grid-template-columns:minmax(0,1fr) 72px;gap:8px;align-items:center}.sliderline input[type=range]{padding:0;height:24px;accent-color:var(--accent);border:0;background:transparent}.slidervalue{font:10px ui-monospace,Menlo,monospace;color:#d7d8de;text-align:right}.loranumber{width:72px!important;height:29px!important;padding:4px 6px!important;border:1px solid #303139!important;border-radius:6px!important;background:#151519!important;color:#e7e8ec!important;text-align:right!important;-moz-appearance:textfield!important;appearance:textfield!important}.loranumber::-webkit-outer-spin-button,.loranumber::-webkit-inner-spin-button{-webkit-appearance:none!important;margin:0!important}.loranumber:focus{border-color:var(--accent)!important}.loranumber:disabled{opacity:.5;cursor:not-allowed}.lorarack{display:grid;gap:7px;margin-top:8px}.lorarow{border:1px solid #292a30;border-radius:8px;background:#101115;padding:8px}.lorarowhead{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}.lorarowtitle{font-size:8.5px;letter-spacing:.7px;color:#bfc1c9;font-weight:800;text-transform:uppercase}.loratitlelink{color:inherit;text-decoration:none}.loratitlelink:hover{color:#8ab4ff;text-decoration:underline}.lorarowmeta{font-size:7.5px;color:#696c76}.lorarowgrid{display:grid;grid-template-columns:minmax(0,1fr) minmax(120px,.7fr);gap:8px;align-items:center}.lorarowgrid select{height:32px;padding:5px 7px}.loraslot{display:block}.lorarow.incompatible{opacity:.48}.lorarow.incompatible input{cursor:not-allowed}.lorarow.incompatible .lorarowtitle{color:#70727a}.lorarow.incompatible .lorarowmeta{color:#555861}.loratoggle{width:38px!important;height:21px!important;padding:0!important;margin:0!important;border-radius:999px!important;background:#25262c!important;color:#8b8e97!important;border:1px solid #3a3b43!important;font-size:7px!important;line-height:19px!important}.loratoggle.on{background:var(--accent)!important;color:#111!important;border-color:var(--accent)!important}.loratoggle:disabled{opacity:.42!important}.lorarow select option:disabled{color:#595c65}.loratools{display:grid;grid-template-columns:1fr 1fr 72px 42px;gap:7px;margin-top:8px}.loratools button{margin:0;padding:8px 7px;background:#29292f;color:#ccc;font-size:8px}.motionline{display:grid;grid-template-columns:minmax(0,1fr) 54px;gap:8px;align-items:center}.motionline input[type=range]{padding:0;height:26px;accent-color:var(--accent);border:0;background:transparent}.modetabs{display:grid;grid-template-columns:1fr 1fr;gap:8px}.modetab{margin:0;background:#202126;color:#c8c9cf;border:1px solid #303139}.modetab.active{background:var(--accent);border-color:var(--accent);color:#111}.modetab:disabled{background:#17181c;color:#5a5d66;border-color:#25262b;cursor:not-allowed}.modepanel{display:none}.modepanel.active{display:block}.refimageslots{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:2px}.refslot{height:96px}.reffilelist{display:grid;gap:8px;margin-top:10px}.reffilerow{border:1px solid #2a2b31;border-radius:8px;background:#101116;padding:8px}.reffilerowhead{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}.reffilerowtitle{font-size:8px;color:#cfd0d5;font-weight:800;letter-spacing:.7px;text-transform:uppercase}.reffilename{flex:1;min-width:0;font-size:8px;color:#8b8d96;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.reffileactions{display:flex;gap:6px;align-items:center}.reffileactions button{width:auto;margin:0;padding:6px 8px;font-size:7px}.refvideopreviewwrap{display:none;position:relative;width:132px;aspect-ratio:16/9;margin:0 0 8px;border:1px solid #34353d;border-radius:7px;overflow:hidden;background:#050506;cursor:pointer}.refvideopreviewwrap.show{display:block}.refvideopreviewwrap:hover{border-color:var(--accent)}.refvideopreview{display:block;width:100%;height:100%;object-fit:cover;background:#000;pointer-events:none}.refvideoeditbadge{position:absolute;right:5px;bottom:5px;padding:2px 5px;border-radius:4px;background:#000c;color:#e9c85f;font-size:6.5px;font-weight:900;letter-spacing:.5px}.refvideotrimlabel{font-size:7.5px;color:#a4a6ae;margin:0 0 7px}.refvideotrimlabel.edited{color:#e2c35e}.refvideoassign{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:8px;align-items:end;margin-top:9px}.refvideoassign button{width:auto;margin:0;height:34px}.refvideomarkbuttons{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px}.refvideomarkbuttons button{margin:0;background:#24252a;color:#d4d5da;border:1px solid #35363d}.refvideoeditorhint{margin-top:8px;color:#656872;font-size:8px;line-height:1.45}.refclear{background:#221617;color:#d99595;border:1px solid #573032}.refclear:disabled{background:#17181c;color:#53565f;border-color:#25262b}.refmodehint{margin-top:8px}.refslot .slotbadge{font-size:7px}
    button{border:0;border-radius:7px;background:var(--accent);color:#111;padding:10px 11px;font:inherit;font-weight:800;cursor:pointer}
    button:disabled{background:#29292f;color:#666;cursor:not-allowed}.inlinebtn{background:#29292f;color:#ccc;padding:8px 9px;width:100%;margin-top:8px;font-size:10.5px}.inlinebtn.active{background:var(--accent);color:#111}
    .installed{color:#7cc38c}.missing{color:#d6a56d}
    #continuity_options[hidden],#continuity_motion_options[hidden],#continuity_latent_options[hidden]{display:none!important}
    .preset3{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
    .preset3 .inlinebtn{margin:0;min-height:58px;padding:9px 10px;display:flex;flex-direction:column;align-items:flex-start;justify-content:center;gap:3px;text-align:left;border:1px solid #35363d;border-radius:10px}
    .preset3 .inlinebtn:hover{border-color:#555761}
    .preset3 .inlinebtn.active{border-color:var(--accent)}
    .presetname{font-size:10.5px;font-weight:900;letter-spacing:.35px;line-height:1.05}
    .presetsub{font-size:7.5px;font-weight:700;letter-spacing:.25px;opacity:.68;line-height:1.1;text-transform:uppercase}
    .preset3 .inlinebtn.active .presetsub{opacity:.78}
    @media(max-width:720px){.preset3{grid-template-columns:repeat(2,minmax(0,1fr))}}
    .hfmodelbox{margin-top:9px;padding:9px;border:1px solid #2b2c32;border-radius:8px;background:#0d0e11;display:none}
    .hfmodelbox.show{display:block}.hfmodelgrid{display:grid;grid-template-columns:minmax(0,1fr) 92px;gap:7px}.hfmodelactions{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:7px}.hfmodelactions button{margin:0}.hfprogress{height:6px;background:#24252a;border-radius:999px;overflow:hidden;margin-top:9px}.hfprogress i{display:block;height:100%;width:0;background:var(--accent);transition:width .18s}.hfprogresstext{font-size:8px;color:#8e9099;margin-top:5px;min-height:12px}.hfmodelbox select,.hfmodelbox input{font-size:10px}
    .modelcardtitle{display:flex;align-items:center;justify-content:space-between;gap:10px}.modelcardtitle>span{min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.adultmodebtn{position:relative;width:48px!important;height:23px!important;flex:0 0 48px;margin:0!important;padding:0 17px 0 7px!important;background:#17181c!important;color:#8b8e97!important;border:1px solid #303139!important;border-radius:999px!important;font-size:7px!important;letter-spacing:.35px!important;text-align:left!important}.adultmodebtn::after{content:'';position:absolute;right:6px;top:50%;width:7px;height:7px;border-radius:50%;background:#555862;transform:translateY(-50%);box-shadow:0 0 0 1px #16171a}.adultmodebtn:hover{border-color:#52545d!important;color:#c7c9cf!important}.adultmodebtn.on{background:#211d10!important;color:#edc44a!important;border-color:#66551d!important}.adultmodebtn.on::after{background:var(--accent);box-shadow:0 0 8px #e8a91766}.adultmodebtn:disabled{opacity:.45!important}
    #go{width:100%;font-size:13px;margin-top:4px;padding:12px}
    .autopromptrow{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr) 44px;gap:8px;margin-top:8px}.approfilerow{display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:6px;align-items:center}.approfilerow button{width:auto;margin:0;padding:8px 9px;font-size:7.5px}.autopromptrow button{margin:0}.autopromptrow .gear{background:#29292f;color:#ddd;font-size:17px;padding:8px}.autopromptrow .gear:hover{color:var(--accent)}#auto_prompt_btn.working,#next_scene_btn.working{background:#29292f;color:#aaa}.apmodal{display:none;position:fixed;inset:0;z-index:1600;background:rgba(0,0,0,.56);align-items:flex-start;justify-content:center;padding:72px 16px 16px}.apmodal.show{display:flex}.apdialog{width:min(520px,calc(100vw - 28px));background:#111114;border:1px solid #34353d;border-radius:12px;padding:13px;box-shadow:0 18px 60px rgba(0,0,0,.55)}.apdialog.wide{width:min(720px,calc(100vw - 28px));max-height:calc(100vh - 90px);overflow:auto}.aphead{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:8px}.aphead b{font-size:11px;letter-spacing:1px;color:#b8bac2}.apclose{width:auto;background:#29292f;color:#bbb;padding:6px 9px}.apdialog textarea{min-height:120px}.apactions{display:flex;justify-content:flex-end;gap:8px;margin-top:10px}.apactions button{width:auto}.apstatus{font-size:9.5px;color:#777982;margin-top:5px}.apstatus.ok{color:#65d78d}.apstatus.err{color:#ff8181}#ap_custom_wrap{display:none}.nextscenegrid{display:grid;grid-template-columns:1fr 1fr;gap:8px}.nextsceneheadrow{display:grid;grid-template-columns:1fr 1fr;gap:8px;align-items:end}.nextscenebudget{height:34px;display:flex;align-items:center;padding:0 9px;border:1px solid #2c2c33;border-radius:7px;background:#151519;color:#c4c6cc;font-size:10px}.mutedlabel{color:#666974;font-weight:400;text-transform:none;letter-spacing:0}.nextsceneadvanced{margin:9px 0 0!important;background:#0d0e11!important}.nextsceneadvanced summary{padding:8px 10px!important;font-size:8px!important}.nextsceneadvanced>div{padding:9px 10px!important}.nextsceneopts{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:8px}.nextsceneopt{display:flex;align-items:flex-start;gap:7px;padding:7px 8px;border:1px solid #292a30;border-radius:7px;background:#0d0e11;color:#a9abb3;font-size:8.5px;line-height:1.35}.nextsceneopt input{width:auto;margin:1px 0 0;accent-color:var(--accent);flex:0 0 auto}.nextscenepreview{display:none;margin-top:10px;border:1px solid #303139;border-radius:9px;overflow:hidden;background:#08080a}.nextscenepreview.show{display:grid;grid-template-columns:minmax(0,1fr) 178px}.nextscenepreview img{display:block;width:100%;max-height:420px;object-fit:contain;background:#050506;cursor:zoom-in}.nextscenepreviewmeta{padding:10px;border-left:1px solid #292a30;font-size:8.5px;color:#8e9099;line-height:1.5}.nextscenepreviewmeta b{color:#d4d5da}.nextscenepreviewmeta button{width:100%;margin-top:7px;padding:8px 9px;font-size:8px}.nextscenepreviewmeta .inlinebtn{margin-top:7px}.nscontext{min-height:108px!important}.nsinstruction{min-height:108px!important}@media(max-width:700px){.nextscenegrid,.nextsceneopts{grid-template-columns:1fr}.nextscenepreview.show{grid-template-columns:1fr}.nextscenepreviewmeta{border-left:0;border-top:1px solid #292a30}}
    .uimodal{display:none;position:fixed;inset:0;z-index:1800;background:rgba(0,0,0,.68);align-items:center;justify-content:center;padding:18px}.uimodal.show{display:flex}.uidialog{width:min(430px,calc(100vw - 30px));background:#111114;border:1px solid #34353d;border-radius:10px;box-shadow:0 20px 70px #000c;overflow:hidden}.uihead{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:10px 12px;border-bottom:1px solid #282930}.uihead b{font-size:9.5px;letter-spacing:1.2px;color:#b9bac1;text-transform:uppercase}.uiclose{width:28px;height:28px;padding:0;background:#23242a;color:#aaa;border:1px solid #34353d;border-radius:6px}.uibody{padding:12px}.uimessage{color:#b6b8c0;font-size:10px;line-height:1.55;white-space:pre-wrap}.uiinput{margin-top:10px;height:36px}.uiactions{display:flex;justify-content:flex-end;gap:6px;padding:0 12px 12px}.uiactions button{width:auto;min-width:78px;padding:8px 11px;font-size:9px}.uicancel{background:#25262c;color:#c8c9ce}.uiconfirm.danger{background:#4a1e20;color:#ffb0b0;border:1px solid #7a3034}.uiconfirm.neutral{background:#29292f;color:#ddd}.adultlegal{font-size:9.5px;color:#aeb0b8;line-height:1.5}.adultcheck{display:flex;align-items:flex-start;gap:8px;margin:9px 0;color:#c4c6cd;font-size:9.5px;line-height:1.45}.adultcheck input{width:auto;flex:0 0 auto;margin-top:2px;accent-color:var(--accent)}.adultnotice{margin-top:10px;padding:8px;border:1px solid #37321d;background:#17150d;color:#aaa17d;border-radius:7px;font-size:8.5px;line-height:1.45}
    .imageslots{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:2px}.imageslot{position:relative;height:112px;border:1px dashed #34353d;border-radius:8px;background:#09090b;overflow:hidden;display:flex;align-items:center;justify-content:center;cursor:pointer;outline:none}.imageslot:hover,.imageslot:focus{border-color:#666974}.imageslot.has-image{border-style:solid}.imageslot img{display:none;width:100%;height:100%;object-fit:cover;background:#050506}.imageslot.has-image img{display:block}.slotempty{text-align:center;color:#656872;font-size:9px;letter-spacing:.8px;pointer-events:none}.slotempty b{display:block;color:#9698a1;font-size:10px;margin-bottom:3px}.imageslot.has-image .slotempty{display:none}.slottrash{display:none;position:absolute;right:5px;top:5px;z-index:4;width:24px;height:24px;padding:0;border-radius:6px;background:#18181dcc;color:#d6d7dc;border:1px solid #42434b;font-size:11px;line-height:1}.imageslot.has-image .slottrash{display:block}.slottrash:hover{background:#351719;color:#ff7777;border-color:#763336}.slotbadge{position:absolute;left:5px;bottom:5px;z-index:3;padding:3px 5px;border-radius:4px;background:#08090bcc;color:#ddd;font-size:7.5px;letter-spacing:.5px;pointer-events:none}.imageslot:not(.has-image) .slotbadge{display:none}.imgmodal{display:none;position:fixed;inset:0;z-index:1700;background:rgba(0,0,0,.88);padding:26px;align-items:center;justify-content:center}.imgmodal.show{display:flex}.imgmodal img{max-width:calc(100vw - 52px);max-height:calc(100vh - 52px);object-fit:contain;border-radius:8px;box-shadow:0 20px 80px #000}.imgmodalclose{position:absolute;right:20px;top:18px;width:38px;height:38px;padding:0;border-radius:50%;background:#202126;color:#ddd;border:1px solid #454750;font-size:16px}
    #status{position:relative;min-width:0;height:100%;display:flex;align-items:center;padding-bottom:3px}.row{display:flex;align-items:center;gap:7px;font-size:8.5px;min-width:0;width:100%}.row #stxt{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#c1c2c8}.dot{width:6px;height:6px;flex:0 0 6px;border-radius:50%;background:#5fd68a}.dot.live{background:var(--accent);animation:p 1.3s infinite}.dot.err{background:#ff6b6b}@keyframes p{50%{opacity:.25}}.bar{position:absolute;left:0;right:0;bottom:2px;height:2px;background:#1d1e22;border-radius:2px;overflow:hidden}.bar i{display:block;height:100%;background:var(--accent);width:0;transition:width .25s}
    .gpuoverlay{position:absolute;right:10px;top:10px;z-index:5;width:132px;background:#0c0d11d9;border:1px solid #303139;border-radius:8px;backdrop-filter:blur(8px);box-shadow:0 8px 24px #0007;overflow:hidden}.gpuoverlayhead{height:27px;display:flex;align-items:center;justify-content:space-between;padding:0 6px 0 8px;border-bottom:1px solid #282930}.gpuoverlaytitle{font-size:6.8px;letter-spacing:.9px;color:#858791;font-weight:800}.gpuoverlaytoggle{width:22px!important;height:20px!important;padding:0!important;margin:0!important;border-radius:5px!important;background:#1c1d22!important;color:#aeb0b8!important;border:1px solid #303139!important;font-size:10px!important}.gpugrid{display:flex;flex-direction:column;align-items:stretch;gap:0;min-width:0}.gpucard{height:24px;display:grid;grid-template-columns:34px minmax(0,1fr);align-items:center;gap:6px;padding:0 8px;border-top:1px solid #202126}.gpucard:first-child{border-top:0}.gpuk{font-size:5.8px;color:#63656e;letter-spacing:.45px;text-transform:uppercase}.gpuv{font-size:8px;white-space:nowrap;color:#d1d2d7;text-align:right;overflow:hidden;text-overflow:ellipsis}.gpuv.busy{color:var(--accent)}.gpuv.hot{color:#ffb36b}.gpuoverlay.minimized{width:auto}.gpuoverlay.minimized .gpugrid{display:none}.gpuoverlay.minimized .gpuoverlayhead{border-bottom:0;padding-left:7px}.gpuoverlay.minimized .gpuoverlaytitle{font-size:6.5px}
    .chrometools{display:flex;align-items:center;gap:4px}.chrometools button{width:auto;height:25px;margin:0;padding:0 8px;background:#17181c;color:#bfc0c6;border:1px solid #2d2e34;border-radius:6px;font-size:7px;font-weight:800}.chrometools button:hover{border-color:#50525b;color:#fff}.chrometools .count{color:var(--accent);margin-left:3px}
    .stagearea{position:relative;min-height:0;min-width:0;height:100%;overflow:hidden}.stagearea #vwrap{height:100%;min-height:0}#vwrap{border:1px solid var(--line);border-radius:8px;background:#070708;display:flex;align-items:center;justify-content:center;overflow:hidden}#empty{color:#3a3c43;font-size:8.5px}video{width:100%;height:100%;object-fit:contain;background:#000}.stagecontrols{position:absolute;left:10px;top:10px;z-index:6;display:none;align-items:center;gap:6px}.stageclear,.stagegrab{position:static;width:auto!important;height:27px!important;padding:0 8px!important;background:#111217d9!important;color:#aeb0b8!important;border:1px solid #303139!important;border-radius:6px!important;font-size:7px!important;opacity:.82;backdrop-filter:blur(7px)}.stageclear:hover,.stagegrab:hover{opacity:1;color:#fff!important}.stagegrab{background:#221f11df!important;border-color:#62531f!important;color:#e8d071!important;font-weight:800!important}.stagegrab.working{pointer-events:none;opacity:.55}
    .tclip{position:relative}.tclip.dragging{opacity:.35}.tclip.drop-before{box-shadow:inset 3px 0 0 var(--accent)}.tclip.drop-after{box-shadow:inset -3px 0 0 var(--accent)}.ttools{position:absolute;right:5px;top:5px;display:flex;gap:4px;z-index:3}.ttools button{width:24px;height:24px;padding:0;border-radius:50%;background:#241718;color:#ff6b6b;border:1px solid #6b2c2c;font-size:11px}.dragbadge{position:absolute;left:5px;top:5px;background:#111c;color:#c9c9cf;border:1px solid #363840;border-radius:5px;padding:3px 5px;font-size:7.5px;z-index:3}.timeline.drop-target{outline:1px dashed var(--accent);outline-offset:3px}
    .floatpanel{display:none;position:fixed;z-index:1190;width:min(310px,calc(100vw - 20px));background:#0d0d10;border:1px solid #2a2b31;border-radius:9px;box-shadow:0 14px 40px #000b;overflow:hidden}.floatpanel.history{left:14px;top:70px}.floatpanel.queue{right:14px;bottom:14px;width:min(330px,calc(100vw - 20px))}.floatpanel.minimized .floatbody{display:none}.floathead{display:flex;align-items:center;gap:6px;padding:6px 7px;border-bottom:1px solid #24252b;cursor:move;user-select:none;min-height:31px}.floatpanel.minimized .floathead{border-bottom:0}.floatgrip{color:#80828c;letter-spacing:1px;font-size:8px}.floattitle{font-size:8.5px;color:#989aa4;font-weight:800;letter-spacing:1.3px;text-transform:uppercase;flex:1}.floatcount{color:var(--accent);font-size:8px}.floatactions{display:flex;gap:4px}.floatactions button{width:auto;margin:0;background:#25262c;color:#ddd;padding:4px 6px;font-size:7px}.floatbody{padding:5px;max-height:190px;overflow:auto}.historyitem,.queueitem{display:grid;grid-template-columns:42px minmax(0,1fr) auto;gap:6px;align-items:center;border:1px solid #292a30;border-radius:6px;background:#151518;padding:4px;margin-bottom:4px}.historyitem{cursor:grab}.historyitem:active{cursor:grabbing}.histthumb,.qthumb{width:42px;height:36px;border-radius:4px;background:#090a0c;overflow:hidden}.histthumb img,.qthumb img{width:100%;height:100%;object-fit:cover}.histmain,.qmain{min-width:0}.histstatus,.qstatus{font-size:8.5px;color:#dedfe4;font-weight:800}.histsub,.qsub{font-size:7px;color:#777983;margin-top:1px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.historyitem .trash{width:24px;height:24px;border-radius:50%;padding:0;background:#281718;color:#ff6b6b;border:1px solid #782f31;font-size:9px}.historyitem .recallprompt,.tclip .recallprompt{width:auto;height:24px;border-radius:5px;padding:0 7px;background:#24252a;color:#c9cbd2;border:1px solid #363840;font-size:6.5px;font-weight:800;letter-spacing:.4px}.queueitem .cancel{width:auto;height:25px;border-radius:5px;padding:0 8px;background:#281718;color:#ff8585;border:1px solid #782f31;font-size:7px;font-weight:800;letter-spacing:.45px}.queueitem .stoprun{width:auto;height:25px;border-radius:5px;padding:0 8px;background:#3a1818;color:#ff9a9a;border:1px solid #8b3737;font-size:7px;font-weight:800;letter-spacing:.45px}.queuehealth{font-size:6px;color:#8f939d;border:1px solid #30323a;border-radius:4px;padding:2px 4px;margin-left:4px}.queuehealth.busy{color:#f1c34d;border-color:#725b1d}.queuehealth.warn{color:#ff9a9a;border-color:#7d3333;background:#2a1515}.queueprogress{height:3px;border-radius:999px;background:#24252a;margin-top:3px;overflow:hidden}.queueprogress i{display:block;height:100%;background:var(--accent);width:0}.floatempty{padding:15px 8px;text-align:center;color:#5f616a;font-size:8px}.addhist{font-size:6.5px;color:#9a9ca4;margin-top:2px}.queuebadge{color:var(--accent);font-weight:800}
    .timelinebox{position:relative;border:1px solid var(--line);border-radius:8px;background:#0e0e11;padding:6px 8px;min-width:0;height:138px;display:grid;grid-template-rows:27px minmax(0,1fr);overflow:hidden}.timelinehead{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:0;min-height:0}.timelineheading{display:flex;align-items:baseline;gap:8px;min-width:0}.timelinehead .title{font-size:9px;font-weight:800;letter-spacing:1px;color:#a0a1a9;text-transform:uppercase;white-space:nowrap}.timelinecontext{font-size:7.5px;color:#62646d;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.timelineactions{display:flex;align-items:center;gap:4px;flex-wrap:wrap;justify-content:flex-end}.timelineactions button,.timelineactions a{height:24px;width:auto;margin:0;border-radius:6px;background:#18191d;color:#bfc0c6;border:1px solid #2b2c31;padding:0 7px;font-size:7px;line-height:25px;text-decoration:none;font-weight:800;white-space:nowrap}.timelineactions button:hover,.timelineactions a:hover{border-color:#555862;color:#fff}.timelineactions button.primary{background:var(--accent);border-color:var(--accent);color:#111}.timelineactions button.compile{background:#24200f;border-color:#66551d;color:#e8ce6b}.timelineactions button.compile:not(:disabled):hover{border-color:var(--accent);color:var(--accent)}.timelineactions button.danger{background:#211516;border-color:#522b2d;color:#d98989}.timelineactions button.danger:not(:disabled):hover{border-color:#8a3e42;color:#ff9a9f}.timelineactions button:disabled,.timelineactions a.disabled{background:#17181c;color:#555761;border-color:#24252a;pointer-events:none}.sequenceselect{display:none;height:22px;max-width:150px;margin:0;padding:2px 24px 2px 6px;border:1px solid #292a2f;border-radius:5px;background:#141519;color:#bfc0c6;font-size:7.2px;line-height:18px}.sequenceselect.show{display:block}.timeline{--timeline-clip-width:136px;display:flex;align-items:stretch;gap:6px;overflow-x:auto;overflow-y:hidden;min-height:0;height:100%;padding:2px 0 8px;scroll-behavior:smooth;overscroll-behavior-x:contain;scrollbar-width:thin;scrollbar-color:#555862 #17181c;touch-action:pan-x pan-y}.timeline::-webkit-scrollbar{display:block!important;height:8px!important}.timeline::-webkit-scrollbar-track{background:#17181c;border-radius:999px}.timeline::-webkit-scrollbar-thumb{background:#555862;border:2px solid #17181c;border-radius:999px}.timeline::-webkit-scrollbar-thumb:hover{background:#777a84}.tclip{min-width:var(--timeline-clip-width);max-width:var(--timeline-clip-width);border:1px solid #2a2b31;border-radius:7px;background:#0b0b0d;overflow:hidden;cursor:pointer;height:100%;transition:min-width .12s ease,max-width .12s ease}.tclip:hover{border-color:#484a53}.tclip:last-child{border-color:#725d25}.timelinecontrols{display:flex;align-items:center;gap:3px;margin-right:2px}.timelinecontrols button{min-width:24px!important;width:24px!important;padding:0!important;font-size:10px!important}.timelinecontrols .timelinepan{font-size:9px!important}.timelinezoomreadout{min-width:36px;text-align:center;color:#777982;font-size:7px;font-weight:800;font-family:ui-monospace,Menlo,monospace;user-select:none}.tthumb{height:48px;background:#050506;display:flex;align-items:center;justify-content:center}.tthumb img{width:100%;height:100%;object-fit:cover}.tinfo{padding:5px 6px;font-size:7.5px;color:#777982;line-height:1.28}.tinfo b{color:#c7c8cd}.timelineempty{display:flex;align-items:center;justify-content:center;min-width:100%;height:100%;color:#555761;font-size:8.5px}.timelinefoot{display:none}.projectpopover{display:none;position:absolute;right:8px;top:42px;z-index:40;width:min(360px,calc(100% - 16px));padding:9px;background:#0d0d10;border:1px solid #303139;border-radius:8px;box-shadow:0 14px 36px #000c}.projectpopover.show{display:block}.projectpophead{display:flex;align-items:center;justify-content:space-between;margin-bottom:7px;color:#b6b8c0;font-size:9px;letter-spacing:.8px;text-transform:uppercase}.projectpophead button{width:24px;height:24px;padding:0;background:#202126;color:#bbb;border:1px solid #303139}.projectpopover label{font-size:7px;margin:6px 0 3px}.projectline{display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:5px;margin-bottom:5px}.projectline input,.projectline select{height:29px;padding:5px 7px;font-size:9px}.projectline button{height:29px;width:auto;padding:0 8px;background:#202126;color:#c7c8cd;border:1px solid #303139;font-size:7.5px}.projectline button:hover{border-color:#555862;color:#fff}.projectline button.disabled{color:#4e5058;border-color:#25262b;pointer-events:none}.projectdanger{width:100%;height:29px;margin-top:4px;background:#1d1516;color:#d98989;border:1px solid #522b2d;font-size:7.5px}.timeline sub{font-size:7px}.tclip .ttrim{width:27px!important;height:24px!important;padding:0!important;border-radius:5px!important;background:#211e12!important;color:#e8ce6b!important;border:1px solid #62531d!important;font-size:10px!important}.tclip .ttrim:hover{border-color:var(--accent)!important;color:var(--accent)!important}.tclip.trimmed{border-color:#66551d}.ttrimmark{color:#d7bb5d;font-size:6.5px;font-weight:800;letter-spacing:.3px}.trimdialog{width:min(620px,calc(100vw - 30px))}.trimvideo{display:block;width:100%;max-height:290px;background:#050506;border:1px solid #292a30;border-radius:8px}.trimsummary{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;margin:8px 0;color:#8d8f98;font-size:8.5px}.trimsummary b{color:#e2c35e}.trimgrid{display:grid;grid-template-columns:1fr 1fr;gap:10px}.trimfield{border:1px solid #292a30;border-radius:8px;background:#0d0e11;padding:9px}.trimfield label{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:0 0 7px;font-size:8px;color:#999ba4;text-transform:uppercase;letter-spacing:.7px}.trimfield input[type=number]{width:82px;height:28px;margin:0;padding:4px 6px;font-size:9px}.trimfield input[type=range]{width:100%;padding:0;margin:3px 0 0;accent-color:var(--accent)}.trimhint{margin-top:8px;color:#656872;font-size:8px;line-height:1.45}.trimactionsleft{margin-right:auto}.trimactionsleft button{background:#24200f;color:#e8ce6b;border:1px solid #66551d}@media(max-width:620px){.trimgrid{grid-template-columns:1fr}.trimvideo{max-height:220px}}
    *{scrollbar-width:none}*::-webkit-scrollbar{display:none;width:0;height:0}
    .consolebox{display:none;position:fixed;right:16px;top:72px;z-index:1220;width:min(720px,calc(100vw - 32px));border:1px solid #303139;border-radius:9px;background:#060607;overflow:hidden;box-shadow:0 18px 60px #000c}.consolehead{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:7px 9px;border-bottom:1px solid var(--line);color:#81838c;font-size:9.5px}.consoleactions{display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end}.consolehead button{width:auto;margin:0;background:#29292f;color:#bbb;padding:5px 9px;font-size:9px;border-radius:5px}.consolebox pre{margin:0;padding:8px 9px;height:240px;overflow:auto;white-space:pre-wrap;word-break:break-word;color:#c8c9ce;font:9.5px/1.4 ui-monospace,Menlo,monospace}.consolebox.collapsed pre{display:none}.consolebox.collapsed .consolehead{border-bottom:0}
    #err{display:none;white-space:pre-wrap;color:#ff8a8a;font-size:10px;max-height:180px;overflow:auto;border:1px solid #3a2020;background:#160e0e;padding:10px;border-radius:8px}
    .storageradios{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-top:4px}.storageradio{display:flex;align-items:center;gap:6px;margin:0;color:#b9bbc2;font-size:9px;cursor:pointer;text-transform:none;letter-spacing:0}.storageradio input{width:auto;margin:0;accent-color:var(--accent)}.storageradio input:disabled+span{opacity:.55}
    .footerlink{display:block;text-align:center;color:#62646d;text-decoration:none;font-size:9px;margin:6px 0 2px}.footerlink:hover{color:var(--accent)}
    @media(max-width:1100px){.topdock{grid-template-columns:minmax(160px,1fr) auto}.main{grid-template-rows:36px minmax(0,1fr) 138px}.gpuoverlay{right:7px;top:7px}}
    @media(max-width:850px){body{overflow:auto}.wrap{height:auto;grid-template-columns:1fr}.side{border-right:0;border-bottom:1px solid var(--line);max-height:none}.main{height:auto;overflow:visible;grid-template-rows:auto 420px 152px;min-height:0}.topdock{grid-template-columns:1fr}.floatpanel.history{left:8px;top:48px}.floatpanel.queue{right:8px;bottom:8px}.timelinehead{align-items:flex-start}.timelineactions{justify-content:flex-start}.projectpopover{left:8px;right:8px;width:auto}.projectline{grid-template-columns:1fr auto}.imageslot{height:126px}.refimageslots{grid-template-columns:1fr 1fr}.consolebox{left:8px;right:8px;top:56px;width:auto}}
    /* Keep the title and actions visible even when the editor needs to scroll. */
    .trimmodal{padding:clamp(6px,2vmin,18px)}
    .trimdialog{display:flex;flex-direction:column;max-width:100%;max-height:100%}
    .trimdialog .uihead,.trimdialog .uiactions{flex:none}
    .trimdialog .uihead{padding:6px 12px}
    .trimdialog .uiclose{flex:none}
    .trimdialog .uiactions{flex-wrap:wrap;padding:8px 12px;border-top:1px solid var(--line)}
    .trimdialog .uibody{min-height:0;overflow:auto;overscroll-behavior:contain;scrollbar-width:thin}
    .trimdialog .uibody::-webkit-scrollbar{display:block;width:6px}
    .trimdialog .uibody::-webkit-scrollbar-thumb{background:#454751;border-radius:4px}
    .trimcontrols,.trimfield{min-width:0}
    .trimvideo{object-fit:contain;max-height:clamp(130px,calc(100dvh - 430px),290px)}
    .trimsummary,.trimfield label,.trimhint{font-size:10px}
    .trimhint{color:#9497a3}
    @media(min-width:440px){.trimgrid{grid-template-columns:repeat(2,minmax(0,1fr))}}
    @media(min-width:640px) and (max-height:720px){
      .trimdialog{width:min(984px,100%)}
      .trimdialog .uibody{display:grid;grid-template-columns:minmax(0,1fr) minmax(380px,1fr);gap:14px;align-items:center;padding:10px 12px}
      .trimvideo{height:clamp(150px,calc(100dvh - 136px),290px);max-height:none}
      .trimsummary{margin-top:0}
    }
    @media(max-height:400px){
      .trimdialog .uihead,.trimdialog .uiactions{padding:4px 10px}
      .trimdialog .uibody{padding:6px 10px}
      .trimfield{padding:6px}
    }
    .refvideoeditorhint{font-size:10px;color:#a5a6ad}
    .refvideotrimlabel{font-size:10px}
    .refvideoassign label{margin-top:0}
    @media(max-height:400px){
      .refvideomarkbuttons,.refvideoassign,.refvideoeditorhint{margin-top:4px}
    }
    .refmatch{display:flex;align-items:center;gap:6px;color:#e5e6eb;cursor:pointer}
    .refmatch input{width:auto;margin:0;accent-color:var(--accent)}
    .refvideomarkbuttons button{padding:8px 5px;font-size:11px}
    @media(max-width:439px){
      .refvideoassign,.refvideomarkbuttons{grid-template-columns:1fr}
    }
    </style></head><body><div class=wrap>
    <div class=side>
    <a class=brand href="https://missinglink.build" target="_blank" rel="noopener"><img id=logo src="https://raw.githubusercontent.com/PotentiallyARobot/MissingLink-Extras/main/image-edit-studio/static/app_logo.png?v=2" alt="" onerror="this.style.display='none'"><span><span class=ml>MISSINGLINK</span> <span class=st>MINIMAX H3</span></span></a>

    <div class=card><div class="cardtitle modelcardtitle"><span>Model Mode · <span id=arch_label>AUTO GPU</span></span><button id=adult_mode_btn type=button hidden aria-hidden=true tabindex=-1></button></div><div class=cardbody>
    <input id=input_mode type=hidden value=fl2va>
    <div class=modetabs><button id=tab_fl2va class="modetab active" type=button>CURRENT · KEYFRAMES</button><button id=tab_ref2va class=modetab type=button>REF2VA · REFERENCES</button></div>

    <label>Base model</label>
    <select id=model_profile_select>
      <option value=stock_quality>BUILT-IN MINIMAX H3</option>
    </select>
    <button id=hf_model_toggle class=inlinebtn type=button>+ HF BASE MODEL</button>
    <div id=hf_model_box class=hfmodelbox>
      <label>Hugging Face source</label><input id=hf_model_repo type=text placeholder="owner/repo · repo URL · tree URL · direct model-file URL" autocomplete=off>
      <div class=hfmodelgrid><div><label>Revision</label><input id=hf_model_revision type=text value="main" autocomplete=off></div><div><label>Mode</label><select id=hf_model_mode><option value=both selected>both</option><option value=fl2va>current</option><option value=ref2va>ref2va</option></select></div></div>
      <label>Model file</label><select id=hf_model_file disabled><option value="">CHECK REPO first</option></select>
      <div class=hfmodelactions><button id=hf_model_inspect class=inlinebtn type=button>CHECK REPO</button><button id=hf_model_install type=button disabled>DOWNLOAD + USE</button><button id=hf_model_delete class=inlinebtn type=button>DELETE SELECTED</button><button id=hf_cache_clear class=inlinebtn type=button>CLEAR DOWNLOAD CACHE</button></div>
      <div class=hfprogress><i id=hf_model_progress></i></div><div id=hf_model_progress_text class=hfprogresstext>Paste whatever Hugging Face link you have. The Studio will normalize the repo, revision and direct file path when possible.</div>
    </div>

    <div class=hint id=mode_hint>The tabs select the input / conditioning workflow. The Base model menu selects the checkpoint.</div>
    <div class=hint id=model_profile_hint>Stock H3 · matching files ready.</div>
    <div id=profile_download_wrap style="display:none;margin-top:8px">
      <div class=hfprogress><i id=profile_download_progress></i></div>
      <div id=profile_download_text class=hfprogresstext>Preparing model download…</div>
    </div>
    </div></div>

    <div class=card><div class=cardtitle>Prompt</div><div class=cardbody>
    <textarea id=prompt placeholder="Describe the shot, motion, camera, environment, soundscape and music..."></textarea>
    <div class=autopromptrow><button id=auto_prompt_btn type=button>✦ AUTO PROMPT</button><button id=next_scene_btn type=button>▣ NEXT SCENE</button><button id=auto_prompt_settings class=gear type=button title="Auto Prompt settings">⚙</button></div>
    <div class=hint id=auto_prompt_hint><b>RAW LOCAL is the default.</b> GENERATE uses your text locally. Follow Video 1 adds its displayed direction when enabled. ✦ AUTO PROMPT is optional and runs only when you click it.</div>
    </div></div>

    <div class=card><div class=cardtitle>Input + Output</div><div class=cardbody>
    <input class=hiddenfile type=file id=first_frame accept="image/*"><input class=hiddenfile type=file id=last_frame accept="image/*">
    <input class=hiddenfile type=file id=ref_image_1 accept="image/*"><input class=hiddenfile type=file id=ref_image_2 accept="image/*"><input class=hiddenfile type=file id=ref_image_3 accept="image/*"><input class=hiddenfile type=file id=ref_image_4 accept="image/*"><input class=hiddenfile type=file id=ref_image_5 accept="image/*"><input class=hiddenfile type=file id=ref_image_6 accept="image/*"><input class=hiddenfile type=file id=ref_image_7 accept="image/*"><input class=hiddenfile type=file id=ref_image_8 accept="image/*"><input class=hiddenfile type=file id=ref_image_9 accept="image/*">
    <input class=hiddenfile type=file id=ref_video_1 accept="video/*"><input class=hiddenfile type=file id=ref_video_2 accept="video/*"><input class=hiddenfile type=file id=ref_video_3 accept="video/*">
    <input class=hiddenfile type=file id=ref_audio_1 accept="audio/*"><input class=hiddenfile type=file id=ref_audio_2 accept="audio/*"><input class=hiddenfile type=file id=ref_audio_3 accept="audio/*">

    <div id=mode_panel_fl2va class="modepanel active">
      <div class=imageslots>
        <div id=first_slot class=imageslot role=button tabindex=0 aria-label="First frame image slot"><img id=first_preview alt="First frame"><div class=slotempty><b>FIRST FRAME</b>click to upload</div><span class=slotbadge>FIRST</span><button id=first_trash class=slottrash type=button title="Clear first frame">⌫</button></div>
        <div id=last_slot class=imageslot role=button tabindex=0 aria-label="Last frame image slot"><img id=last_preview alt="Last frame"><div class=slotempty><b>LAST FRAME</b>click to upload</div><span class=slotbadge>LAST</span><button id=last_trash class=slottrash type=button title="Clear last frame">⌫</button></div>
      </div>
      <div class=hint>CURRENT / KEYFRAMES: zero, one, or two keyframe anchors using the model selected above.</div>
      <div class=switchrow><input id=auto_aspect type=checkbox checked><label for=auto_aspect>fit canvas to first-frame aspect</label></div>
      <div class=g2><div><label>Short edge</label><input id=short_edge type=number value=768 step=32 min=256></div><div><label>Image fit</label><select id=image_fit><option value=cover selected>cover / crop</option><option value=contain>contain</option><option value=stretch>stretch</option></select></div></div>
    </div>

    <div id=mode_panel_ref2va class=modepanel>
      <label class=refmatch><input id=ref_follow type=checkbox autocomplete=off>Start on Picture 1 and follow Video 1</label>
      <div id=ref_follow_details class=hint hidden>
        The first frame uses the full picture, padded if needed. Output matches the video trim and aspect ratio. H3 generates the motion. Studio adds the following direction before your prompt.
        <div id=ref_follow_instruction>Start with &lt;Picture 1&gt; and preserve its subject and appearance. Follow the movement, timing, framing and camera path of &lt;Video 1&gt; throughout the shot.</div>
      </div>
      <div class=g2><div><label for=ref_first_guide>First-frame anchor</label><select id=ref_first_guide><option value="0">None</option><option value="1">Picture 1</option><option value="2">Picture 2</option><option value="3">Picture 3</option><option value="4">Picture 4</option><option value="5">Picture 5</option><option value="6">Picture 6</option><option value="7">Picture 7</option><option value="8">Picture 8</option><option value="9">Picture 9</option></select></div><div><label for=ref_last_guide>Last-frame anchor</label><select id=ref_last_guide><option value="0">None</option><option value="1">Picture 1</option><option value="2">Picture 2</option><option value="3">Picture 3</option><option value="4">Picture 4</option><option value="5">Picture 5</option><option value="6">Picture 6</option><option value="7">Picture 7</option><option value="8">Picture 8</option><option value="9">Picture 9</option></select></div></div>
      <div class=hint>Apply pictures as timed guides at frame 0 and the final frame. Keep a stable identity picture and add shot compositions separately.</div>
      <label><input id=ref_video_audio type=checkbox> Include reference-video soundtracks</label>
      <div class=hint>Off keeps standalone voice samples numbered Audio 1, Audio 2, Audio 3. When on, video soundtracks occupy the first Audio numbers. Reuse the same clean voice reference for each character.</div>
      <label>Reference images</label>
      <div class=refimageslots>
        <div id=ref_image_slot_1 class="imageslot refslot" role=button tabindex=0 aria-label="Reference image slot 1"><img id=ref_image_preview_1 alt="Reference image 1"><div class=slotempty><b>REF IMAGE 1</b>click to upload</div><span class=slotbadge>P1</span><button id=ref_image_trash_1 class=slottrash type=button title="Clear reference image 1">⌫</button></div>
        <div id=ref_image_slot_2 class="imageslot refslot" role=button tabindex=0 aria-label="Reference image slot 2"><img id=ref_image_preview_2 alt="Reference image 2"><div class=slotempty><b>REF IMAGE 2</b>click to upload</div><span class=slotbadge>P2</span><button id=ref_image_trash_2 class=slottrash type=button title="Clear reference image 2">⌫</button></div>
        <div id=ref_image_slot_3 class="imageslot refslot" role=button tabindex=0 aria-label="Reference image slot 3"><img id=ref_image_preview_3 alt="Reference image 3"><div class=slotempty><b>REF IMAGE 3</b>click to upload</div><span class=slotbadge>P3</span><button id=ref_image_trash_3 class=slottrash type=button title="Clear reference image 3">⌫</button></div>
        <div id=ref_image_slot_4 class="imageslot refslot" role=button tabindex=0 aria-label="Reference image slot 4"><img id=ref_image_preview_4 alt="Reference image 4"><div class=slotempty><b>REF IMAGE 4</b>click to upload</div><span class=slotbadge>P4</span><button id=ref_image_trash_4 class=slottrash type=button title="Clear reference image 4">⌫</button></div>
        <div id=ref_image_slot_5 class="imageslot refslot" role=button tabindex=0 aria-label="Reference image slot 5"><img id=ref_image_preview_5 alt="Reference image 5"><div class=slotempty><b>REF IMAGE 5</b>click to upload</div><span class=slotbadge>P5</span><button id=ref_image_trash_5 class=slottrash type=button title="Clear reference image 5">⌫</button></div>
        <div id=ref_image_slot_6 class="imageslot refslot" role=button tabindex=0 aria-label="Reference image slot 6"><img id=ref_image_preview_6 alt="Reference image 6"><div class=slotempty><b>REF IMAGE 6</b>click to upload</div><span class=slotbadge>P6</span><button id=ref_image_trash_6 class=slottrash type=button title="Clear reference image 6">⌫</button></div>
        <div id=ref_image_slot_7 class="imageslot refslot" role=button tabindex=0 aria-label="Reference image slot 7"><img id=ref_image_preview_7 alt="Reference image 7"><div class=slotempty><b>REF IMAGE 7</b>click to upload</div><span class=slotbadge>P7</span><button id=ref_image_trash_7 class=slottrash type=button title="Clear reference image 7">⌫</button></div>
        <div id=ref_image_slot_8 class="imageslot refslot" role=button tabindex=0 aria-label="Reference image slot 8"><img id=ref_image_preview_8 alt="Reference image 8"><div class=slotempty><b>REF IMAGE 8</b>click to upload</div><span class=slotbadge>P8</span><button id=ref_image_trash_8 class=slottrash type=button title="Clear reference image 8">⌫</button></div>
        <div id=ref_image_slot_9 class="imageslot refslot" role=button tabindex=0 aria-label="Reference image slot 9"><img id=ref_image_preview_9 alt="Reference image 9"><div class=slotempty><b>REF IMAGE 9</b>click to upload</div><span class=slotbadge>P9</span><button id=ref_image_trash_9 class=slottrash type=button title="Clear reference image 9">⌫</button></div>
      </div>
      <div class=g2><div><label>Ref image size</label><select id=ref_image_size><option value=match selected>match</option><option value=max>max fidelity</option></select></div><div><label>Reference budget</label><div class=hint style="margin-top:9px">Up to 9 images, 3 videos, 3 audio clips.</div></div></div>
      <div class=reffilelist>
        <div class=reffilerow><div class=reffilerowhead><div class=reffilerowtitle>Reference Video 1</div><div class=reffilename id=ref_video_name_1>No video selected</div></div><div id=ref_video_preview_wrap_1 class=refvideopreviewwrap role=button tabindex=0 aria-label="Edit reference video 1"><video id=ref_video_preview_1 class=refvideopreview muted playsinline preload=metadata></video><span class=refvideoeditbadge>EDIT</span></div><div id=ref_video_trim_label_1 class=refvideotrimlabel>No trim</div><div class=reffileactions><button id=ref_video_pick_1 class=inlinebtn type=button>CHOOSE</button><button id=ref_video_clear_1 class="inlinebtn refclear" type=button>⌫ CLEAR</button></div></div>
        <div class=reffilerow><div class=reffilerowhead><div class=reffilerowtitle>Reference Video 2</div><div class=reffilename id=ref_video_name_2>No video selected</div></div><div id=ref_video_preview_wrap_2 class=refvideopreviewwrap role=button tabindex=0 aria-label="Edit reference video 2"><video id=ref_video_preview_2 class=refvideopreview muted playsinline preload=metadata></video><span class=refvideoeditbadge>EDIT</span></div><div id=ref_video_trim_label_2 class=refvideotrimlabel>No trim</div><div class=reffileactions><button id=ref_video_pick_2 class=inlinebtn type=button>CHOOSE</button><button id=ref_video_clear_2 class="inlinebtn refclear" type=button>⌫ CLEAR</button></div></div>
        <div class=reffilerow><div class=reffilerowhead><div class=reffilerowtitle>Reference Video 3</div><div class=reffilename id=ref_video_name_3>No video selected</div></div><div id=ref_video_preview_wrap_3 class=refvideopreviewwrap role=button tabindex=0 aria-label="Edit reference video 3"><video id=ref_video_preview_3 class=refvideopreview muted playsinline preload=metadata></video><span class=refvideoeditbadge>EDIT</span></div><div id=ref_video_trim_label_3 class=refvideotrimlabel>No trim</div><div class=reffileactions><button id=ref_video_pick_3 class=inlinebtn type=button>CHOOSE</button><button id=ref_video_clear_3 class="inlinebtn refclear" type=button>⌫ CLEAR</button></div></div>
        <div class=reffilerow><div class=reffilerowhead><div class=reffilerowtitle>Reference Audio 1</div><div class=reffilename id=ref_audio_name_1>No audio selected</div></div><div class=reffileactions><button id=ref_audio_pick_1 class=inlinebtn type=button>CHOOSE</button><button id=ref_audio_clear_1 class="inlinebtn refclear" type=button>⌫ CLEAR</button></div></div>
        <div class=reffilerow><div class=reffilerowhead><div class=reffilerowtitle>Reference Audio 2</div><div class=reffilename id=ref_audio_name_2>No audio selected</div></div><div class=reffileactions><button id=ref_audio_pick_2 class=inlinebtn type=button>CHOOSE</button><button id=ref_audio_clear_2 class="inlinebtn refclear" type=button>⌫ CLEAR</button></div></div>
        <div class=reffilerow><div class=reffilerowhead><div class=reffilerowtitle>Reference Audio 3</div><div class=reffilename id=ref_audio_name_3>No audio selected</div></div><div class=reffileactions><button id=ref_audio_pick_3 class=inlinebtn type=button>CHOOSE</button><button id=ref_audio_clear_3 class="inlinebtn refclear" type=button>⌫ CLEAR</button></div></div>
      </div>
      <div class="hint refmodehint" id=ref2va_hint>Fill each reference type consecutively from slot 1. Missing prompt references are rejected. Maximum 12 files combined. Control-video selections must be 2–15s each and at most 15s combined; longer source clips are fine when trimmed in the video editor. Use subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape and non_diegetic_music sections. Mix one shared music track across the final edit.</div>
    </div>

    <div class=g2><div><label>Width</label><input id=width type=number value=768 step=32 min=32 autocomplete=off></div><div><label>Height</label><input id=height type=number value=768 step=32 min=32 autocomplete=off></div></div>
    <div class=g2><div><label>Delivery resolution</label><select id=delivery_resolution><option value="native">Native render only</option><option value="2k">2K packaged output</option><option value="4k" selected>4K packaged output</option></select></div><div><label>Duration</label><input id=duration type=number value=7 step=0.1 min=0.21 max=149.7 autocomplete=off></div></div>
    <div class=hint id=delivery_hint>Projection LoRAs render at 1536×672, then optional 2K/4K delivery packaging exports a headset-friendly file. Non-projection renders keep their native size.</div>
    <div class=g2><div><label>Motion pace</label><div class=motionline><input id=playback_speed type=range value=1 min=0.75 max=2 step=0.05><span id=motion_pace_value class=slidervalue>1.00×</span></div></div><div></div></div>
    <input id=length_mode type=hidden value=seconds><input id=frames type=hidden value=481>
    <div class=hint id=durhint></div>
    <div class=hint><b>Motion pace:</b> 1.00× keeps native H3 timing. Higher values generate more model-time and retime it back to the requested duration, reducing the “slow-motion” feel without changing the final clip length.</div>
    <input id=use_stage_last type=hidden value=0>
    <input id=timeline_action type=hidden value=new>
    <label><input id=review_before_timeline type=checkbox checked> Review take before adding to timeline</label>
    <div class=hint>New takes stay in History. Play the full video with audio, then add accepted takes from History.</div>

    <div style="margin-top:11px;padding-top:9px;border-top:1px solid #24252a">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px">
        <div style="font-size:8px;font-weight:800;letter-spacing:.8px;color:#a7a9b0;text-transform:uppercase">Clip continuity · optional</div>
        <label class=switchrow style="margin:0"><input id=continuity_enabled type=checkbox autocomplete=off><span style="font-size:9px;color:#aaa">ENABLE CONTINUATION</span></label>
      </div>
      <div id=continuity_options hidden>
        <label for=continuation_mode>Continuation method</label>
        <select id=continuation_mode>
          <option value=frame>Last frame · existing behavior</option>
          <option value=motion>Motion context · video + audio</option>
          <option value=masked>Masked A/V · freeze-aware FL2VA</option>
        </select>
        <div id=continuity_motion_options class=g2 hidden>
          <div><label for=continuation_context>Video context</label><select id=continuation_context><option value=5>5 frames</option><option value=22 selected>22 frames · recommended</option><option value=39>39 frames</option><option value=56>56 frames</option></select></div>
          <div><label for=continuation_audio_context>Audio context</label><select id=continuation_audio_context><option value=24>1 second</option><option value=48>2 seconds</option><option value=72>3 seconds</option></select></div>
        </div>
        <div id=continuity_latent_options hidden>
          <div class=hint>Enable before generating the first clip in a new sequence. Saves video/audio checkpoints for later continuation. Use native motion pace 1.00× and denoise 1.0. Duration is new footage, rounded to H3's frame grid.</div>
          <details><summary>Seamless export settings</summary>
            <div class=g2><div><label for=seam_video_frames>Video blend · frames</label><input id=seam_video_frames type=number value=4 min=0 max=16 step=1></div><div><label for=seam_audio_ms>Audio de-click · ms</label><input id=seam_audio_ms type=number value=15 min=0 max=100 step=1></div></div>
            <label><input id=seam_luminance type=checkbox> Match brightness at joins</label>
            <div class=hint>Brightness matching is optional; start with it off. These controls apply to SEAMLESS EXPORT, which rebuilds the chain from its saved checkpoints. COMPILE remains a fast preview. Zero disables either blend.</div>
          </details>
          <div class=hint>First use downloads the selected continuation tools. Old clips without checkpoints need a new latent-enabled starter. Same model and resolution throughout a chain.</div>
        </div>
      </div>
      <div class=switchrow><input id=continuity_keep_seed type=checkbox autocomplete=off><label for=continuity_keep_seed>reuse previous clip seed</label></div>
      <div class=hint id=continuity_hint><b>OFF:</b> GENERATE makes a fully independent clip. When enabled, the next GENERATE uses the previous timeline clip's lossless final frame as its first-frame anchor. No latent data is carried between clips.</div>
    </div>
    </div></div>

    <details open><summary>Storage</summary><div>
      <label>Save outputs to</label>
      <div class=storageradios role=radiogroup aria-label="Output storage">
        <label class=storageradio><input id=storage_local name=output_storage type=radio value=local><span>Local · temporary</span></label>
        <label class=storageradio><input id=storage_drive name=output_storage type=radio value=drive><span>Google Drive · persistent</span></label>
      </div>
      <div id=storage_status class=hint style="margin-top:7px">Checking output storage…</div>
    </div></details>

    <div class=card><div class=cardtitle>Generation Presets</div><div class=cardbody>
    <div class=preset3>
      <button id=fastpreset class="inlinebtn active"><span class=presetname>FAST</span><span class=presetsub>Recommended</span></button>
      <button id=ultrafastpreset class=inlinebtn><span class=presetname>ULTRA</span><span class=presetsub>Max speed</span></button>
      <button id=qualitypreset class=inlinebtn><span class=presetname>QUALITY</span><span class=presetsub>Best quality</span></button>
      <button id=mediumpreset class=inlinebtn><span class=presetname>MEDIUM</span><span class=presetsub>8-step quality</span></button>
    </div>
    <div class=hint id=preset_hint><b>FAST</b> · recommended default</div>
    </div></div>

    <details><summary>Sampling</summary><div>
    <div class=g2><div><label>Steps</label><input id=steps type=number value=4 min=1></div><div><label>Denoise</label><input id=denoise type=number value=1 step=0.01 min=0 max=1></div></div>
    <div class=g2><div><label>Sampler</label><select id=sampler_name></select></div><div><label>Scheduler</label><select id=scheduler></select></div></div>
    <label>Seed</label><div style="display:grid;grid-template-columns:1fr 64px;gap:8px"><input id=seed type=number value=42><button id=rnd class=inlinebtn style="margin:0">RAND</button></div>
    <div class=g2><div><label>Video shift</label><input id=shift_video type=number value=6 step=.01 min=.01 max=100></div><div><label>Audio shift</label><input id=shift_audio type=number value=3 step=.01 min=.01 max=100></div></div>
    <div style="margin-top:10px">
      <div style="display:flex;align-items:end;justify-content:space-between;gap:10px">
        <label style="margin:0">Sparse attention %</label>
        <input id=sparse_percent type=number value=5 min=0 max=100 step=.5 style="width:92px;text-align:right">
      </div>
      <input id=sparse_slider type=range min=0 max=100 step=.5 value=5 style="width:100%;padding:0;margin-top:8px">
      <div class=hint id=sparsehint><b>Ultra Fast uses 5% sparse attention.</b> Fast and Quality use dense attention by default; you can still override this manually.</div>
    </div>
    </div></details>

    <details open><summary>Model + LoRA Rack</summary><div>
    <label>Transformer</label><select id=unet></select>
    <label>Weight dtype</label><select id=weight_dtype><option>default</option><option>fp8_e4m3fn</option><option>fp8_e4m3fn_fast</option><option>fp8_e5m2</option></select>

    <div id=unified_lora_rows class=lorarack></div>
    <div class=loratools style="grid-template-columns:1fr 72px 42px"><button id=install_lora type=button>+ ADD LORA</button><button id=reset_loras type=button>RESET</button><button id=refresh type=button>↻</button></div>
    <div class=hint>Paste an HF repo, full HF URL, direct .safetensors URL, or CivitAI model/version URL. The Studio discovers the files, shows download progress, then adds the LoRA as a card. OFF = 0.00 · ON = 1.00; numeric strength remains fully editable.</div>
    </div></details>

    <div id=ml_access_card style="margin:10px 0 8px;border:1px solid #4a3b12;background:linear-gradient(135deg,#19170d,#121214);border-radius:10px;padding:11px;box-shadow:0 8px 26px rgba(0,0,0,.18)">
      <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:10px">
        <div style="min-width:0;flex:1">
          <b id=ml_access_label style="display:block;font-size:9px;color:#f1d56d;letter-spacing:.04em">Checking Notebook access…</b>
          <div id=ml_access_sub style="font-size:7.7px;line-height:1.45;color:#a2a4ab;margin-top:4px">15 free H3 generations · verified Gmail · no card required.</div>
        </div>
        <a id=ml_upgrade_link href="https://missinglink.build/notebook-pro/start?source=h3-studio&model=minimax-h3&placement=always-on-subscribe" target="_blank" rel="noopener" style="display:none;flex:0 0 auto;background:#E8A917;color:#09090B;text-decoration:none;font:800 8px 'JetBrains Mono',monospace;border-radius:7px;padding:8px 9px;white-space:nowrap;box-shadow:0 5px 16px rgba(232,169,23,.18)">SUBSCRIBE NOW →</a>
      </div>
      <div id=ml_upgrade_pitch style="display:none;margin-top:8px;padding-top:8px;border-top:1px solid #292718;font-size:7.4px;line-height:1.5;color:#8f9198">
        <b style="color:#ddd">Go unlimited with Notebook Pro.</b> Unlimited H3 generations + the full MissingLink notebook library. <span style="color:#f1d56d">7 days free</span>, then $20/month · cancel anytime.
      </div>
    </div>
    <button id=go>+ ADD GENERATION TO QUEUE</button>
    <a class=footerlink href="https://missinglink.build/studio" target="_blank" rel="noopener">missinglink.build/studio</a>
    </div>

    <div class=main>
    <div class=topdock>
      <div id=status><div class=row><span class=dot></span><span id=stxt>ready</span></div><div class=bar><i id=pb></i></div></div>
      <div class=chrometools>
        <button id=show_history type=button>HISTORY <span id=history_launch_count class=count></span></button>
        <button id=show_queue type=button>QUEUE <span id=queue_launch_count class=count></span></button>
        <button id=show_console type=button>LOG</button>
      </div>
    </div>
    <div class=stagearea>
      <div id=stage_controls class=stagecontrols>
        <button id=clear_stage class=stageclear type=button>CLEAR STAGE</button>
        <button id=stage_last_to_first class=stagegrab type=button title="Use the last visible frame of the staged clip as the FL2VA first-frame input">LAST → FIRST</button>
      </div>
      <aside id=gpu_overlay class=gpuoverlay aria-label="GPU telemetry">
        <div class=gpuoverlayhead><span class=gpuoverlaytitle>GPU STATS</span><button id=gpu_overlay_toggle class=gpuoverlaytoggle type=button title="Minimize GPU stats">−</button></div>
        <div class=gpugrid>
          <div class=gpucard><div class=gpuk>GPU</div><div class=gpuv id=gpu_util>--</div></div>
          <div class=gpucard><div class=gpuk>VRAM</div><div class=gpuv id=gpu_vram>--</div></div>
          <div class=gpucard><div class=gpuk>MEM</div><div class=gpuv id=gpu_memutil>--</div></div>
          <div class=gpucard><div class=gpuk>TEMP</div><div class=gpuv id=gpu_temp>--</div></div>
          <div class=gpucard><div class=gpuk>POWER</div><div class=gpuv id=gpu_power>--</div></div>
          <div class=gpucard><div class=gpuk>CLOCK</div><div class=gpuv id=gpu_clock>--</div></div>
        </div>
      </aside>
      <div id=vwrap><div id=empty>generated video appears here</div></div>
      <div id=meta class=hint></div>
      <div id=err></div>
    </div>
    <div class=timelinebox>
      <div class=timelinehead>
        <div class=timelineheading><div class=title>Timeline</div><div id=timeline_context class=timelinecontext>Sequence 1 · 0 clips · 0.00 s</div><select id=sequence_select class=sequenceselect aria-label="Active sequence"></select></div>
        <div class=timelineactions>
          <div class=timelinecontrols aria-label="Timeline navigation and zoom">
            <button id=timeline_pan_left class=timelinepan type=button title="Scroll timeline left" aria-label="Scroll timeline left">◀</button>
            <button id=timeline_zoom_out type=button title="Zoom timeline out" aria-label="Zoom timeline out">−</button>
            <span id=timeline_zoom_readout class=timelinezoomreadout>100%</span>
            <button id=timeline_zoom_in type=button title="Zoom timeline in" aria-label="Zoom timeline in">+</button>
            <button id=timeline_pan_right class=timelinepan type=button title="Scroll timeline right" aria-label="Scroll timeline right">▶</button>
          </div>
          <button id=timeline_retry>↻ RETRY</button>
          <button id=timeline_new_sequence>+ SEQUENCE</button>
          <button id=project_menu_btn>PROJECT ▾</button>
          <button id=timeline_compile class=compile type=button disabled>⧉ COMPILE</button>
          <button id=timeline_seamless class=compile type=button disabled>SEAMLESS EXPORT</button>
          <button id=timeline_clear class=danger type=button disabled>⌫ CLEAR</button>
        </div>
      </div>
      <div id=timeline class=timeline tabindex="0" aria-label="Timeline clips. Scroll horizontally; Control or Command plus mouse wheel zooms."><div class=timelineempty>Drop a History clip here or generate the first clip.</div></div>
      <div id=timeline_foot class=timelinefoot>0 clips · 0.00 s</div>
      <div id=project_popover class=projectpopover>
        <div class=projectpophead><b>Project</b><button id=project_pop_close type=button>×</button></div>
        <label>Project name</label>
        <div class=projectline><input id=project_name type=text value="Current Project" placeholder="Current Project"><button id=project_save>SAVE</button></div>
        <div class=projectline><button id=project_download class=disabled type=button>EXPORT JSON</button><button id=timeline_duplicate type=button>DUPLICATE SEQUENCE</button></div>
        <label>Saved projects</label>
        <div class=projectline><select id=project_select><option value="">No saved timelines yet</option></select><button id=project_load>LOAD</button><button id=project_refresh title="Refresh">↻</button></div>
        <div id=timeline_project_hint class=hint>Autosaved project.</div>
      </div>
    </div>
    </div></div>
    <div class=consolebox id=consolebox style="display:none"><div class="consolehead floathead"><span class=floatgrip>⠿</span><span style="flex:1">LIVE CONSOLE</span><div class=consoleactions><button id=copyconsole type=button>COPY</button><button id=clearconsole type=button>CLEAR</button><button id=minconsole type=button>HIDE</button></div></div><pre id=console></pre></div>
    <section id=history_panel class="floatpanel history" aria-label="Generation history" style="display:none">
      <div class=floathead><span class=floatgrip>⠿</span><span class=floattitle>History</span><span id=history_count class=floatcount>0</span><div class=floatactions><button id=history_expand type=button>⛶ Expand</button><button id=history_hide type=button>▼ Hide</button></div></div>
      <div id=history_body class=floatbody><div class=floatempty>No completed generations yet.</div></div>
    </section>
    <section id=queue_panel class="floatpanel queue" aria-label="Generation queue" style="display:none">
      <div class=floathead><span class=floatgrip>⠿</span><span class=floattitle>Queue</span><span id=queue_count class=floatcount>0</span><div class=floatactions><button id=queue_clear type=button>✕ Cancel queued</button><button id=queue_hide type=button>▼ Hide</button></div></div>
      <div id=queue_body class=floatbody><div class=floatempty>Queue is empty.</div></div>
    </section>
    <div id=image_view_modal class=imgmodal role=dialog aria-modal=true aria-label="Image preview"><button id=image_view_close class=imgmodalclose type=button>✕</button><img id=image_view_full alt="Full size reference image"></div>
    <div id=ref_video_modal class="uimodal trimmodal" role=dialog aria-modal=true aria-labelledby=ref_video_modal_title>
      <div class="uidialog trimdialog">
        <div class=uihead><b id=ref_video_modal_title>Reference video editor</b><button id=ref_video_modal_close class=uiclose type=button>✕</button></div>
        <div class=uibody>
          <video id=ref_video_editor class=trimvideo controls playsinline preload=metadata></video>
          <div class=trimcontrols>
            <div class=trimsummary><span id=ref_video_editor_range>0.00–0.00 s</span><span id=ref_video_editor_length><b>0.00 s</b> selected</span></div>
            <div class=trimgrid>
              <div class=trimfield><label>Start time <input id=ref_video_start_num type=number min=0 step=.01 value=0></label><input id=ref_video_start_range aria-label="Start time slider" type=range min=0 max=1 step=.01 value=0></div>
              <div class=trimfield><label>Stop time <input id=ref_video_end_num type=number min=0 step=.01 value=1></label><input id=ref_video_end_range aria-label="Stop time slider" type=range min=0 max=1 step=.01 value=1></div>
            </div>
            <div class=refvideomarkbuttons><button id=ref_video_mark_in type=button>SET START = CURRENT FRAME</button><button id=ref_video_mark_out type=button>SET STOP = CURRENT FRAME</button></div>
            <div class=refvideoassign><div><label for=ref_video_assign_slot>Reference image slot</label><select id=ref_video_assign_slot><option value=1>Picture 1</option><option value=2>Picture 2</option><option value=3>Picture 3</option><option value=4>Picture 4</option><option value=5>Picture 5</option><option value=6>Picture 6</option><option value=7>Picture 7</option><option value=8>Picture 8</option><option value=9>Picture 9</option></select></div><button id=ref_video_assign_frame type=button>USE CURRENT FRAME</button></div>
            <label class=refmatch><input id=ref_video_match type=checkbox autocomplete=off><span id=ref_video_match_label>Match output duration and aspect ratio</span></label>
            <div class=refvideoeditorhint>Select 2–15 s per clip, 15 s total. Use <b id=ref_video_tag></b> for motion in your prompt.</div>
          </div>
        </div>
        <div class=uiactions><div class=trimactionsleft><button id=ref_video_full_clip type=button>FULL CLIP</button></div><button id=ref_video_modal_cancel class=uicancel type=button>Cancel</button><button id=ref_video_modal_apply class="uiconfirm neutral" type=button>Apply</button></div>
      </div>
    </div>
    <div id=auto_prompt_modal class=apmodal role=dialog aria-modal=true aria-labelledby=ap_title>
      <div class=apdialog>
        <div class=aphead><b id=ap_title>AUTO PROMPT SETTINGS</b><button id=ap_close class=apclose type=button>✕</button></div>
        <label>Saved instruction profile</label>
        <select id=ap_profile_select></select>
        <label>Profile name</label>
        <div class=approfilerow><input id=ap_profile_name type=text placeholder="e.g. Handheld realism"><button id=ap_profile_save type=button>SAVE / UPDATE</button><button id=ap_profile_delete type=button>DELETE</button></div>
        <label>OpenAI model</label>
        <select id=ap_model>
          <option value="gpt-5.6-terra" selected>GPT-5.6 Terra · balanced</option>
          <option value="gpt-5.6-sol">GPT-5.6 Sol · highest quality</option>
          <option value="gpt-5.6-luna">GPT-5.6 Luna · fastest / lowest cost</option>
          <option value="__custom__">Custom model ID…</option>
        </select>
        <div id=ap_custom_wrap><label>Custom model ID</label><input id=ap_custom_model type=text placeholder="gpt-5.6-terra"></div>
        <label>Additional Auto Prompt instructions</label>
        <textarea id=ap_extra placeholder="Examples: keep it one continuous handheld shot; no music; preserve wardrobe exactly; emphasize realistic body physics; always end on a close-up..."></textarea>
        <div id=ap_key_status class=apstatus>Checking OPENAI_API_KEY…</div>
        <div class=hint>The generated text follows MiniMax H3's timeline + soundscape + music format and visually inspects attached first/last frames. Your API key is read server-side and is never sent to the browser.</div>
        <div class=apactions><button id=ap_cancel class=inlinebtn type=button>Cancel</button><button id=ap_save type=button>Save settings</button></div>
      </div>
    </div>
    <div id=next_scene_modal class=apmodal role=dialog aria-modal=true aria-labelledby=next_scene_title>
      <div class="apdialog wide">
        <div class=aphead><b id=next_scene_title>NEXT SCENE · STORY DIRECTOR</b><button id=next_scene_close class=apclose type=button>✕</button></div>
        <div class=nextsceneheadrow>
          <div><label>Director</label><select id=next_scene_director><option value="gpt-5.6-terra" selected>GPT-5.6 Terra</option><option value="gpt-5.6-sol">GPT-5.6 Sol</option></select></div>
          <div><label>Scene budget</label><div id=next_scene_budget class=nextscenebudget>director fits the beat to H3</div></div>
        </div>
        <label>Direction <span class=mutedlabel>optional — leave blank for autonomous story continuation</span></label>
        <textarea id=next_scene_instruction class=nsinstruction placeholder="Optional: tell the director what should happen next. If blank, it follows the tracked story arc, unresolved threads, previous frames, and recent MiniMax prompts."></textarea>
        <details class=nextsceneadvanced>
          <summary>Story memory + render settings</summary>
          <div>
            <label>Story bible / continuity notes</label>
            <textarea id=next_scene_context class=nscontext placeholder="Optional durable guidance: character facts, wardrobe, location rules, tone, plot destination, visual rules…"></textarea>
            <div class=nextscenegrid>
              <div><label>Image engine</label><select id=next_scene_model><option value="gpt-image-2.5-flare" selected>GPT-Image-2.5 Flare</option><option value="gpt-image-2.5-sunburst">GPT-Image-2.5 Sunburst</option></select></div>
              <div><label>Render quality</label><select id=next_scene_quality><option value=auto selected>auto</option><option value=high>high</option><option value=xhigh>xhigh</option><option value=max>max</option><option value=medium>medium</option><option value=low>low</option></select></div>
            </div>
            <div class=nextsceneopts>
              <label class=nextsceneopt><input id=next_scene_use_timeline type=checkbox checked><span><b>Use sequence history</b><br>Recent completed H3 prompts feed the story director.</span></label>
              <label class=nextsceneopt><input id=next_scene_use_stage type=checkbox checked><span><b>Use previous frame</b><br>Continuity is planned and audited against the active sequence’s last frame.</span></label>
            </div>
          </div>
        </details>
        <div id=next_scene_status class=apstatus>Ready. The director plans the beat → builds an H3 endpoint → audits/repairs → validates the MiniMax prompt.</div>
        <div id=next_scene_preview_wrap class=nextscenepreview>
          <img id=next_scene_preview alt="Generated next scene" title="Click to view full size">
          <div class=nextscenepreviewmeta><div id=next_scene_preview_info></div></div>
        </div>
        <div class=apactions><button id=next_scene_cancel class=inlinebtn type=button>Close</button><button id=next_scene_generate type=button>AUTO NEXT SCENE</button></div>
      </div>
    </div>
    <div id=lora_install_modal class=apmodal role=dialog aria-modal=true aria-labelledby=lora_install_title>
      <div class=apdialog>
        <div class=aphead><b id=lora_install_title>ADD LORA</b><button id=lora_install_close class=apclose type=button>✕</button></div>
        <label>Source</label>
        <input id=lora_source type=text placeholder="HF owner/repo · full HF URL · direct .safetensors URL · CivitAI model/version URL" autocomplete=off>
        <div class=g2>
          <div><label>HF revision</label><input id=lora_revision type=text value="main" autocomplete=off></div>
          <div><label>Detected source</label><input id=lora_source_type type=text value="not checked" readonly></div>
        </div>
        <label>LoRA file</label>
        <select id=lora_candidate disabled><option value="">CHECK SOURCE first</option></select>
        <div class=hfmodelactions><button id=lora_check_source class=inlinebtn type=button>CHECK SOURCE</button><button id=lora_download_btn type=button disabled>DOWNLOAD + ADD</button></div>
        <div class=hfprogress><i id=lora_download_progress></i></div>
        <div id=lora_download_text class=hfprogresstext>Paste whatever source link you have. Direct HF file links and CivitAI version links are preselected automatically when possible.</div>
        <div class=hint>HF_TOKEN is only needed for private/gated Hugging Face files. CIVITAI_API_KEY is optional and is only needed when CivitAI itself requires authentication for the selected file.</div>
      </div>
    </div>
    <div id=clip_trim_modal class="uimodal trimmodal" role=dialog aria-modal=true aria-labelledby=clip_trim_title>
      <div class="uidialog trimdialog">
        <div class=uihead><b id=clip_trim_title>Trim timeline clip</b><button id=clip_trim_close class=uiclose type=button>✕</button></div>
        <div class=uibody>
          <video id=clip_trim_video class=trimvideo controls preload=metadata></video>
          <div class=trimcontrols>
            <div class=trimsummary><span id=clip_trim_range>Frames 1–1</span><span id=clip_trim_length><b>0.00 s</b> selected</span></div>
            <div class=trimgrid>
              <div class=trimfield>
                <label>Start frame <input id=clip_trim_start_num type=number min=1 step=1 value=1></label>
                <input id=clip_trim_start type=range min=1 max=1 step=1 value=1 aria-label="Clip start frame">
              </div>
              <div class=trimfield>
                <label>End frame <input id=clip_trim_end_num type=number min=1 step=1 value=1></label>
                <input id=clip_trim_end type=range min=1 max=1 step=1 value=1 aria-label="Clip end frame">
              </div>
            </div>
            <div class=trimhint>Non-destructive trim: shorten the clip, or extend it back toward its original first/last frame. The original render stays in History.</div>
          </div>
        </div>
        <div class=uiactions><div class=trimactionsleft><button id=clip_trim_reset type=button>FULL CLIP</button></div><button id=clip_trim_cancel class=uicancel type=button>Cancel</button><button id=clip_trim_apply class="uiconfirm neutral" type=button>Apply trim</button></div>
      </div>
    </div>
    <div id=ui_modal class=uimodal role=dialog aria-modal=true aria-labelledby=ui_modal_title>
      <div class=uidialog>
        <div class=uihead><b id=ui_modal_title>Dialog</b><button id=ui_modal_close class=uiclose type=button>✕</button></div>
        <div class=uibody>
          <div id=ui_modal_message class=uimessage></div>
          <input id=ui_modal_input class=uiinput type=text autocomplete=off style="display:none">
        </div>
        <div class=uiactions>
          <button id=ui_modal_cancel class=uicancel type=button>Cancel</button>
          <button id=ui_modal_confirm class=uiconfirm type=button>OK</button>
        </div>
      </div>
    </div>
    <div id=adult_gate_modal hidden><input id=adult_ack_age type=checkbox><input id=adult_ack_law type=checkbox><input id=adult_ack_consent type=checkbox><button id=adult_gate_close type=button></button><button id=adult_gate_cancel type=button></button><button id=adult_gate_accept type=button disabled></button></div>

    <div id=ml_upgrade_modal role=dialog aria-modal=true aria-labelledby=ml_upgrade_title style="display:none;position:fixed;inset:0;z-index:99999;background:rgba(0,0,0,.68);align-items:center;justify-content:center;padding:18px">
      <div style="width:min(430px,calc(100vw - 36px));background:#111113;border:1px solid #3b3420;border-radius:14px;padding:20px;box-shadow:0 22px 70px rgba(0,0,0,.55);position:relative">
        <button id=ml_upgrade_close type=button aria-label="Close" style="position:absolute;right:10px;top:8px;background:transparent;border:0;color:#7f8188;font-size:20px;padding:4px 7px;cursor:pointer">×</button>
        <div style="display:flex;gap:12px;align-items:center;padding-right:22px">
          <img src="https://missinglink.build/assets/missinglink_notebook_pro.png" alt="MissingLink Notebook Pro" style="width:58px;height:58px;object-fit:cover;border-radius:10px;border:1px solid #343019;flex:0 0 auto" onerror="this.style.display='none'">
          <div style="min-width:0">
            <div style="font-size:9px;letter-spacing:.12em;text-transform:uppercase;color:#E8A917;font-weight:800">15 free generations complete</div>
            <div id=ml_upgrade_title style="font-size:20px;line-height:1.15;font-weight:800;color:#f2f2f3;margin-top:6px">Keep creating for 7 days free.</div>
          </div>
        </div>
        <div style="font-size:12px;line-height:1.55;color:#a5a6ac;margin-top:9px">Notebook Pro unlocks unlimited H3 access and the full MissingLink notebook library.</div>
        <div style="margin-top:13px;padding:10px 11px;border:1px solid #292a30;border-radius:9px;background:#151518;font-size:11px;color:#d5d6da"><b style="color:#f1d56d">7-day free trial</b> · then $20/month · cancel anytime</div>
        <a id=ml_upgrade_modal_cta href="https://missinglink.build/notebook-pro/start?source=h3-studio&model=minimax-h3&placement=free-limit" target="_blank" rel="noopener" style="display:block;margin-top:12px;background:#E8A917;color:#09090B;text-align:center;text-decoration:none;border-radius:9px;padding:11px 14px;font:800 11px 'JetBrains Mono',monospace">SUBSCRIBE NOW · START 7-DAY FREE TRIAL →</a>
        <button id=ml_upgrade_later type=button style="width:100%;margin-top:7px;background:transparent;border:0;color:#777a84;font-size:10px;padding:7px;cursor:pointer">Not now</button>
      </div>
    </div>
    <script>
    const $=i=>document.getElementById(i);
    // Pause network polling after an auth rejection; never replay generation POSTs.
    const mlNativeFetch=window.fetch.bind(window);
    let mlAuthPaused=false;
    function mlShowAuthRecovery(){
      if(document.getElementById('ml_auth_recovery'))return;
      const panel=document.createElement('div');panel.id='ml_auth_recovery';
      panel.setAttribute('role','alert');
      panel.style.cssText='position:fixed;top:12px;left:5%;width:90%;z-index:99999;background:#252018;color:#fff;padding:16px;box-sizing:border-box;border:1px solid #e8a917';
      const message=document.createElement('p');
      message.textContent='MissingLink access could not be verified. Background requests are paused. Check access to reconnect; if your code changed, update MISSING_LINK_TOKEN in Colab Secrets and rerun the notebook cell. No generation will be resubmitted automatically.';
      const retry=document.createElement('button');retry.textContent='Check access and reconnect';
      retry.onclick=async()=>{
        retry.disabled=true;
        try{
          const response=await mlNativeFetch('/api/ml/access',{cache:'no-store',signal:AbortSignal.timeout(35000)});
          const access=await response.json();
          if(response.ok&&access.ok){window.location.reload();return}
          message.textContent=access.error||'Access is still unavailable. Check your MissingLink code in Colab Secrets, then rerun the notebook cell.';
        }catch(e){message.textContent='Could not reach the access service. Your current work has not been resubmitted. Try checking access again.'}
        finally{retry.disabled=false}
      };
      panel.append(message,retry);document.body.prepend(panel);
    }
    window.fetch=async(input,init)=>{
      const url=new URL(typeof input==='string'?input:input.url,window.location.href);
      const localApi=url.origin===window.location.origin&&url.pathname.startsWith('/api/');
      if(localApi&&mlAuthPaused)throw new Error('MissingLink access paused. Use Check access and reconnect.');
      const response=await mlNativeFetch(input,init);
      if(localApi&&response.status===401){
        mlAuthPaused=true;mlShowAuthRecovery();
      }
      return response;
    };

    const ML_UI_TELEMETRY_QUEUE=[];
    let ML_UI_TELEMETRY_TIMER=null;
    let ML_ACCESS_STATE=null;
    const ML_UPGRADE_URL='https://missinglink.build/notebook-pro/start?source=h3-studio&model=minimax-h3&placement=always-on-subscribe';
    function mlSafeTarget(el){
      if(!el)return '';
      if(el.id)return '#'+el.id;
      const tag=(el.tagName||'').toLowerCase();
      const txt=(el.getAttribute&&el.getAttribute('aria-label'))||
        ((tag==='button'||tag==='a'||tag==='summary')?(el.textContent||'').trim().replace(/\s+/g,' ').slice(0,120):'');
      return (txt||tag||'control').slice(0,180);
    }
    function mlControlMeta(el){
      if(!el)return {};
      const type=String(el.type||el.tagName||'').toLowerCase(),m={control_type:type};
      if(type==='checkbox'||type==='radio')m.checked=!!el.checked;
      else if(type==='file'){
        m.file_count=(el.files||[]).length;
        m.file_types=Array.from(el.files||[]).slice(0,12).map(f=>String(f.type||'').slice(0,80));
      }else if(type==='text'||type==='textarea'||type==='password'||el.tagName==='TEXTAREA'){
        m.chars=String(el.value||'').length;
      }else if(el.value!==undefined&&el.value!==null){
        m.value=String(el.value).slice(0,160);
      }
      return m;
    }
    function mlTrack(event,{action='',target='',meta={},active_ms=0,immediate=false}={}){
      if(mlAuthPaused)return; // Rejected submissions are recorded by the server.
      ML_UI_TELEMETRY_QUEUE.push({event:String(event||'').slice(0,64),surface:'notebook:h3',
        action:String(action||'').slice(0,100),target:String(target||'').slice(0,220),
        active_ms:Number(active_ms||0),meta:meta&&typeof meta==='object'?meta:{}});
      if(immediate)return mlFlushTelemetry();
      if(!ML_UI_TELEMETRY_TIMER)ML_UI_TELEMETRY_TIMER=setTimeout(mlFlushTelemetry,700);
    }
    async function mlFlushTelemetry(useBeacon=false){
      if(ML_UI_TELEMETRY_TIMER){clearTimeout(ML_UI_TELEMETRY_TIMER);ML_UI_TELEMETRY_TIMER=null}
      if(!ML_UI_TELEMETRY_QUEUE.length)return;
      const events=ML_UI_TELEMETRY_QUEUE.splice(0,30),body=JSON.stringify({events});
      if(useBeacon&&navigator.sendBeacon){try{navigator.sendBeacon('/api/ml/activity',new Blob([body],{type:'application/json'}));return}catch(e){}}
      try{await fetch('/api/ml/activity',{method:'POST',headers:{'Content-Type':'application/json'},body,keepalive:true})}catch(e){}
      if(ML_UI_TELEMETRY_QUEUE.length&&!useBeacon)ML_UI_TELEMETRY_TIMER=setTimeout(mlFlushTelemetry,500);
    }
    function mlRenderAccess(a){
      if(!a||!a.ok)return; ML_ACCESS_STATE=a;
      const label=$('ml_access_label'),sub=$('ml_access_sub'),up=$('ml_upgrade_link'),
            pitch=$('ml_upgrade_pitch'),card=$('ml_access_card');
      if(a.member){
        if(label)label.textContent='Notebook Pro · UNLIMITED H3';
        if(sub)sub.textContent='Subscription active · unlimited H3 generations and the full MissingLink notebook library are unlocked.';
        if(up)up.style.display='none';
        if(pitch)pitch.style.display='none';
        if(card){card.style.borderColor='#24472d';card.style.background='linear-gradient(135deg,#101a13,#121214)'}
      }else{
        const rem=Math.max(0,Number(a.remaining??0));
        if(label){
          label.textContent=rem>0
            ? `Starter · ${rem} of 15 free H3 generations left`
            : 'Free generation limit reached · upgrade to continue';
        }
        if(sub){
          if(rem<=0)sub.textContent='Keep creating without a generation cap. Subscribe now and unlock every MissingLink notebook.';
          else if(rem<=3)sub.textContent=`Only ${rem} free generation${rem===1?'':'s'} left. Subscribe now so your workflow does not stop at the limit.`;
          else if(rem<=7)sub.textContent=`${rem} free generations remain. Go unlimited anytime with Notebook Pro and unlock the full notebook library.`;
          else sub.textContent='Enjoy your starter generations, or subscribe now for unlimited H3 and the full MissingLink notebook library.';
        }
        if(up){
          up.style.display='inline-flex';
          up.href=a.upgrade_url||ML_UPGRADE_URL;
          up.textContent=rem<=0?'GO UNLIMITED NOW →':'SUBSCRIBE NOW →';
        }
        if(pitch)pitch.style.display='block';
        if(card){
          card.style.borderColor=rem<=3?'#76520d':'#4a3b12';
          card.style.background=rem<=3
            ? 'linear-gradient(135deg,#211907,#141214)'
            : 'linear-gradient(135deg,#19170d,#121214)';
        }
      }
    }
    function mlShowUpgradeModal(trigger='free_limit'){
      if(ML_ACCESS_STATE?.member)return;
      const m=$('ml_upgrade_modal');if(!m)return;
      m.style.display='flex';
      mlTrack('notebook_h3_upgrade_shown',{action:trigger,target:'#ml_upgrade_modal',meta:{free_used:ML_ACCESS_STATE?.used??5,free_remaining:ML_ACCESS_STATE?.remaining??0},immediate:true});
      setTimeout(()=>$('ml_upgrade_modal_cta')?.focus(),0);
    }
    function mlHideUpgradeModal(reason='dismissed'){
      const m=$('ml_upgrade_modal');if(m)m.style.display='none';
      mlTrack('notebook_h3_upgrade_dismissed',{action:reason,target:'#ml_upgrade_modal'});
    }
    async function mlRefreshAccess(){
      try{
        const r=await fetch('/api/ml/access',{cache:'no-store'}),a=await r.json();
        if(r.ok&&a.ok){mlRenderAccess(a);return a}
      }catch(e){}
      return null;
    }
    $('ml_upgrade_close')?.addEventListener('click',()=>mlHideUpgradeModal('close'));
    $('ml_upgrade_later')?.addEventListener('click',()=>mlHideUpgradeModal('not_now'));
    $('ml_upgrade_modal')?.addEventListener('click',e=>{if(e.target===$('ml_upgrade_modal'))mlHideUpgradeModal('backdrop')});
    $('ml_upgrade_modal_cta')?.addEventListener('click',()=>mlTrack('notebook_h3_upgrade_clicked',{action:'start_7_day_trial',target:'#ml_upgrade_modal_cta',meta:{free_used:ML_ACCESS_STATE?.used??5},immediate:true}));
    function mlGenerationUiMeta(){
      const mode=typeof currentModelMode==='function'?currentModelMode():($('input_mode')?.value||''),files=(id)=>($(id)?.files||[]).length;
      return {input_mode:mode,model_profile:typeof ACTIVE_MODEL_PROFILE!=='undefined'?ACTIVE_MODEL_PROFILE:'',
        performance_preset:typeof ACTIVE_PERF_PRESET!=='undefined'?ACTIVE_PERF_PRESET:'',
        prompt_chars:String($('prompt')?.value||'').length,width:Number($('width')?.value||0),height:Number($('height')?.value||0),
        duration:Number($('duration')?.value||0),frames:Number($('frames')?.value||0),steps:Number($('steps')?.value||0),
        seed:Number($('seed')?.value||0),sampler:$('sampler_name')?.value||'',scheduler:$('scheduler')?.value||'',
        sparse_percent:Number($('sparse_percent')?.value||0),first_frame:files('first_frame'),last_frame:files('last_frame'),
        ref_images:[1,2,3,4,5,6,7,8,9].reduce((n,i)=>n+files('ref_image_'+i),0),
        ref_videos:[1,2,3].reduce((n,i)=>n+files('ref_video_'+i),0),ref_audios:[1,2,3].reduce((n,i)=>n+files('ref_audio_'+i),0)};
    }
    document.addEventListener('click',e=>{
      const el=e.target&&e.target.closest?e.target.closest('button,a,summary,input[type="checkbox"],input[type="radio"]'):null;
      if(!el)return;
      mlTrack('notebook_h3_click',{action:'activate',target:mlSafeTarget(el),meta:{tag:(el.tagName||'').toLowerCase()}});
      if(el.id==='ml_upgrade_link')mlTrack('notebook_h3_upgrade_clicked',{action:'subscribe_now',target:'#ml_upgrade_link',
        meta:{free_used:ML_ACCESS_STATE?.used??null,free_remaining:ML_ACCESS_STATE?.remaining??null},immediate:true});
    },true);
    document.addEventListener('change',e=>{const el=e.target;if(el&&('value' in el))mlTrack('notebook_h3_control_change',{action:'change',target:mlSafeTarget(el),meta:mlControlMeta(el)})},true);
    window.addEventListener('error',e=>mlTrack('ui_error',{action:'window_error',target:'window',meta:{message:String(e.message||'').slice(0,180)}}));
    window.addEventListener('unhandledrejection',e=>mlTrack('unhandled_rejection',{action:'promise',target:'window',meta:{message:String(e.reason?.message||e.reason||'').slice(0,180)}}));
    setInterval(()=>{if(document.visibilityState==='visible')mlTrack('active_heartbeat',{action:'visible',target:'h3_ui',active_ms:15000})},15000);
    window.addEventListener('pagehide',()=>{mlTrack('session_exit',{action:'pagehide',target:'h3_ui'});mlFlushTelemetry(true)});
    mlTrack('notebook_h3_ui_opened',{action:'view',target:'MissingLink MiniMax H3',meta:{viewport_w:window.innerWidth,viewport_h:window.innerHeight},immediate:true});
    mlRefreshAccess();
    let job=null;
    let activeQueueJob=null;

    const TIMELINE_ZOOM_KEY='h3_timeline_zoom_width_v1';
    const TIMELINE_ZOOM_BASE=136;
    const TIMELINE_ZOOM_MIN=82;
    const TIMELINE_ZOOM_MAX=260;
    const TIMELINE_ZOOM_STEP=18;
    let TIMELINE_CLIP_WIDTH=TIMELINE_ZOOM_BASE;

    function timelineClampWidth(v){
      const n=Number(v);
      return Math.max(TIMELINE_ZOOM_MIN,Math.min(TIMELINE_ZOOM_MAX,Number.isFinite(n)?n:TIMELINE_ZOOM_BASE));
    }
    function applyTimelineZoom(width,{remember=true,preserveCenter=true}={}){
      const tl=$('timeline');if(!tl)return;
      const oldScrollWidth=Math.max(1,tl.scrollWidth);
      const oldCenter=tl.scrollLeft+tl.clientWidth/2;
      const centerRatio=oldCenter/oldScrollWidth;
      TIMELINE_CLIP_WIDTH=timelineClampWidth(width);
      tl.style.setProperty('--timeline-clip-width',TIMELINE_CLIP_WIDTH+'px');
      const readout=$('timeline_zoom_readout');
      if(readout)readout.textContent=Math.round(TIMELINE_CLIP_WIDTH/TIMELINE_ZOOM_BASE*100)+'%';
      if(remember){try{localStorage.setItem(TIMELINE_ZOOM_KEY,String(TIMELINE_CLIP_WIDTH))}catch(e){}}
      if(preserveCenter){
        requestAnimationFrame(()=>{
          const max=Math.max(0,tl.scrollWidth-tl.clientWidth);
          tl.scrollLeft=Math.max(0,Math.min(max,centerRatio*tl.scrollWidth-tl.clientWidth/2));
        });
      }
    }
    function timelineZoomBy(delta){applyTimelineZoom(TIMELINE_CLIP_WIDTH+delta)}
    function timelinePan(direction){
      const tl=$('timeline');if(!tl)return;
      const amount=Math.max(220,Math.round(tl.clientWidth*.72));
      tl.scrollBy({left:direction*amount,behavior:'smooth'});
    }
    function timelineAutoScrollFromPointer(clientX){
      const tl=$('timeline');if(!tl||tl.scrollWidth<=tl.clientWidth)return;
      const r=tl.getBoundingClientRect(),edge=Math.min(90,Math.max(45,r.width*.12));
      if(clientX<r.left+edge)tl.scrollLeft-=Math.max(12,(r.left+edge-clientX)*.45);
      else if(clientX>r.right-edge)tl.scrollLeft+=Math.max(12,(clientX-(r.right-edge))*.45);
    }
    function initTimelineViewport(){
      const tl=$('timeline');if(!tl)return;
      let saved=TIMELINE_ZOOM_BASE;
      try{const raw=Number(localStorage.getItem(TIMELINE_ZOOM_KEY));if(Number.isFinite(raw)&&raw>0)saved=raw}catch(e){}
      applyTimelineZoom(saved,{remember:false,preserveCenter:false});
      $('timeline_zoom_out').onclick=()=>timelineZoomBy(-TIMELINE_ZOOM_STEP);
      $('timeline_zoom_in').onclick=()=>timelineZoomBy(TIMELINE_ZOOM_STEP);
      $('timeline_pan_left').onclick=()=>timelinePan(-1);
      $('timeline_pan_right').onclick=()=>timelinePan(1);
      tl.addEventListener('wheel',e=>{
        if(e.ctrlKey||e.metaKey){
          e.preventDefault();
          timelineZoomBy(e.deltaY<0?TIMELINE_ZOOM_STEP:-TIMELINE_ZOOM_STEP);
          return;
        }
        if(tl.scrollWidth>tl.clientWidth&&Math.abs(e.deltaY)>Math.abs(e.deltaX)){
          const atLeft=tl.scrollLeft<=0&&e.deltaY<0;
          const atRight=tl.scrollLeft>=tl.scrollWidth-tl.clientWidth-1&&e.deltaY>0;
          if(!atLeft&&!atRight){e.preventDefault();tl.scrollLeft+=e.deltaY}
        }
      },{passive:false});
      tl.addEventListener('keydown',e=>{
        if(e.target!==tl)return;
        if(e.key==='ArrowLeft'){e.preventDefault();timelinePan(-1)}
        else if(e.key==='ArrowRight'){e.preventDefault();timelinePan(1)}
        else if((e.ctrlKey||e.metaKey)&&(e.key==='+'||e.key==='=')){e.preventDefault();timelineZoomBy(TIMELINE_ZOOM_STEP)}
        else if((e.ctrlKey||e.metaKey)&&e.key==='-'){e.preventDefault();timelineZoomBy(-TIMELINE_ZOOM_STEP)}
        else if((e.ctrlKey||e.metaKey)&&e.key==='0'){e.preventDefault();applyTimelineZoom(TIMELINE_ZOOM_BASE)}
      });
    }
    initTimelineViewport();

    $('rnd').onclick=e=>{e.preventDefault();$('seed').value=Math.floor(Math.random()*1e9)};

    const dot=k=>document.querySelector('.dot').className='dot '+(k||'');
    const say=t=>$('stxt').textContent=t;

    const MODEL_MODE_STORE_KEY='h3_model_mode_v86';
    const OUTPUT_STORAGE_STORE_KEY='h3_output_storage_v1';
    const STUDIO_CONFIG_SCHEMA=1;
    let DRIVE_CONFIG_STATUS={drive_connected:false,exists:false,config:null,error:''};

    function renderStorageState(state=window.H3META||{}){
      const mode=state.output_storage||'local',persistent=!!state.output_persistent;
      const a=$('storage_local'),b=$('storage_drive'),st=$('storage_status');
      if(a)a.checked=(mode==='local'&&!persistent);
      if(b)b.checked=(mode==='drive'||persistent);
      if(st){
        st.innerHTML=persistent
          ? `<b style="color:#79d394">Persistent:</b> ${esc(state.output_label||'Google Drive')} · generated videos, timelines and history survive runtime resets.`
          : `<b style="color:#e0a36d">Temporary:</b> ${esc(state.output_label||'/content/h3_out')} · fastest local I/O, but Colab can erase it when the runtime resets.`;
      }
    }
    async function setOutputStorage(mode,{quiet=false,remember=true}={}){
      const a=$('storage_local'),b=$('storage_drive'),target=mode==='drive'?b:a;
      if(a)a.disabled=true;if(b)b.disabled=true;
      try{
        const resp=await fetch('/api/storage',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode,migrate:true})});
        const data=await _readJsonResponse(resp,'Output storage');
        if(!resp.ok||data.error)throw new Error(data.error||`Storage switch failed (HTTP ${resp.status}).`);
        if(remember)localStorage.setItem(OUTPUT_STORAGE_STORE_KEY,mode);
        window.H3META={...(window.H3META||{}),...data};
        renderStorageState(data);
        const moved=Number(data.migrated_files||0);
        if(!quiet)say(`${mode==='drive'?'Google Drive':'local'} output storage active${moved?` · migrated ${moved} file(s)`:''}`);
        return data;
      }finally{if(a)a.disabled=false;if(b)b.disabled=false}
    }

    function currentModelMode(){return $('input_mode').value||localStorage.getItem(MODEL_MODE_STORE_KEY)||'fl2va'}

    function studioLoraStateSnapshot(){
      const out={};
      try{
        for(const [key,state] of LORA_CARD_STATE.entries()){
          const n=Number(state&&state.strength);
          if(Number.isFinite(n))out[String(key)]=n;
        }
      }catch(_){ }
      return out;
    }
    function buildStudioConfig(){
      return {
        schema:STUDIO_CONFIG_SCHEMA,
        model_profile:ACTIVE_MODEL_PROFILE||'stock_quality',
        unet:$('unet')?$('unet').value:'',
        input_mode:currentModelMode(),
        performance_preset:ACTIVE_PERF_PRESET||'fast',
        output_resolution:$('delivery_resolution')?$('delivery_resolution').value:(window.H3META?.delivery_resolution_default||'4k'),
        lora_state:studioLoraStateSnapshot(),
        continuity:{...continuitySettings(),continuation_mode:$('continuation_mode').value},
      };
    }
    async function loadDriveStudioConfig(){
      const resp=await fetch('/api/studio_config',{cache:'no-store'});
      const data=await _readJsonResponse(resp,'Drive Studio config');
      if(!resp.ok||data.error&&!data.ok)throw new Error(data.error||`Drive config failed (HTTP ${resp.status}).`);
      DRIVE_CONFIG_STATUS={drive_connected:!!data.drive_connected,exists:!!data.exists,config:data.config||null,error:data.error||''};
      return DRIVE_CONFIG_STATUS;
    }
    function restoreLoraStateFromConfig(raw){
      LORA_CARD_STATE.clear();
      if(raw&&typeof raw==='object'){
        for(const [key,value] of Object.entries(raw)){
          const n=Number(value);
          if(Number.isFinite(n)&&(String(key).startsWith('file:')||String(key).startsWith('catalog:'))){
            LORA_CARD_STATE.set(String(key),{strength:n});
          }
        }
      }
      renderNamedLoraRows(window.H3META||{});
    }
    async function restoreStudioConfig(cfg,m=window.H3META||{}){
      if(!cfg||typeof cfg!=='object')return false;
      let mode=(cfg.input_mode==='ref2va'?'ref2va':'fl2va');
      let profile=String(cfg.model_profile||'stock_quality');
      let cm=(m.custom_models||[]).find(x=>x.profile===profile)||null;

      // A saved custom checkpoint is only restored when it is actually installed in
      // this runtime. Otherwise the built-in model remains the safe startup default.
      if(profile!=='stock_quality'&&!cm){profile='stock_quality';cm=null}
      if(cm&&cm.mode==='fl2va')mode='fl2va';
      if(cm&&cm.mode==='ref2va')mode='ref2va';
      if(mode==='ref2va'&&m.ref2va_available===false)mode='fl2va';

      $('input_mode').value=mode;
      localStorage.setItem(MODEL_MODE_STORE_KEY,mode);
      ACTIVE_MODEL_PROFILE=profile;
      syncModelModeUI();
      syncModelProfileOptions(m);
      $('model_profile_select').value=profile;

      let target='';
      if(cm)target=cm.local_name||'';
      else target=mode==='ref2va'?m.stock_ref2va_unet:m.base_fl2va_unet;
      const targetAvailable=!!target&&[...$('unet').options].some(x=>x.value===target);
      if(!targetAvailable){
        // The preference file can outlive ephemeral Colab model storage. Never leave
        // the UI in a saved mode whose transformer is absent; fall back to the normal
        // built-in FL2VA default until that model is installed again.
        profile='stock_quality';cm=null;mode='fl2va';
        ACTIVE_MODEL_PROFILE='stock_quality';
        $('input_mode').value='fl2va';localStorage.setItem(MODEL_MODE_STORE_KEY,'fl2va');
        syncModelModeUI();syncModelProfileOptions(m);$('model_profile_select').value='stock_quality';
        target=m.base_fl2va_unet||m.unet_default||'';
      }
      if(target&&[...$('unet').options].some(x=>x.value===target))$('unet').value=target;

      let preset=String(cfg.performance_preset||'fast').toLowerCase();
      if(preset==='taomate')preset='medium';
      if(!['fast','ultra','medium','quality'].includes(preset))preset='fast';
      await applyPerformancePreset(preset);

      // Preset application establishes coherent sampler/step defaults first; the
      // persisted LoRA card map is authoritative afterwards, including OFF states.
      restoreLoraStateFromConfig(cfg.lora_state||{});
      if(cfg.continuity){
        for(const key of ['continuation_mode','continuation_context','continuation_audio_context','seam_video_frames','seam_audio_ms']){
          if(cfg.continuity[key]!==undefined)$(key).value=String(cfg.continuity[key]);
        }
        $('seam_luminance').checked=['1','true'].includes(String(cfg.continuity.seam_luminance));
        updateContinuityAvailability();
      }
      if($('delivery_resolution')){
        const dr=String(cfg.output_resolution||window.H3META?.delivery_resolution_default||'4k').toLowerCase();
        $('delivery_resolution').value=['native','2k','4k'].includes(dr)?dr:(window.H3META?.delivery_resolution_default||'4k');
      }
      syncModelProfileUI();
      syncUnifiedLoraCompatibility();
      updateDeliveryResolutionHint();
      say(`restored Drive config · ${activeModelLabel()} · ${mode==='ref2va'?'Ref2VA':'Current'} · ${preset.toUpperCase()}`);
      return true;
    }
    function continuitySettings(){
      return {
        continuation_mode:$('continuity_enabled').checked?$('continuation_mode').value:'frame',
        continuation_context:$('continuation_context').value,
        continuation_audio_context:$('continuation_audio_context').value,
        seam_video_frames:$('seam_video_frames').value,
        seam_audio_ms:$('seam_audio_ms').value,
        seam_luminance:$('seam_luminance').checked?'1':'0',
      };
    }
    function updateContinuityAvailability(){
      const mode=currentModelMode(),toggle=$('continuity_enabled');
      if(!toggle)return;
      $('continuation_mode').querySelector('[value="masked"]').disabled=mode!=='fl2va';
      if(mode!=='fl2va'&&$('continuation_mode').value!=='motion')$('continuation_mode').value='motion';
      const method=$('continuation_mode').value,advanced=method!=='frame';
      const segs=((window.H3TIMELINE||{}).segments)||[];
      $('continuity_options').hidden=!toggle.checked;
      $('continuity_motion_options').hidden=method!=='motion';
      $('continuity_latent_options').hidden=!advanced;
      if(!toggle.checked){
        $('continuity_hint').textContent='OFF: Generate makes an independent clip.';
      }else if(!advanced){
        $('continuity_hint').textContent=segs.length?'Uses the previous clip’s last image. Motion and audio context are not carried.':'Armed: the first clip is independent; later clips use its last image.';
      }else{
        const prev=segs[segs.length-1];
        const ready=!prev||(prev.latent_available&&prev.continuation_mode===method);
        const detail=method==='masked'?'39 protected frames; automatic freeze-safe handover; full audio-tail carryover. Use 4–15 seconds.':'Carries the original motion and audio latents. Use 2–15 seconds.';
        $('continuity_hint').textContent=(ready?(prev?'Ready to continue. ':'Ready to create a checkpointed starter. '):'Start a new sequence: the previous clip has no matching checkpoint. ')+detail;
      }
    }
    function customModelForProfile(profile=ACTIVE_MODEL_PROFILE,m=window.H3META||{}){
      if(!String(profile||'').startsWith('custom:'))return null;
      return (m.custom_models||[]).find(x=>x.profile===profile)||null;
    }
    function activeModelLabel(){
      const c=customModelForProfile();
      return c?(c.label||c.repo_id||c.local_name):'Built-in MiniMax H3';
    }
    function updateModeHint(){
      const m=window.H3META||{},mode=currentModelMode(),el=$('mode_hint'),name=activeModelLabel();
      if(mode==='ref2va'){
        el.innerHTML=m.ref2va_available===false
          ? '<span style="color:#ff8b8b">Ref2VA is unavailable in this ComfyUI build.</span>'
          : `<b>${name}</b> · REF2VA / REFERENCES · up to ${m.ref2va_max_images||9} images, ${m.ref2va_max_videos||3} videos and ${m.ref2va_max_audios||3} audio clips.`;
      }else{
        el.innerHTML=`<b>${name}</b> · CURRENT / KEYFRAMES · text, first-frame, or first+last-frame workflow.`;
      }
    }
    function syncModelModeUI(){const mode=currentModelMode();$('input_mode').value=mode;$('tab_fl2va').classList.toggle('active',mode==='fl2va');$('tab_ref2va').classList.toggle('active',mode==='ref2va');$('mode_panel_fl2va').classList.toggle('active',mode==='fl2va');$('mode_panel_ref2va').classList.toggle('active',mode==='ref2va');if(mode!=='fl2va')stageButtonActive(false);updateModeHint();updateContinuityAvailability()}
    async function setModelMode(mode){
      let m=window.H3META||{};
      if(mode==='ref2va'&&m.ref2va_available===false){
        await uiAlert('MiniMaxH3ReferenceToVideo is not available in this ComfyUI build. Update ComfyUI or install the official H3 extras first.','Ref2VA unavailable');
        return
      }

      const previousMode=currentModelMode();
      $('input_mode').value=mode;
      localStorage.setItem(MODEL_MODE_STORE_KEY,mode);

      try{
        const customModel=customModelForProfile(ACTIVE_MODEL_PROFILE,m);
        if(customModel){
          if(customModel.local_name&&[...$('unet').options].some(x=>x.value===customModel.local_name)){
            $('unet').value=customModel.local_name;
          }else{
            throw new Error('The selected custom base model is no longer installed.');
          }
        // Legacy profile branches retained for old browser state.
        }else if(ACTIVE_MODEL_PROFILE==='eros'){
          if(m.eros_max_unet&&[...$('unet').options].some(x=>x.value===m.eros_max_unet)){
            $('unet').value=m.eros_max_unet;
          }
        }else if(ACTIVE_MODEL_PROFILE==='redmix'){
          if(mode!=='fl2va')throw new Error('REDMIX H3 Beta2 is available in CURRENT · KEYFRAMES mode.');
          if(!(await _ensureProfile('redmix','fl2va')))throw new Error('Could not prepare REDMIX H3 Beta2.');
          await loadMeta();m=window.H3META||{};
          if(!m.redmix_unet||![...$('unet').options].some(x=>x.value===m.redmix_unet))throw new Error('REDMIX H3 Beta2 checkpoint is not available after install.');
          $('unet').value=m.redmix_unet;
        }else{
          // Stock H3 requires the mode-matching official transformer.
          if(!(await _ensureProfile(ACTIVE_MODEL_PROFILE,mode))){
            throw new Error(`Could not prepare ${activeModelLabel()} for ${mode==='ref2va'?'Ref2VA':'Current'} mode.`);
          }
          await loadMeta();
          m=window.H3META||{};
          const target=mode==='ref2va'?m.stock_ref2va_unet:m.base_fl2va_unet;
          if(!target||![...$('unet').options].some(x=>x.value===target)){
            throw new Error(`Matching ${mode==='ref2va'?'Ref2VA':'FL2VA'} transformer is not available for ${activeModelLabel()}.`);
          }
          $('unet').value=target;

        }

        // Reapply the selected model's current performance preset for the new mode.
        await applyPerformancePreset(ACTIVE_PERF_PRESET);
        syncModelModeUI();
        syncModelProfileUI();
        updateModeHint();
        say(`${activeModelLabel()} · ${mode==='ref2va'?'Ref2VA / References':'Current / Keyframes'} · ${ACTIVE_PERF_PRESET.toUpperCase()}`);
      }catch(e){
        $('input_mode').value=previousMode;
        localStorage.setItem(MODEL_MODE_STORE_KEY,previousMode);
        syncModelModeUI();
        await uiAlert(String(e&&e.message?e.message:e),'Mode switch failed');
      }
    }

    $('tab_fl2va').onclick=()=>setModelMode('fl2va');
    $('tab_ref2va').onclick=()=>setModelMode('ref2va');

    // Continuity is opt-in and intentionally uses ONLY the pre-latent last-frame path.
    $('continuity_enabled').checked=false;
    $('continuity_keep_seed').checked=false;
    $('continuity_enabled').addEventListener('change',updateContinuityAvailability);
    $('continuation_mode').addEventListener('change',updateContinuityAvailability);

    let ACTIVE_MODEL_PROFILE='stock_quality';
    let ACTIVE_PERF_PRESET='fast';

    function presetRecipe(profile=ACTIVE_MODEL_PROFILE,mode=currentModelMode(),kind=ACTIVE_PERF_PRESET){
      const label=activeModelLabel();
      if(kind==='medium')return {short:'MEDIUM',label,steps:8,summary:'higher fidelity · official LightX2V 8-step Turbo'};
      if(kind==='ultra')return {short:'ULTRA',label,steps:4,summary:'maximum speed · 4-step Lightning + 5% sparse'};
      if(kind==='fast')return {short:'FAST',label,steps:4,summary:'recommended · 4-step Lightning'};
      return {short:'QUALITY',label,steps:20,summary:'best quality · 20-step RES Multistep'};
    }

    function syncSpecialLoraUI(){
      if(typeof syncUnifiedLoraCompatibility==='function')syncUnifiedLoraCompatibility();
    }

    function syncPresetUI(){
      syncSpecialLoraUI();
      const m=window.H3META||{};
      const mode=currentModelMode();
      const fast=presetRecipe(ACTIVE_MODEL_PROFILE,mode,'fast');
      const medium=presetRecipe(ACTIVE_MODEL_PROFILE,mode,'medium');
      const ultra=presetRecipe(ACTIVE_MODEL_PROFILE,mode,'ultra');
      const quality=presetRecipe(ACTIVE_MODEL_PROFILE,mode,'quality');
      const active=ACTIVE_PERF_PRESET==='medium'?medium:(ACTIVE_PERF_PRESET==='ultra'?ultra:(ACTIVE_PERF_PRESET==='quality'?quality:fast));

      const setPreset=(id,on,name,sub)=>{
        const b=$(id);
        b.classList.toggle('active',on);
        b.innerHTML=`<span class="presetname">${name}</span><span class="presetsub">${sub}</span>`;
      };
      setPreset('fastpreset',ACTIVE_PERF_PRESET==='fast','FAST','Recommended');
      setPreset('ultrafastpreset',ACTIVE_PERF_PRESET==='ultra','ULTRA','Max speed');
      setPreset('qualitypreset',ACTIVE_PERF_PRESET==='quality','QUALITY','Best quality');
      setPreset('mediumpreset',ACTIVE_PERF_PRESET==='medium','MEDIUM','8-step quality');

      const lightningAvailable=mode==='ref2va'?m.ref2va_lightning_available:m.lightning_available;
      $('ultrafastpreset').disabled=(lightningAvailable===false);
      $('mediumpreset').disabled=(m.medium8_available===false);
      $('preset_hint').innerHTML=`<b>${active.short}</b> · ${active.summary}`;
    }

    function _modelProfileState(){return (window.H3META||{}).model_profiles||{}}
    function _hasProfileFile(profile,mode=currentModelMode()){
      const s=_modelProfileState();
      if(String(profile||'').startsWith('custom:'))return !!customModelForProfile(profile);
      if(profile==='stock_quality')return mode==='ref2va'?!!s.stock_ref2va_installed:!!s.stock_fl2va_installed;
      return false;
    }
    function syncModelProfileOptions(m=window.H3META||{}){
      const sel=$('model_profile_select');
      const current=ACTIVE_MODEL_PROFILE;
      const s=m.model_profiles||{};
      const mode=currentModelMode();
      const stockReady=mode==='ref2va'?!!s.stock_ref2va_installed:!!s.stock_fl2va_installed;
      const rows=[{value:'stock_quality',label:'BUILT-IN MINIMAX H3'+(stockReady?'':' · DOWNLOAD')}];
      for(const x of (m.custom_models||[])){
        rows.push({value:x.profile,label:'HF · '+(x.repo_id||x.local_name)+' · '+(x.filename||x.local_name)});
      }
      sel.innerHTML=rows.map(x=>`<option value="${esc(x.value)}">${esc(x.label)}</option>`).join('');
      if(rows.some(x=>x.value===current))sel.value=current;
      else{ACTIVE_MODEL_PROFILE='stock_quality';sel.value='stock_quality'}
    }

    function syncModelProfileUI(){
      const mode=currentModelMode(),sel=$('model_profile_select');
      syncModelProfileOptions(window.H3META||{});
      sel.value=ACTIVE_MODEL_PROFILE;
      const cm=customModelForProfile(ACTIVE_MODEL_PROFILE);
      $('model_profile_hint').innerHTML=
        `Selected model: <b>${activeModelLabel()}</b> · `+
        `${cm?('user HF checkpoint · '+(cm.mode||'both')):(mode==='ref2va'?'Ref2VA transformer/reference conditioning':'FL2VA keyframe conditioning')} · `+
        `${_hasProfileFile(ACTIVE_MODEL_PROFILE,mode)?'<span class="installed">ready</span>':'<span class="missing">download on use</span>'}.`;

      $('tab_fl2va').textContent='CURRENT · KEYFRAMES';
      $('tab_ref2va').textContent='REF2VA · REFERENCES';
      updateModeHint();
      syncUnifiedLoraCompatibility();
      syncPresetUI();
    }
    async function _ensureProfile(profile,mode=currentModelMode()){
      if(String(profile||'').startsWith('custom:'))return !!customModelForProfile(profile);
      if(_hasProfileFile(profile,mode))return true;

      const modeLabel=mode==='ref2va'?'Ref2VA':'FL2VA';
      const progressWrap=$('profile_download_wrap'),progressBar=$('profile_download_progress'),progressText=$('profile_download_text');
      const showProgress=(pct,text)=>{
        if(progressWrap)progressWrap.style.display='block';
        if(progressBar)progressBar.style.width=(pct==null?0:Math.max(0,Math.min(100,Number(pct))))+'%';
        if(progressText)progressText.textContent=text||'';
        if(pct!=null)$('pb').style.width=Math.max(0,Math.min(100,Number(pct)))+'%';
      };
      showProgress(0,`Preparing ${modeLabel} checkpoint…`);
      dot('live');
      say(`preparing ${modeLabel} model profile…`);
      const resp=await fetch('/api/model_profiles/install',{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({profile,mode})
      });
      const r=await _readJsonResponse(resp,'Model profile install');
      if(r.adult_ack_required){
        const ok=await requestAdultAcknowledgement();
        return ok?_ensureProfile(profile,mode):false;
      }
      if(!resp.ok||r.error){
        showProgress(0,r.error||`Model profile install failed (HTTP ${resp.status}).`);
        await uiAlert(r.error||`Model profile install failed (HTTP ${resp.status}).`,'Model profile download failed');
        return false;
      }

      if(r.queued&&r.id){
        let transientFailures=0;
        while(true){
          await new Promise(resolve=>setTimeout(resolve,700));
          try{
            const pr=await fetch('/api/model_profiles/progress/'+encodeURIComponent(r.id),{cache:'no-store'});
            const pj=await _readJsonResponse(pr,'Model profile download status');
            if(!pr.ok)throw new Error(pj.error||`Model profile status failed (HTTP ${pr.status}).`);
            transientFailures=0;

            const pct=pj.pct==null?null:Math.max(0,Math.min(100,Number(pj.pct)));
            const bytes=`${pj.downloaded_text||'0 B'} / ${pj.total_text||'discovering size…'}`;
            const speed=pj.speed_text?` · ${pj.speed_text}`:'';
            const pctText=pct==null?'':` · ${pct.toFixed(1)}%`;
            const stage=String(pj.stage||pj.status||'downloading');
            const detail=`${modeLabel} · ${stage} · ${bytes}${speed}${pctText}`;
            showProgress(pct,detail);
            say(detail);

            if(pj.status==='done'){
              showProgress(100,`${modeLabel} checkpoint ready · ${pj.total_text||pj.downloaded_text||'download complete'}`);
              $('pb').style.width='100%';
              break;
            }
            if(pj.status==='error'){
              showProgress(pct,pj.error||'The model profile download failed.');
              await uiAlert(pj.error||'The model profile download failed.','Model profile download failed');
              return false;
            }
          }catch(e){
            transientFailures++;
            if(transientFailures>=6)throw e;
            const retryText=`${modeLabel} download still running · reconnecting status (${transientFailures}/6)…`;
            if(progressText)progressText.textContent=retryText;
            say(retryText);
            await new Promise(resolve=>setTimeout(resolve,900));
          }
        }
      }else if(r.ready){
        showProgress(100,`${modeLabel} checkpoint already installed.`);
      }

      await loadMeta();
      if(!_hasProfileFile(profile,mode)){
        const msg=`${modeLabel} download completed, but the checkpoint is not visible to ComfyUI. Check RAW CONSOLE for the model download/validation log.`;
        if(progressText)progressText.textContent=msg;
        await uiAlert(msg,'Model profile download failed');
        return false;
      }
      if(progressText)progressText.textContent=`${modeLabel} checkpoint ready.`;
      setTimeout(()=>{if(progressWrap)progressWrap.style.display='none';},1800);
      return true;
    }
    async function applyModelProfile(profile,{install=true}={}){
      const mode=currentModelMode();
      const m=window.H3META||{};
      const cm=customModelForProfile(profile,m);
      if(cm){
        if(![...$('unet').options].some(x=>x.value===cm.local_name)){
          await loadMeta();
        }
        if(![...$('unet').options].some(x=>x.value===cm.local_name))throw new Error('Custom model file is not visible to ComfyUI.');
        $('unet').value=cm.local_name;
        ACTIVE_MODEL_PROFILE=profile;
        await applyPerformancePreset(ACTIVE_PERF_PRESET||'fast');
        syncModelProfileUI();
        return;
      }
      if(install && !(await _ensureProfile('stock_quality',mode)))return;
      const mm=window.H3META||{};
      const target=mode==='ref2va'?mm.stock_ref2va_unet:mm.base_fl2va_unet;
      if(target&&[...$('unet').options].some(x=>x.value===target))$('unet').value=target;
      ACTIVE_MODEL_PROFILE='stock_quality';
      await applyPerformancePreset(ACTIVE_PERF_PRESET||'fast');
      syncModelProfileUI();
    }

    $('model_profile_select').onchange=async()=>{
      const sel=$('model_profile_select');
      const requested=sel.value;
      const previous=ACTIVE_MODEL_PROFILE;
      sel.disabled=true;
      say('switching model · checking matching '+(currentModelMode()==='ref2va'?'Ref2VA':'FL2VA')+' files…');
      try{
        await applyModelProfile(requested);
      }catch(e){
        ACTIVE_MODEL_PROFILE=previous;
        await uiAlert(String(e&&e.message?e.message:e),'Model switch failed');
      }finally{
        sel.disabled=false;
        syncModelProfileUI();
      }
    };


    function _humanBytes(n){n=Number(n||0);const u=['B','KiB','MiB','GiB','TiB'];let i=0;while(n>=1024&&i<u.length-1){n/=1024;i++}return `${n.toFixed(i<2?1:2)} ${u[i]}`}
    async function _readJsonResponse(resp,label='request'){
      const text=await resp.text();
      const status=`HTTP ${resp.status}${resp.statusText?' '+resp.statusText:''}`;
      if(!String(text||'').trim()){
        throw new Error(`${label} returned ${status} with an empty response. The Studio server/proxy may have dropped the request.`);
      }
      try{return JSON.parse(text)}
      catch(parseErr){
        const clean=String(text||'').replace(/\s+/g,' ').trim().slice(0,600);
        throw new Error(`${label} returned ${status} instead of JSON${clean?` · ${clean}`:''}`);
      }
    }
    $('hf_model_toggle').onclick=e=>{e.preventDefault();$('hf_model_box').classList.toggle('show')};
    $('hf_model_inspect').onclick=async e=>{
      e.preventDefault();
      const source=$('hf_model_repo').value.trim(),revision=$('hf_model_revision').value.trim()||'main';
      if(!source){await uiAlert('Paste an HF repo, repo URL, tree URL, or direct model-file URL.','HF base model');return}
      $('hf_model_inspect').disabled=true;$('hf_model_install').disabled=true;
      $('hf_model_progress').style.width='0%';$('hf_model_progress_text').textContent='Inspecting Hugging Face source…';
      try{
        const resp=await fetch('/api/models/hf/inspect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source,revision})});
        const r=await _readJsonResponse(resp,'HF source inspection');if(!resp.ok||r.error)throw new Error(r.error||'Could not inspect Hugging Face source.');
        $('hf_model_repo').value=r.repo_id||source;
        $('hf_model_revision').value=r.revision||revision;
        $('hf_model_file').innerHTML=(r.candidates||[]).map(x=>`<option value="${esc(x.filename)}">${esc(x.filename)} · ${x.size?_humanBytes(x.size):'size unknown'}</option>`).join('');
        if(r.preferred_filename&&[...$('hf_model_file').options].some(x=>x.value===r.preferred_filename))$('hf_model_file').value=r.preferred_filename;
        $('hf_model_file').disabled=!(r.candidates||[]).length;$('hf_model_install').disabled=!(r.candidates||[]).length;
        $('hf_model_progress_text').textContent=`${(r.candidates||[]).length} checkpoint file(s) found in ${r.repo_id}@${r.revision}.${r.preferred_filename?' Direct file selected from your link.':' Choose one and download.'}`;
      }catch(err){$('hf_model_progress_text').textContent=String(err.message||err);await uiAlert(String(err.message||err),'HF source inspection failed')}
      finally{$('hf_model_inspect').disabled=false}
    };
    async function pollHFModelDownload(id){
      let transientFailures=0;
      while(true){
        let resp,r;
        try{
          resp=await fetch('/api/models/hf/progress/'+encodeURIComponent(id),{cache:'no-store'});
          r=await _readJsonResponse(resp,'HF model progress');
          if(!resp.ok||r.error&&r.status!=='error')throw new Error(r.error||`Download status failed (HTTP ${resp.status}).`);
          transientFailures=0;
        }catch(err){
          transientFailures++;
          if(transientFailures>=12)throw err;
          $('hf_model_progress_text').textContent=`Download is still running · reconnecting status (${transientFailures}/12)…`;
          await new Promise(resolve=>setTimeout(resolve,1000));
          continue;
        }
        const pct=r.pct==null?0:Math.max(0,Math.min(100,Number(r.pct)));
        $('hf_model_progress').style.width=pct+'%';
        $('hf_model_progress_text').textContent=`${r.stage||r.status} · ${r.downloaded_text||'0 B'} / ${r.total_text||'unknown'}${r.speed_text?' · '+r.speed_text:''}${r.pct==null?'':` · ${pct.toFixed(1)}%`}`;
        if(r.status==='done')return r;
        if(r.status==='error')throw new Error(r.error||'Model download failed.');
        await new Promise(resolve=>setTimeout(resolve,750));
      }
    }
    $('hf_model_install').onclick=async e=>{
      e.preventDefault();
      const source=$('hf_model_repo').value.trim(),revision=$('hf_model_revision').value.trim()||'main',filename=$('hf_model_file').value,mode=$('hf_model_mode').value||'both';
      if(!source||!filename){await uiAlert('Check the source and choose a model file first.','HF base model');return}
      $('hf_model_install').disabled=true;$('hf_model_inspect').disabled=true;
      try{
        const resp=await fetch('/api/models/hf/install',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source,revision,filename,mode})});
        const r=await _readJsonResponse(resp,'HF model install');if(!resp.ok||r.error)throw new Error(r.error||'Could not start model download.');
        $('hf_model_repo').value=r.repo_id||source;$('hf_model_revision').value=r.revision||revision;
        const done=await pollHFModelDownload(r.id);
        await loadMeta();
        ACTIVE_MODEL_PROFILE=done.profile||('custom:'+done.local_name);
        syncModelProfileOptions(window.H3META||{});$('model_profile_select').value=ACTIVE_MODEL_PROFILE;
        await applyModelProfile(ACTIVE_MODEL_PROFILE,{install:false});
        $('hf_model_progress').style.width='100%';$('hf_model_progress_text').textContent=`Installed ${done.local_name}. Selected as the active base model.${done.residency_note?' · '+done.residency_note:''}`;
        say('HF base model installed · '+done.local_name);
      }catch(err){$('hf_model_progress_text').textContent=String(err.message||err);await uiAlert(String(err.message||err),'HF base model download failed')}
      finally{$('hf_model_install').disabled=false;$('hf_model_inspect').disabled=false}
    };


    $('hf_model_delete').onclick=async e=>{e.preventDefault();const cm=customModelForProfile(ACTIVE_MODEL_PROFILE,window.H3META||{});if(!cm){await uiAlert('Select a downloaded HF custom model first. Built-in models are protected.','Delete model');return}if(!(await uiConfirm(`Delete ${cm.local_name} from disk?`,{title:'Delete custom model',confirmLabel:'Delete model',danger:true})))return;const resp=await fetch('/api/models/hf/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({local_name:cm.local_name})});const r=await _readJsonResponse(resp,'Delete model');if(!resp.ok||r.error){await uiAlert(r.error||'Delete failed','Delete model');return}ACTIVE_MODEL_PROFILE='stock_quality';await loadMeta();await applyModelProfile('stock_quality',{install:false});$('hf_model_progress_text').textContent=`Deleted ${r.local_name} · freed ${r.removed_text}.`;};
    $('hf_cache_clear').onclick=async e=>{e.preventDefault();if(!(await uiConfirm('Clear Hugging Face/Xet download caches? Installed model files are kept.',{title:'Clear download cache',confirmLabel:'Clear cache',danger:true})))return;const resp=await fetch('/api/models/cache/clear',{method:'POST'});const r=await _readJsonResponse(resp,'Clear cache');if(!resp.ok||r.error){await uiAlert(r.error||'Cache cleanup failed','Clear cache');return}$('hf_model_progress_text').textContent=`Download cache cleared · freed about ${r.removed_text}.`;};

    $('gpu_overlay_toggle').onclick=()=>{
      const p=$('gpu_overlay');
      const mini=p.classList.toggle('minimized');
      $('gpu_overlay_toggle').textContent=mini?'＋':'−';
      $('gpu_overlay_toggle').title=mini?'Expand GPU stats':'Minimize GPU stats';
    };

    // App-owned modal system. Never use browser alert/confirm/prompt dialogs.
    let _uiDialogResolve=null;
    function _closeUIDialog(value){
      $('ui_modal').classList.remove('show');
      const r=_uiDialogResolve; _uiDialogResolve=null;
      if(r)r(value);
    }
    function uiDialog({title='Notice',message='',input=false,value='',confirmLabel='OK',cancelLabel='Cancel',showCancel=true,danger=false}={}){
      if(_uiDialogResolve)_closeUIDialog(null);
      $('ui_modal_title').textContent=title;
      $('ui_modal_message').textContent=message;
      const inp=$('ui_modal_input');
      inp.style.display=input?'block':'none';
      inp.value=input?String(value??''):'';
      $('ui_modal_confirm').textContent=confirmLabel;
      $('ui_modal_confirm').className='uiconfirm '+(danger?'danger':'neutral');
      $('ui_modal_cancel').textContent=cancelLabel;
      $('ui_modal_cancel').style.display=showCancel?'':'none';
      $('ui_modal').classList.add('show');
      return new Promise(resolve=>{
        _uiDialogResolve=resolve;
        requestAnimationFrame(()=>{(input?inp:$('ui_modal_confirm')).focus(); if(input)inp.select()});
      });
    }
    function uiAlert(message,title='Notice'){return uiDialog({title,message,showCancel:false,confirmLabel:'OK'})}
    function uiConfirm(message,{title='Confirm',confirmLabel='Confirm',danger=false}={}){return uiDialog({title,message,showCancel:true,confirmLabel,danger})}
    function uiPrompt(message,value='',{title='New sequence',confirmLabel='Create'}={}){return uiDialog({title,message,input:true,value,showCancel:true,confirmLabel})}
    $('ui_modal_close').onclick=()=>_closeUIDialog(null);
    $('ui_modal_cancel').onclick=()=>_closeUIDialog(null);
    $('ui_modal_confirm').onclick=()=>_closeUIDialog($('ui_modal_input').style.display==='none'?true:$('ui_modal_input').value.trim());
    $('ui_modal').addEventListener('click',e=>{if(e.target===$('ui_modal'))_closeUIDialog(null)});
    $('ui_modal_input').addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();$('ui_modal_confirm').click()}else if(e.key==='Escape'){e.preventDefault();_closeUIDialog(null)}});

    // Adult-access acknowledgement is intentionally a signed server-session gate.
    let _adultGateResolve=null;
    function _syncAdultGateAccept(){
      $('adult_gate_accept').disabled=!($('adult_ack_age').checked&&$('adult_ack_law').checked&&$('adult_ack_consent').checked);
    }
    function _closeAdultGate(value){
      $('adult_gate_modal').classList.remove('show');
      const r=_adultGateResolve;_adultGateResolve=null;
      if(r)r(!!value);
    }
    async function requestAdultAcknowledgement(){
      if((window.H3META||{}).adult_enabled)return true;
      for(const id of ['adult_ack_age','adult_ack_law','adult_ack_consent'])$(id).checked=false;
      _syncAdultGateAccept();
      $('adult_gate_modal').classList.add('show');
      return new Promise(resolve=>{_adultGateResolve=resolve;requestAnimationFrame(()=>$('adult_ack_age').focus())});
    }
    for(const id of ['adult_ack_age','adult_ack_law','adult_ack_consent'])$(id).addEventListener('change',_syncAdultGateAccept);
    $('adult_gate_close').onclick=()=>_closeAdultGate(false);
    $('adult_gate_cancel').onclick=()=>_closeAdultGate(false);
    $('adult_gate_modal').addEventListener('click',e=>{if(e.target===$('adult_gate_modal'))_closeAdultGate(false)});
    $('adult_gate_accept').onclick=async()=>{
      if($('adult_gate_accept').disabled)return;
      $('adult_gate_accept').disabled=true;
      say('unlocking adult catalog…');
      try{
        const resp=await fetch('/api/adult/ack',{
          method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({age:true,law:true,consent:true})
        });
        const r=await resp.json();
        if(!resp.ok||r.error){await uiAlert(r.error||'Adult acknowledgement failed.','Adult access');_syncAdultGateAccept();return}
        await loadMeta();
        _closeAdultGate(true);
        say('Adult Mode enabled');
      }catch(e){
        await uiAlert(String(e),'Adult access');
        _syncAdultGateAccept();
      }
    };

    function syncAdultModeButton(m=window.H3META||{}){
      const b=$('adult_mode_btn');if(!b)return;
      const on=!!m.adult_enabled;
      b.classList.toggle('on',on);
      b.textContent='18+';
      b.setAttribute('aria-pressed',on?'true':'false');
      b.title=on?'Adult catalog enabled · click to exit':'Adult models and LoRAs are hidden · click to enable';
    }
    function clearAdultLoraCardState(m=window.H3META||{}){
      for(const card of _namedLoraCards(m)){
        if(card.adult||card.kind==='catalog')LORA_CARD_STATE.delete(_cardKey(card));
      }
    }
    $('adult_mode_btn').onclick=async()=>{
      const m=window.H3META||{};
      if(!m.adult_enabled){
        const ok=await requestAdultAcknowledgement();
        if(ok){syncAdultModeButton(window.H3META||{});renderNamedLoraRows(window.H3META||{});syncModelProfileUI()}
        return;
      }
      if(!(await uiConfirm('Exit Adult Mode? Adult models and adult LoRAs will be hidden and any active adult LoRA selections will be cleared. Installed files stay on disk.',{title:'Exit Adult Mode',confirmLabel:'Exit Adult Mode'})))return;
      clearAdultLoraCardState(m);
      const resp=await fetch('/api/adult/exit',{method:'POST'});
      const r=await resp.json();
      if(!resp.ok||r.error){await uiAlert(r.error||'Could not exit Adult Mode.','Adult Mode');return}
      if(['eros','redmix'].includes(ACTIVE_MODEL_PROFILE))ACTIVE_MODEL_PROFILE='stock_quality';
      await loadMeta();
      syncAdultModeButton(window.H3META||{});
      say('Adult Mode off');
    };

    // One user-facing LoRA stack. There are no legacy LoRA slot/dropdown controls
    // in the DOM. All strengths—including Motion and Fast Accelerator—live here.
    // State is keyed by installed filename or gated catalog key so loadMeta() can
    // refresh compatibility/adult visibility without losing the user's strengths.
    const LORA_CARD_STATE=new Map();

    function _catalogEntryForKey(key,m=window.H3META||{}){
      return (m.lora_catalog||[]).find(x=>String(x.key)===String(key))||null;
    }
    function _catalogEntryForFile(file,m=window.H3META||{}){
      return (m.lora_catalog||[]).find(x=>x.file&&String(x.file)===String(file))||null;
    }
    function _compatForFile(file,m=window.H3META||{}){
      return (m.lora_compatibility||{})[String(file||'')]||null;
    }
    function _compatProfileForUI(m=window.H3META||{}){
      const unet=$('unet')?$('unet').value:'';
      return 'stock_quality';
    }
    function _loraFileCompatible(file,m=window.H3META||{}){
      if(!file)return true;
      const info=_compatForFile(file,m);
      if(!info)return true; // unknown user LoRA: don't invent incompatibility
      return (info.profiles||[]).includes(_compatProfileForUI(m))&&(info.modes||[]).includes(currentModelMode());
    }
    function _humanLoraName(file){
      return String(file||'LoRA').replace(/\.safetensors$/i,'').replace(/[_-]+/g,' ').replace(/\s+/g,' ').trim();
    }
    function _cardKey(card){return card.kind==='catalog'?'catalog:'+card.catalogKey:'file:'+card.file}
    function _loraSourceMap(m=window.H3META||{}){return m.lora_source_map||{}}
    function _cardTitleHTML(card){
      const label=esc(card.label||'LoRA');
      const url=String(card.source_url||'').trim();
      if(!url)return label;
      return `<a class="loratitlelink" href="${esc(url)}" target="_blank" rel="noopener noreferrer" title="Open source page">${label}</a>`;
    }
    function _stateForCard(card){
      const k=_cardKey(card);
      if(!LORA_CARD_STATE.has(k))LORA_CARD_STATE.set(k,{strength:0});
      return LORA_CARD_STATE.get(k);
    }
    function _namedLoraCards(m=window.H3META||{}){
      const cards=[];
      const sourceMap=_loraSourceMap(m);
      const catalogByFile=new Map((m.lora_catalog||[]).filter(x=>x.file).map(x=>[x.file,x]));
      const seen=new Set();

      // Keep the controls that were useful before: Motion Enhancer and the matching
      // Fast-mode accelerator, but place them in this same stack.
      if(m.motion8_file){
        cards.push({kind:'motion8',file:m.motion8_file,label:'Motion Enhancer LoRA',available:!!m.motion8_available,
          detail:'rzgar H3 FL2V 8-step · alternative to FAST / ULTRA / MEDIUM; select QUALITY and disable Fast-Mode Accelerator before enabling.',source_url:sourceMap[m.motion8_file]||''});seen.add(m.motion8_file);
      }
      const accelFile=currentModelMode()==='ref2va'?m.ref2va_lightning_file:m.lightning_file;
      const accelAvailable=currentModelMode()==='ref2va'?m.ref2va_lightning_available:m.lightning_available;
      if(accelFile){
        cards.push({kind:'lightning',file:accelFile,label:'Fast-Mode Accelerator',available:!!accelAvailable,
          detail:currentModelMode()==='ref2va'?'Ref2VA 4-step Turbo':'FL2VA 4-step Turbo',source_url:sourceMap[accelFile]||''});seen.add(accelFile);
      }

      // Built-in 360 equirectangular creative LoRA. It remains visible while
      // uninstalled, defaults OFF/0.00, and downloads only when its switch is enabled.
      if(m.equirect360_file){
        cards.push({kind:'managed360',file:m.equirect360_file,label:'360° Equirectangular LoRA',
          available:true,installed:!!m.equirect360_installed,onStrength:Number(m.equirect360_on_strength||0.75),
          detail:m.equirect360_installed?'MiniMax H3 360° panorama · native 1536×672 (21:9) · installed':'MiniMax H3 360° panorama · native 1536×672 (21:9) · download on enable',
          source_url:sourceMap[m.equirect360_file]||('https://huggingface.co/'+String(m.equirect360_repo||''))});
        seen.add(m.equirect360_file);
      }

      // Built-in VR180 SBS creative LoRA. OFF/0.00 until enabled; first enable
      // downloads with visible progress, then applies the model-card scale of 1.0.
      if(m.vr180sbs_file){
        cards.push({kind:'managedvr180',file:m.vr180sbs_file,label:'VR180 SBS LoRA',
          available:true,installed:!!m.vr180sbs_installed,onStrength:Number(m.vr180sbs_on_strength||1.0),
          detail:m.vr180sbs_installed?'VR180 stereo SBS · native 1536×672 (21:9) · trigger: vr180sbs · installed':'VR180 stereo SBS · native 1536×672 (21:9) · trigger: vr180sbs · download on enable',
          source_url:sourceMap[m.vr180sbs_file]||('https://huggingface.co/'+String(m.vr180sbs_repo||''))});
        seen.add(m.vr180sbs_file);
      }

      // Installed creative LoRAs become named cards. /api/meta has already stripped
      // adult filenames when Adult Mode is off, so they cannot leak into this list.
      for(const file of (m.loras||[])){
        if(!file||file==='none'||seen.has(file))continue;
        const cat=catalogByFile.get(file),info=_compatForFile(file,m);
        cards.push({kind:'creative',file,label:(cat&&cat.label)||(info&&info.label)||_humanLoraName(file),available:true,
          adult:!!((cat&&cat.adult)||(info&&info.adult)),detail:cat&&cat.adult?'Adult LoRA':(info&&info.label)||'Installed LoRA',
          source_url:(cat&&cat.source_page)||sourceMap[file]||''});
        seen.add(file);
      }

      // Gated adult catalog rows only arrive from /api/meta after acknowledgement.
      // Uninstalled rows still appear as named cards and install only when switched ON.
      for(const cat of (m.lora_catalog||[])){
        if(cat.file&&seen.has(cat.file))continue;
        cards.push({kind:'catalog',catalogKey:cat.key,file:cat.file||'',label:cat.label||cat.key,adult:!!cat.adult,
          available:true,installed:!!cat.installed,detail:cat.installed?'Adult LoRA':'Adult LoRA · download on enable',
          source_url:cat.source_page||sourceMap[cat.file||'']||''});
      }
      return cards;
    }
    function _cardCompatible(card,m=window.H3META||{}){
      if(card.kind==='motion8')return currentModelMode()==='fl2va'&&_compatProfileForUI(m)==='stock_quality'&&!!card.available;
      if(card.kind==='lightning')return _compatProfileForUI(m)==='stock_quality'&&!!card.available;
      if(card.kind==='catalog'&&!card.installed){
        const cat=_catalogEntryForKey(card.catalogKey,m);
        return !!cat&&(cat.profiles||['stock_quality']).includes(_compatProfileForUI(m))&&(cat.modes||['fl2va']).includes(currentModelMode());
      }
      if(card.kind==='managed360'||card.kind==='managedvr180')return !!card.available&&_loraFileCompatible(card.file,m);
      return !!card.available&&_loraFileCompatible(card.file,m);
    }
    function _strengthForKind(kind,m=window.H3META||{}){
      const card=_namedLoraCards(m).find(x=>x.kind===kind);
      if(!card)return 0;
      return Number(_stateForCard(card).strength||0);
    }
    function _setStrengthForKind(kind,strength,m=window.H3META||{}){
      const card=_namedLoraCards(m).find(x=>x.kind===kind);
      if(!card)return;
      _stateForCard(card).strength=Number(strength||0);
    }
    function _managedOutputState(m=window.H3META||{}){
      const active={vr180:false,equirect360:false};
      for(const card of _namedLoraCards(m)){
        if(card.kind!=='managed360'&&card.kind!=='managedvr180')continue;
        const strength=Number(_stateForCard(card).strength||0);
        if(Math.abs(strength)<=1e-6||!_cardCompatible(card,m))continue;
        if(card.kind==='managedvr180')active.vr180=true;
        if(card.kind==='managed360')active.equirect360=true;
      }
      return active;
    }
    function updateDeliveryResolutionHint(){
      const el=$('delivery_hint'); if(!el) return;
      const mode=String(($('delivery_resolution')&&$('delivery_resolution').value)||((window.H3META||{}).delivery_resolution_default||'4k')).toLowerCase();
      const active=_managedOutputState(window.H3META||{});
      const modeLabel=mode==='2k'?'2K':(mode==='4k'?'4K':'native');
      if(active.vr180){
        el.textContent=mode==='native'
          ? 'VR180 renders at native 1536×672. Choose 2K or 4K to package a headset-ready 2:1 SBS delivery file after generation.'
          : `VR180 will render at 1536×672, then export a ${modeLabel} 2:1 SBS delivery file (${mode==='4k'?'4096×2048':'2048×1024'}).`;
      }else if(active.equirect360){
        el.textContent=mode==='native'
          ? '360 renders at native 1536×672. Choose 2K or 4K to package an exact 2:1 delivery file after generation.'
          : `360 will render at 1536×672, then export a ${modeLabel} 2:1 delivery file (${mode==='4k'?'4096×2048':'2048×1024'}).`;
      }else{
        el.textContent='Projection LoRAs render at 1536×672, then optional 2K/4K delivery packaging exports a headset-friendly file. Non-projection renders keep their native size.';
      }
    }
    async function applyManagedLoraOutputPreset({announce=true}={}){
      const active=_managedOutputState(window.H3META||{});
      if(!active.vr180&&!active.equirect360)return active;
      // Both trained adapters expect H3's native 768P 21:9 bucket. 1536x672 is
      // exactly 21:9 and both dimensions satisfy H3's multiple-of-32 constraint.
      $('width').value='1536';
      $('height').value='672';
      $('short_edge').value='672';
      if(active.vr180 && (window.MEDIUM8_PRESET_ACTIVE || ACTIVE_PERF_PRESET==='fast' || ACTIVE_PERF_PRESET==='ultra')){
        // VR180's author specifically recommends the native H3 path rather than an
        // accelerated LoRA route for stereo consistency. Move to the stock QUALITY
        // recipe automatically instead of silently generating a weaker stereo pair.
        await applyPerformancePreset('quality');
      }
      updateDeliveryResolutionHint();
      const deliveryMode=String(($('delivery_resolution')&&$('delivery_resolution').value)||((window.H3META||{}).delivery_resolution_default||'4k')).toUpperCase();
      if(announce) say(active.vr180?`VR180 preset → 1536×672 native 21:9 · QUALITY · ${deliveryMode} delivery`:`360 preset → 1536×672 native 21:9 · ${deliveryMode} delivery`);
      return active;
    }
    async function _installCatalogCard(card){
      const resp=await fetch('/api/loras/catalog_install',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({key:card.catalogKey})});
      const r=await resp.json();
      if(r.adult_ack_required){const ok=await requestAdultAcknowledgement();if(!ok)return null;return _installCatalogCard(card)}
      if(!resp.ok||r.error){await uiAlert(r.error||'LoRA install failed.','LoRA install failed');return null}
      const oldKey=_cardKey(card),state=LORA_CARD_STATE.get(oldKey)||{strength:0};
      LORA_CARD_STATE.delete(oldKey);LORA_CARD_STATE.set('file:'+r.file,state);
      await loadMeta();
      return r.file;
    }
    async function _installManagedLoraCard(card,metaEl,row){
      const m=window.H3META||{};
      const isVr180=card.kind==='managedvr180';
      const source=isVr180?(m.vr180sbs_repo||'rehan-fal/minimax-h3-vr180-sbs-lora'):(m.equirect360_repo||'rehan-fal/minimax-h3-360-equirect-lora');
      const candidate_key='hf::'+String((isVr180?m.vr180sbs_file:m.equirect360_file)||card.file||'');
      const label=isVr180?'VR180 SBS LoRA':'360 LoRA';
      const resp=await fetch('/api/loras/install',{
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({source,revision:'main',candidate_key})
      });
      const r=await _readJsonResponse(resp,label+' download start');
      if(!resp.ok||r.error)throw new Error(r.error||('Could not start '+label+' download.'));
      let bar=row.querySelector('.managedloraprogress');
      if(!bar){
        const wrap=document.createElement('div');
        wrap.className='hfprogress managedloraprogresswrap';
        wrap.innerHTML='<i class="managedloraprogress" style="width:0%"></i>';
        row.appendChild(wrap);
        bar=wrap.firstElementChild;
      }
      while(true){
        const pr=await fetch('/api/loras/progress/'+encodeURIComponent(r.id),{cache:'no-store'});
        const st=await _readJsonResponse(pr,label+' download status');
        if(!pr.ok)throw new Error(st.error||(label+' download status failed.'));
        const pct=st.pct==null?0:Math.max(0,Math.min(100,Number(st.pct)));
        bar.style.width=pct+'%';
        metaEl.textContent=`downloading · ${st.downloaded_text||'0 B'} / ${st.total_text||'unknown'}${st.speed_text?' · '+st.speed_text:''}${st.pct==null?'':` · ${pct.toFixed(1)}%`}`;
        if(st.status==='done'){
          bar.style.width='100%';
          await loadMeta();
          return st.file||card.file;
        }
        if(st.status==='error')throw new Error(st.error||(label+' download failed.'));
        await new Promise(resolve=>setTimeout(resolve,350));
      }
    }

    function renderNamedLoraRows(m=window.H3META||{}){
      const box=$('unified_lora_rows');if(!box)return;box.innerHTML='';
      const cards=_namedLoraCards(m);
      if(!cards.length){
        box.innerHTML='<div class="lorarow"><div class=lorarowhead><div><div class=lorarowtitle>No LoRAs available</div><div class=lorarowmeta>Install a compatible LoRA to add it here.</div></div></div></div>';
        return;
      }
      for(const card of cards){
        const st=_stateForCard(card),compatible=_cardCompatible(card,m);
        // Compatibility never erases a user's selection. Incompatible cards are
        // disabled/greyed and omitted from generation, then become active again if
        // the user switches back to a compatible model or input mode.
        const selected=Math.abs(Number(st.strength||0))>1e-6;
        const active=compatible&&selected;
        const row=document.createElement('div');row.className='lorarow'+(compatible?'':' incompatible');
        row.dataset.loraKey=_cardKey(card);
        const safeId='lc_'+Math.random().toString(36).slice(2);
        const status=!compatible?`incompatible with current model / mode${selected?` · saved ${Number(st.strength).toFixed(2)}`:''}`:(active?`active · ${Number(st.strength).toFixed(2)}`:(((card.kind==='catalog'||card.kind==='managed360'||card.kind==='managedvr180')&&!card.installed)?'download on enable':'off'));
        row.innerHTML=`<div class=lorarowhead><div><div class=lorarowtitle>${_cardTitleHTML(card)}</div><div class=lorarowmeta>${esc(status)}</div></div>`+
          `<button class="loratoggle${selected?' on':''}" type=button aria-pressed="${selected?'true':'false'}" ${compatible?'':'disabled'}>${selected?'ON':'OFF'}</button></div>`+
          `<div class=sliderline><input id="${safeId}" type=range min="0" max="5" step=".05" value="${Math.max(0,Math.min(5,Number(st.strength||0)))}" ${compatible?'':'disabled'}><input class="slidervalue loranumber" type=number step="any" value="${Number(st.strength||0).toFixed(2)}" aria-label="${esc(card.label)} strength" ${compatible?'':'disabled'}></div>`+
          `<div class=hint>${esc(card.detail||'')}</div>`;
        box.appendChild(row);
        const slider=row.querySelector('input[type=range]'),out=row.querySelector('.loranumber'),toggle=row.querySelector('.loratoggle'),meta=row.querySelector('.lorarowmeta');
        const sliderMin=0,sliderMax=5;
        const sliderValueFor=n=>Math.max(sliderMin,Math.min(sliderMax,Number(n)));
        const syncState=(n,{normalizeNumber=true}={})=>{
          if(!Number.isFinite(n))return;
          const conflict=(card.kind==='motion8'||card.kind==='lightning')?accelerationConflict(card.kind,n):'';
          if(conflict){
            slider.value=String(sliderValueFor(st.strength||0));
            out.value=String(st.strength||0);
            meta.textContent=conflict;
            return;
          }
          // The numeric field is authoritative and intentionally unbounded. The
          // slider is only a 0–5 convenience control, so out-of-range numbers pin
          // the thumb to the nearest endpoint without changing the stored strength.
          st.strength=n;
          slider.value=String(sliderValueFor(n));
          if(normalizeNumber)out.value=String(n);
          const on=Math.abs(n)>1e-6;
          toggle.classList.toggle('on',on);toggle.textContent=on?'ON':'OFF';toggle.setAttribute('aria-pressed',on?'true':'false');
          meta.textContent=on?`active · ${n}`:'off';
        };
        const commitNumber=v=>{const n=Number(v);if(Number.isFinite(n))syncState(n)};
        slider.addEventListener('input',()=>syncState(Number(slider.value)));
        out.addEventListener('input',()=>{
          const raw=out.value.trim();
          if(raw===''||raw==='-'||raw==='+'||raw==='.'||raw==='-.'||raw==='+.'||/[eE][+-]?$/.test(raw))return;
          const n=Number(raw);if(Number.isFinite(n))syncState(n,{normalizeNumber:false});
        });
        out.addEventListener('change',()=>commitNumber(out.value));
        out.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();commitNumber(out.value);out.blur()}});
        toggle.onclick=async e=>{
          e.preventDefault();
          if(toggle.disabled)return;
          const enabling=!toggle.classList.contains('on');

          // The switch is authoritative: OFF always means strength 0.00 and ON
          // always means strength 1.00. syncState updates the stored strength,
          // numeric field, slider thumb, switch label, and status text together.
          if((card.kind==='managed360'||card.kind==='managedvr180')&&!card.installed){
            if(!enabling){syncState(0);return}
            toggle.disabled=true;slider.disabled=true;out.disabled=true;
            meta.textContent='starting download…';
            try{
              const file=await _installManagedLoraCard(card,meta,row);
              const oldKey=_cardKey(card),state=LORA_CARD_STATE.get(oldKey)||st;
              state.strength=Number(card.onStrength||(card.kind==='managedvr180'?1.0:0.75));
              LORA_CARD_STATE.delete(oldKey);
              LORA_CARD_STATE.set('file:'+file,state);
              await applyManagedLoraOutputPreset();
              renderNamedLoraRows(window.H3META||{});
            }catch(err){
              st.strength=0;
              meta.textContent='download failed';
              await uiAlert(String(err.message||err),(card.kind==='managedvr180'?'VR180 SBS':'360')+' LoRA download failed');
              renderNamedLoraRows(window.H3META||{});
            }
            return;
          }
          if(card.kind==='catalog'&&!card.installed){
            if(!enabling){syncState(0);return}
            toggle.disabled=true;
            meta.textContent='downloading…';
            const file=await _installCatalogCard(card);
            if(!file){renderNamedLoraRows(window.H3META||{});return}
            const ns=LORA_CARD_STATE.get('file:'+file)||{strength:0};
            ns.strength=1;
            LORA_CARD_STATE.set('file:'+file,ns);
            renderNamedLoraRows(window.H3META||{});
            return;
          }
          syncState(enabling?((card.kind==='managed360'||card.kind==='managedvr180')?Number(card.onStrength||(card.kind==='managedvr180'?1.0:0.75)):1):0);
          if(enabling&&(card.kind==='managed360'||card.kind==='managedvr180'))await applyManagedLoraOutputPreset();
        };
      }
    }
    function syncUnifiedLoraCompatibility(){renderNamedLoraRows(window.H3META||{});updateDeliveryResolutionHint()}
    $('unet').addEventListener('change',syncUnifiedLoraCompatibility);
    if($('delivery_resolution'))$('delivery_resolution').addEventListener('change',()=>updateDeliveryResolutionHint());

    function activeCreativeLoraStack(){
      const m=window.H3META||{},out=[];
      for(const card of _namedLoraCards(m)){
        if(!['creative','managed360','managedvr180'].includes(card.kind))continue;
        const st=_stateForCard(card),strength=Number(st.strength||0);
        if(card.file&&Math.abs(strength)>1e-6&&_cardCompatible(card,m))out.push({file:card.file,strength});
      }
      return out;
    }
    async function ensureActiveManagedLorasInstalled(){
      // A saved Studio config can restore a managed LoRA at a nonzero strength
      // even on a fresh runtime where the weight has not been downloaded yet.
      // Treat that restored ON state exactly like clicking the switch: download it
      // first through the progress-tracked installer, then submit generation.
      let m=window.H3META||{};
      for(const card of _namedLoraCards(m)){
        if(!['managed360','managedvr180'].includes(card.kind))continue;
        const st=_stateForCard(card),strength=Number(st.strength||0);
        if(Math.abs(strength)<=1e-6||!_cardCompatible(card,m)||card.installed)continue;
        const key=_cardKey(card);
        const row=[...document.querySelectorAll('#unified_lora_rows .lorarow')].find(x=>x.dataset.loraKey===key);
        const meta=row&&row.querySelector('.lorarowmeta');
        if(!row||!meta)throw new Error('Could not locate the managed LoRA progress row. Refresh the Studio and try again.');
        const toggle=row.querySelector('.loratoggle'),slider=row.querySelector('input[type=range]'),num=row.querySelector('.loranumber');
        if(toggle)toggle.disabled=true;if(slider)slider.disabled=true;if(num)num.disabled=true;
        meta.textContent='starting download…';
        const file=await _installManagedLoraCard(card,meta,row);
        const state=LORA_CARD_STATE.get(key)||st;
        // Preserve the exact saved/user-entered strength instead of replacing it
        // with the recommended switch-on default during automatic restoration.
        state.strength=strength;
        LORA_CARD_STATE.delete(key);
        LORA_CARD_STATE.set('file:'+file,state);
        m=window.H3META||{};
        renderNamedLoraRows(m);
      }
    }

    function submittedSpecialStrength(kind){
      const m=window.H3META||{},card=_namedLoraCards(m).find(x=>x.kind===kind);
      if(!card||!_cardCompatible(card,m))return 0;
      return Number(_stateForCard(card).strength||0);
    }
    function accelerationConflict(kind=null,strength=0){
      const value=k=>kind===k?Number(strength):submittedSpecialStrength(k);
      const motion=Math.abs(value('motion8'))>1e-6;
      const lightning=Math.abs(value('lightning'))>1e-6;
      if(motion&&(lightning||window.MEDIUM8_PRESET_ACTIVE||window.TAOMATE_PRESET_ACTIVE)){
        return 'Motion Enhancer cannot run with FAST / ULTRA / MEDIUM acceleration. To use Motion Enhancer, select QUALITY and turn Fast-Mode Accelerator OFF, then enable Motion Enhancer. To keep acceleration, turn Motion Enhancer OFF. Your selections have not been changed.';
      }
      return '';
    }
    function resetNamedLoras(){
      LORA_CARD_STATE.clear();renderNamedLoraRows(window.H3META||{});
    }

    function openLoraInstallModal(){
      $('lora_install_modal').classList.add('show');
      $('lora_source').focus();
    }
    function closeLoraInstallModal(){
      $('lora_install_modal').classList.remove('show');
    }
    $('install_lora').onclick=e=>{e.preventDefault();openLoraInstallModal()};
    $('lora_install_close').onclick=()=>closeLoraInstallModal();
    $('lora_install_modal').addEventListener('click',e=>{if(e.target===$('lora_install_modal'))closeLoraInstallModal()});

    $('lora_check_source').onclick=async e=>{
      e.preventDefault();
      const source=$('lora_source').value.trim();
      const revision=$('lora_revision').value.trim()||'main';
      if(!source){await uiAlert('Paste a Hugging Face or CivitAI source first.','Add LoRA');return}
      $('lora_check_source').disabled=true;
      $('lora_download_btn').disabled=true;
      $('lora_candidate').disabled=true;
      $('lora_download_progress').style.width='0%';
      $('lora_download_text').textContent='Inspecting source…';
      $('lora_source_type').value='checking…';
      try{
        const resp=await fetch('/api/loras/inspect',{
          method:'POST',
          headers:{'Content-Type':'application/json'},
          body:JSON.stringify({source,revision})
        });
        const r=await _readJsonResponse(resp,'LoRA source inspection');
        if(!resp.ok||r.error)throw new Error(r.error||'Could not inspect LoRA source.');
        $('lora_source_type').value=(r.source_type||'unknown').toUpperCase();
        if(r.source_type==='hf'&&r.revision)$('lora_revision').value=r.revision;
        $('lora_candidate').innerHTML=(r.candidates||[]).map(x=>
          `<option value="${esc(x.key)}">${esc(x.label||x.filename)} · ${x.size?_humanBytes(x.size):'size unknown'}</option>`
        ).join('');
        if(r.preferred_key&&[...$('lora_candidate').options].some(x=>x.value===r.preferred_key))$('lora_candidate').value=r.preferred_key;
        const count=(r.candidates||[]).length;
        $('lora_candidate').disabled=!count;
        $('lora_download_btn').disabled=!count;
        $('lora_download_text').textContent=
          `${count} .safetensors file${count===1?'':'s'} found${r.preferred_key?' · best match preselected':''}.`;
      }catch(err){
        $('lora_source_type').value='error';
        $('lora_download_text').textContent=String(err.message||err);
        await uiAlert(String(err.message||err),'LoRA source inspection failed');
      }finally{
        $('lora_check_source').disabled=false;
      }
    };

    async function pollLoraDownload(id){
      while(true){
        const resp=await fetch('/api/loras/progress/'+encodeURIComponent(id),{cache:'no-store'});
        const r=await _readJsonResponse(resp,'LoRA download status');
        if(!resp.ok)throw new Error(r.error||'LoRA download status failed.');
        const pct=r.pct==null?0:Math.max(0,Math.min(100,Number(r.pct)));
        $('lora_download_progress').style.width=pct+'%';
        $('lora_download_text').textContent=
          `${r.stage||r.status} · ${r.downloaded_text||'0 B'} / ${r.total_text||'unknown'}${r.speed_text?' · '+r.speed_text:''}${r.pct==null?'':` · ${pct.toFixed(1)}%`}`;
        if(r.status==='done')return r;
        if(r.status==='error')throw new Error(r.error||'LoRA download failed.');
        await new Promise(resolve=>setTimeout(resolve,400));
      }
    }

    $('lora_download_btn').onclick=async e=>{
      e.preventDefault();
      const source=$('lora_source').value.trim();
      const revision=$('lora_revision').value.trim()||'main';
      const candidate_key=$('lora_candidate').value;
      if(!source||!candidate_key){await uiAlert('Check the source and choose a LoRA file first.','Add LoRA');return}
      $('lora_download_btn').disabled=true;
      $('lora_check_source').disabled=true;
      say('downloading LoRA…');
      try{
        const resp=await fetch('/api/loras/install',{
          method:'POST',
          headers:{'Content-Type':'application/json'},
          body:JSON.stringify({source,revision,candidate_key})
        });
        const r=await _readJsonResponse(resp,'LoRA download start');
        if(!resp.ok||r.error)throw new Error(r.error||'Could not start LoRA download.');
        const done=await pollLoraDownload(r.id);
        await loadMeta();
        LORA_CARD_STATE.set('file:'+done.file,{strength:1});
        renderNamedLoraRows(window.H3META||{});
        $('lora_download_progress').style.width='100%';
        $('lora_download_text').textContent=`Installed ${done.file} · added to the rack at strength 1.00.`;
        say('LoRA installed · '+done.file);
      }catch(err){
        $('lora_download_text').textContent=String(err.message||err);
        await uiAlert(String(err.message||err),'LoRA download failed');
      }finally{
        $('lora_download_btn').disabled=false;
        $('lora_check_source').disabled=false;
      }
    };

    $('lora_source').addEventListener('keydown',e=>{
      if(e.key==='Enter'){e.preventDefault();$('lora_check_source').click()}
    });


    function syncMotionPace(){$('motion_pace_value').textContent=Number($('playback_speed').value||1).toFixed(2)+'×'}
    $('playback_speed').addEventListener('input',syncMotionPace);syncMotionPace();

    const NEXT_SCENE_STORE_KEY='h3_next_scene_story_director_v2';
    const NEXT_SCENE_DEFAULT={director:'gpt-5.6-terra',imageModel:'gpt-image-2.5-flare',quality:'auto',context:'',useTimeline:true,useStage:true};
    let NEXT_SCENE_RESULT_FILE='';
    let NEXT_SCENE_PENDING_TOKEN='';
    function getNextSceneSettings(){try{return {...NEXT_SCENE_DEFAULT,...JSON.parse(localStorage.getItem(NEXT_SCENE_STORE_KEY)||'{}')}}catch(e){return {...NEXT_SCENE_DEFAULT}}}
    function saveNextSceneSettings(v){localStorage.setItem(NEXT_SCENE_STORE_KEY,JSON.stringify({...NEXT_SCENE_DEFAULT,...v}))}
    function nextSceneBudgetText(){
      const mode=$('length_mode')?.value||'seconds';
      const pace=Number($('playback_speed')?.value||1);
      if(mode==='frames')return `${$('frames')?.value||'?'} frame budget · director fits beat`;
      const d=Number($('duration')?.value||7),cap=d>=4?Math.min(15,d):d;
      return `${cap.toFixed(2)}s max · director-fit · ${pace.toFixed(2)}×`;
    }
    function syncNextSceneModal(){
      const s=getNextSceneSettings();
      if([...$('next_scene_director').options].some(o=>o.value===s.director))$('next_scene_director').value=s.director;
      if([...$('next_scene_model').options].some(o=>o.value===s.imageModel))$('next_scene_model').value=s.imageModel;
      if([...$('next_scene_quality').options].some(o=>o.value===s.quality))$('next_scene_quality').value=s.quality;
      $('next_scene_context').value=s.context||'';
      $('next_scene_use_timeline').checked=s.useTimeline!==false;
      $('next_scene_use_stage').checked=s.useStage!==false;
      $('next_scene_budget').textContent=nextSceneBudgetText();
    }
    async function refreshNextSceneMeta(){
      const st=$('next_scene_status');st.className='apstatus';st.textContent='Checking Story Director + sequence memory…';
      try{
        const r=await fetch('/api/next_scene/meta',{cache:'no-store'}),d=await r.json();
        if(!r.ok||d.error)throw new Error(d.error||`HTTP ${r.status}`);
        if(!d.key_available){st.className='apstatus err';st.textContent='OPENAI_API_KEY is not available to this UI process.';return d}
        const memory=d.has_story_memory?'story memory active':'building story memory';
        const visual=d.has_stage_reference?'previous frame available':'no previous frame yet';
        st.className='apstatus ok';st.textContent=`✓ ${d.active_sequence||'active sequence'} · ${memory} · ${visual}`;
        return d
      }catch(e){st.className='apstatus err';st.textContent='Could not check Story Director: '+String(e&&e.message?e.message:e);return null}
    }
    function openNextSceneModal(){syncNextSceneModal();$('next_scene_modal').classList.add('show');refreshNextSceneMeta();setTimeout(()=>$('next_scene_instruction').focus(),0)}
    function closeNextSceneModal(){saveNextSceneSettings({director:$('next_scene_director').value,imageModel:$('next_scene_model').value,quality:$('next_scene_quality').value,context:$('next_scene_context').value,useTimeline:$('next_scene_use_timeline').checked,useStage:$('next_scene_use_stage').checked});$('next_scene_modal').classList.remove('show')}
    $('next_scene_btn').onclick=openNextSceneModal;$('next_scene_close').onclick=closeNextSceneModal;$('next_scene_cancel').onclick=closeNextSceneModal;
    $('next_scene_modal').addEventListener('click',e=>{if(e.target===$('next_scene_modal'))closeNextSceneModal()});
    $('next_scene_preview').onclick=()=>{if(NEXT_SCENE_RESULT_FILE)showImageModal('/out/'+encodeURIComponent(NEXT_SCENE_RESULT_FILE)+'?t='+Date.now())};

    async function assignOutFileToFrame(fileName,kind){
      if(!fileName)return;
      const resp=await fetch('/out/'+encodeURIComponent(fileName)+'?t='+Date.now());
      if(!resp.ok)throw new Error(`Could not fetch generated/reference image (HTTP ${resp.status}).`);
      const blob=await resp.blob();
      const file=new File([blob],fileName,{type:blob.type||'image/png'});
      const dt=new DataTransfer();dt.items.add(file);$(kind+'_frame').files=dt.files;
      $(kind+'_frame').dispatchEvent(new Event('change',{bubbles:true}));
      if(currentModelMode()!=='fl2va')await setModelMode('fl2va');
    }

    $('next_scene_generate').onclick=async()=>{
      const instruction=$('next_scene_instruction').value.trim(),context=$('next_scene_context').value.trim();
      const btn=$('next_scene_generate'),mainBtn=$('next_scene_btn');
      const settings={director:$('next_scene_director').value,imageModel:$('next_scene_model').value,quality:$('next_scene_quality').value,context,useTimeline:$('next_scene_use_timeline').checked,useStage:$('next_scene_use_stage').checked};
      saveNextSceneSettings(settings);
      const fd=new FormData();
      fd.append('director_model',settings.director);fd.append('image_model',settings.imageModel);fd.append('quality',settings.quality);fd.append('story_context',context);fd.append('instruction',instruction);
      fd.append('current_prompt',$('prompt').value||'');fd.append('width',$('width').value||'1024');fd.append('height',$('height').value||'1024');
      fd.append('length_mode',$('length_mode').value||'seconds');fd.append('duration',$('duration').value||'7');fd.append('frames',$('frames').value||'175');fd.append('playback_speed',$('playback_speed').value||'1');
      fd.append('use_timeline',settings.useTimeline?'1':'0');fd.append('use_stage_reference',settings.useStage?'1':'0');
      btn.disabled=true;mainBtn.disabled=true;mainBtn.classList.add('working');mainBtn.textContent='▣ DIRECTING…';btn.textContent='DIRECTING…';
      $('next_scene_status').className='apstatus';$('next_scene_status').textContent=`${settings.director.endsWith('sol')?'Sol':'Terra'} is planning the beat, building the H3 endpoint, then auditing/repairing it…`;say('Story Director · '+settings.director);
      try{
        const resp=await fetch('/api/next_scene',{method:'POST',body:fd});
        const r=await resp.json();
        if(!resp.ok||r.error)throw new Error(r.error||`HTTP ${resp.status}`);
        NEXT_SCENE_RESULT_FILE=r.file; NEXT_SCENE_PENDING_TOKEN=r.pending_token||'';
        const src='/out/'+encodeURIComponent(r.file)+'?t='+Date.now();
        $('next_scene_preview').src=src;$('next_scene_preview_wrap').classList.add('show');
        const auditLine=r.audit_pass?`✓ endpoint audit ${esc(r.audit_score)}/100${Number(r.repairs||0)?` · ${esc(r.repairs)} auto-repair${Number(r.repairs)===1?'':'s'}`:''}`:`⚠ endpoint audit ${esc(r.audit_score)}/100 · not auto-applied`;
        const role=r.mode==='fl2va'?'FL2VA destination frame':'I2VA opening frame';
        $('next_scene_preview_info').innerHTML=`<b>${esc(r.scene_title||'Next Scene')}</b><br>${esc(Number(r.duration||0).toFixed(2)+'s final')} · ${esc(r.frames+' H3 frames')}<br>${esc(role)}<br>${auditLine}<br>${esc(r.director_model)} → ${esc(r.image_model)}${r.used_reference?'<br>✓ motion-boundary continuity':''}${r.story_pending?'<br>◌ story state pending actual H3 audit':''}`;
        if(r.audit_pass){
          $('prompt').value=r.h3_prompt||'';$('prompt').dispatchEvent(new Event('input',{bubbles:true}));
          if($('length_mode').value!=='seconds'){$('length_mode').value='seconds';$('length_mode').dispatchEvent(new Event('change',{bubbles:true}))}
          $('duration').value=Number(r.duration||7).toFixed(2);$('duration').dispatchEvent(new Event('input',{bubbles:true}));$('duration').dispatchEvent(new Event('change',{bubbles:true}));
          if(r.mode==='fl2va'){
            if(r.start_frame_file)await assignOutFileToFrame(r.start_frame_file,'first');
            await assignOutFileToFrame(r.file,'last');
            if($('continuity_enabled'))$('continuity_enabled').checked=true;
          }else{
            await assignOutFileToFrame(r.file,'first');
            if($('last_frame')){$('last_frame').value='';$('last_frame').dispatchEvent(new Event('change',{bubbles:true}))}
          }
          $('next_scene_status').className='apstatus ok';$('next_scene_status').textContent=`✓ ${r.scene_title||'Next scene'} staged · ${Number(r.duration||0).toFixed(2)}s ${r.mode?.toUpperCase()||'H3'} prompt + endpoint loaded. Story becomes canon only after the generated H3 clip passes audit.`;
          say('Next scene staged · generate H3 to commit story canon');
        }else{
          $('next_scene_status').className='apstatus err';$('next_scene_status').textContent=`Audit remained below production threshold after ${r.repairs||0} repair pass${Number(r.repairs||0)===1?'':'es'}. Preview kept, but story state/prompt inputs were not advanced.`;
          say('Next scene needs review · story state not advanced');
        }
      }catch(e){
        $('next_scene_status').className='apstatus err';$('next_scene_status').textContent=String(e&&e.message?e.message:e);say('Story Director next scene failed');
      }finally{
        btn.disabled=false;mainBtn.disabled=false;mainBtn.classList.remove('working');mainBtn.textContent='▣ NEXT SCENE';btn.textContent='AUTO NEXT SCENE';$('next_scene_budget').textContent=nextSceneBudgetText();
      }
    };

    const AP_STORE_KEY='h3_auto_prompt_settings_v86';
    const AP_LEGACY_STORE_KEY='h3_auto_prompt_settings_v83';
    const AP_PROFILE_STORE_KEY='h3_auto_prompt_instruction_profiles_v86';
    const AP_ACTIVE_PROFILE_KEY='h3_auto_prompt_active_profile_v86';
    const AP_DEFAULT={model:'gpt-5.6-terra',customModel:'',extra:''};

    function getAPSettings(){try{const raw=localStorage.getItem(AP_STORE_KEY)||localStorage.getItem(AP_LEGACY_STORE_KEY)||'{}';return {...AP_DEFAULT,...JSON.parse(raw)}}catch(e){return {...AP_DEFAULT}}}
    function saveAPSettings(s){localStorage.setItem(AP_STORE_KEY,JSON.stringify({...AP_DEFAULT,...s}))}
    function getAPProfiles(){try{const a=JSON.parse(localStorage.getItem(AP_PROFILE_STORE_KEY)||'[]');return Array.isArray(a)?a.filter(x=>x&&x.id&&x.name):[]}catch(e){return []}}
    function saveAPProfiles(a){localStorage.setItem(AP_PROFILE_STORE_KEY,JSON.stringify(a))}
    function activeAPProfileId(){return localStorage.getItem(AP_ACTIVE_PROFILE_KEY)||''}
    function setActiveAPProfileId(id){if(id)localStorage.setItem(AP_ACTIVE_PROFILE_KEY,id);else localStorage.removeItem(AP_ACTIVE_PROFILE_KEY)}
    function currentAPModel(){const s=getAPSettings();return s.model==='__custom__'?(s.customModel||'').trim():(s.model||AP_DEFAULT.model)}

    function syncAPProfileSelectors(){
      const profiles=getAPProfiles(),active=activeAPProfileId();
      const opts=['<option value="">Current / unsaved</option>'].concat(profiles.map(p=>`<option value="${esc(p.id)}">${esc(p.name)}</option>`)).join('');
      // Saved instruction profiles live only inside the ⚙ settings modal.
      // Keep the main Prompt toolbar intentionally clean: AUTO PROMPT + settings only.
      $('ap_profile_select').innerHTML=opts;
      const valid=profiles.some(p=>p.id===active)?active:'';
      $('ap_profile_select').value=valid;
      const p=profiles.find(x=>x.id===valid);
      $('ap_profile_name').value=p?p.name:'';
      $('ap_profile_delete').disabled=!p;
    }

    function syncAPModal(){
      const s=getAPSettings();
      $('ap_model').value=[...$('ap_model').options].some(o=>o.value===s.model)?s.model:'__custom__';
      $('ap_custom_model').value=s.customModel||((s.model&&!['gpt-5.6-terra','gpt-5.6-sol','gpt-5.6-luna','__custom__'].includes(s.model))?s.model:'');
      $('ap_extra').value=s.extra||'';
      $('ap_custom_wrap').style.display=$('ap_model').value==='__custom__'?'block':'none';
      syncAPProfileSelectors();
    }

    function applyAPProfile(id){
      if(!id){setActiveAPProfileId('');syncAPProfileSelectors();return}
      const p=getAPProfiles().find(x=>x.id===id);if(!p)return;
      saveAPSettings({model:p.model||AP_DEFAULT.model,customModel:p.customModel||'',extra:p.extra||''});
      setActiveAPProfileId(id);syncAPModal();syncAPProfileSelectors();
      $('auto_prompt_hint').innerHTML=`Auto Prompt instructions: <b>${esc(p.name)}</b> · model <b>${esc(currentAPModel())}</b>.`;
      say('Auto Prompt profile selected · '+p.name);
    }

    async function checkAPKey(){const el=$('ap_key_status');el.className='apstatus';el.textContent='Checking OPENAI_API_KEY…';try{const d=await(await fetch('/api/auto_prompt/meta',{cache:'no-store'})).json();if(d.key_available){el.className='apstatus ok';el.textContent='✓ OPENAI_API_KEY available to Auto Prompt.'}else{el.className='apstatus err';el.textContent='Optional OPENAI_API_KEY is not set. Core H3 generation still works; add the key in Colab Secrets and rerun to enable Auto Prompt.'}}catch(e){el.className='apstatus err';el.textContent='Could not check OPENAI_API_KEY.'}}
    function openAPModal(){syncAPModal();$('auto_prompt_modal').classList.add('show');checkAPKey();$('ap_profile_select').focus()}
    function closeAPModal(){$('auto_prompt_modal').classList.remove('show')}
    $('auto_prompt_settings').onclick=openAPModal;$('ap_close').onclick=closeAPModal;$('ap_cancel').onclick=closeAPModal;
    $('auto_prompt_modal').addEventListener('click',e=>{if(e.target===$('auto_prompt_modal'))closeAPModal()});
    $('ap_model').onchange=()=>{$('ap_custom_wrap').style.display=$('ap_model').value==='__custom__'?'block':'none'};
    $('ap_profile_select').onchange=()=>applyAPProfile($('ap_profile_select').value);

    $('ap_profile_save').onclick=()=>{
      const name=$('ap_profile_name').value.trim(),model=$('ap_model').value,customModel=$('ap_custom_model').value.trim(),extra=$('ap_extra').value;
      if(!name){$('ap_key_status').className='apstatus err';$('ap_key_status').textContent='Give this instruction profile a name first.';return}
      if(model==='__custom__'&&!customModel){$('ap_key_status').className='apstatus err';$('ap_key_status').textContent='Enter a custom model ID first.';return}
      const profiles=getAPProfiles();let id=activeAPProfileId();const active=profiles.find(p=>p.id===id);
      if(!active||active.name!==name){const same=profiles.find(p=>p.name.toLowerCase()===name.toLowerCase());id=same?same.id:((crypto&&crypto.randomUUID)?crypto.randomUUID():`${Date.now()}-${Math.random()}`)}
      const row={id,name,model,customModel,extra,updated:Date.now()},idx=profiles.findIndex(p=>p.id===id);
      if(idx>=0)profiles[idx]=row;else profiles.push(row);
      profiles.sort((a,b)=>a.name.localeCompare(b.name));saveAPProfiles(profiles);saveAPSettings({model,customModel,extra});setActiveAPProfileId(id);syncAPProfileSelectors();
      $('ap_key_status').className='apstatus ok';$('ap_key_status').textContent=`✓ Saved instruction profile "${name}".`;
      $('auto_prompt_hint').innerHTML=`Auto Prompt instructions: <b>${esc(name)}</b> · model <b>${esc(model==='__custom__'?customModel:model)}</b>.`;
      say('Auto Prompt instruction profile saved · '+name);
    };

    $('ap_profile_delete').onclick=async()=>{
      const id=activeAPProfileId(),p=getAPProfiles().find(x=>x.id===id);if(!p)return;
      const ok=await uiConfirm(`Delete saved Auto Prompt instruction profile "${p.name}"?`,{title:'Delete Auto Prompt profile',confirmLabel:'Delete'});if(!ok)return;
      saveAPProfiles(getAPProfiles().filter(x=>x.id!==id));setActiveAPProfileId('');syncAPProfileSelectors();$('ap_profile_name').value='';
      $('ap_key_status').className='apstatus';$('ap_key_status').textContent='Profile deleted. Current instructions remain until you change them.';say('Auto Prompt profile deleted');
    };

    $('ap_save').onclick=()=>{
      const model=$('ap_model').value,customModel=$('ap_custom_model').value.trim(),extra=$('ap_extra').value;
      if(model==='__custom__'&&!customModel){$('ap_key_status').className='apstatus err';$('ap_key_status').textContent='Enter a custom model ID first.';return}
      saveAPSettings({model,customModel,extra});
      const active=getAPProfiles().find(p=>p.id===activeAPProfileId());
      if(active&&(active.model!==model||active.customModel!==customModel||active.extra!==extra))setActiveAPProfileId('');
      syncAPProfileSelectors();closeAPModal();
      $('auto_prompt_hint').innerHTML=`Auto Prompt model: <b>${esc(model==='__custom__'?customModel:model)}</b> · current instructions saved locally.`;
      say('Auto Prompt settings saved');
    };

    syncAPProfileSelectors();
    $('auto_prompt_btn').onclick=async()=>{
      const s=getAPSettings(),model=currentAPModel(),btn=$('auto_prompt_btn'),hint=$('auto_prompt_hint');
      if(!model){openAPModal();return}
      const fd=new FormData();
      fd.append('rough_prompt',$('prompt').value||'');
      fd.append('model',model);
      fd.append('extra_instructions',s.extra||'');
      for(const k of ['duration','width','height','playback_speed','use_stage_last'])fd.append(k,$(k).value);
      for(const k of ['first_frame','last_frame'])if($(k).files[0])fd.append(k,$(k).files[0]);
      btn.disabled=true;btn.classList.add('working');btn.textContent='✦ WRITING H3 PROMPT…';
      hint.textContent='Analyzing intent'+(($('first_frame').files[0]||$('last_frame').files[0]||$('use_stage_last').value==='1')?' + reference frame(s)':'')+'…';
      say('Auto Prompt · '+model);
      try{
        const resp=await fetch('/api/auto_prompt',{method:'POST',body:fd});
        const r=await resp.json();
        if(r.adult_ack_required){
          const ok=await requestAdultAcknowledgement();
          if(ok){setTimeout(()=>$('auto_prompt_btn').click(),0);return}
          hint.textContent='Adult Auto Prompt request cancelled; rough prompt preserved.';
          return;
        }
        if(r.error){
          hint.innerHTML=`<span style="color:#ff8181">${esc(r.error)}</span><br>Raw prompt preserved — GENERATE still sends it directly to local H3.`;
          say('Auto Prompt failed · raw prompt preserved');return
        }
        $('prompt').value=r.prompt||'';$('prompt').dispatchEvent(new Event('input',{bubbles:true}));
        const refs=[r.used_first_image?'FIRST':null,r.used_last_image?'LAST':null].filter(Boolean).join(' + ');
        hint.innerHTML=`✓ <b>${esc(r.model)}</b> · ${esc(String(r.mode||'').toUpperCase())}${refs?` · ${refs} vision reference${refs.includes(' + ')?'s':''} used`:''}`;
        say('Auto Prompt ready · prompt field populated')
      }catch(e){
        hint.innerHTML=`<span style="color:#ff8181">Auto Prompt request failed: ${esc(e)}</span><br>Raw prompt preserved — GENERATE remains local.`;
        say('Auto Prompt failed · raw prompt preserved')
      }finally{
        btn.disabled=false;btn.classList.remove('working');btn.textContent='✦ AUTO PROMPT'
      }
    };
    function syncStageClear(){
      const hasVideo=!!$('vwrap').querySelector('video');
      $('stage_controls').style.display=hasVideo?'flex':'none';
    }
    async function _waitForVideoMetadata(v){
      if(Number.isFinite(v.duration)&&v.duration>0&&v.videoWidth&&v.videoHeight)return;
      await new Promise((resolve,reject)=>{
        const done=()=>{cleanup();resolve()};
        const fail=()=>{cleanup();reject(new Error('Could not read staged video metadata.'))};
        const cleanup=()=>{v.removeEventListener('loadedmetadata',done);v.removeEventListener('error',fail)};
        v.addEventListener('loadedmetadata',done,{once:true});
        v.addEventListener('error',fail,{once:true});
        try{v.load()}catch(_){}
      });
    }
    async function stageLastFrameToFirst(){
      const v=$('vwrap').querySelector('video');
      if(!v){await uiAlert('Put a clip on the Stage first.','No staged clip');return}
      const btn=$('stage_last_to_first');
      const originalText=btn.textContent;
      btn.classList.add('working');btn.textContent='CAPTURING…';
      try{
        await _waitForVideoMetadata(v);
        const wasPaused=v.paused;
        const oldTime=Number.isFinite(v.currentTime)?v.currentTime:0;
        try{v.pause()}catch(_){}
        const frameStep=1/24;
        const target=Math.max(0,Number(v.duration)-frameStep);
        if(Math.abs(v.currentTime-target)>0.002){
          await new Promise((resolve,reject)=>{
            let settled=false;
            const finish=()=>{if(settled)return;settled=true;cleanup();resolve()};
            const fail=()=>{if(settled)return;settled=true;cleanup();reject(new Error('Could not seek to the last frame.'))};
            const cleanup=()=>{v.removeEventListener('seeked',finish);v.removeEventListener('error',fail)};
            v.addEventListener('seeked',finish,{once:true});
            v.addEventListener('error',fail,{once:true});
            v.currentTime=target;
          });
        }
        const canvas=document.createElement('canvas');
        canvas.width=v.videoWidth;canvas.height=v.videoHeight;
        const ctx=canvas.getContext('2d',{alpha:false});
        if(!ctx)throw new Error('Canvas capture is unavailable in this browser.');
        ctx.drawImage(v,0,0,canvas.width,canvas.height);
        const blob=await new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(new Error('Could not encode the captured frame.')),'image/png'));
        const file=new File([blob],`stage_last_${Date.now()}.png`,{type:'image/png'});
        const dt=new DataTransfer();dt.items.add(file);
        $('first_frame').files=dt.files;

        // The existing first-frame change handler updates the preview, aspect,
        // continuation flag, and generation payload exactly like a normal upload.
        $('first_frame').dispatchEvent(new Event('change',{bubbles:true}));
        if(currentModelMode()!=='fl2va')await setModelMode('fl2va');

        // Restore the viewer position so grabbing a frame does not wreck the Stage.
        try{
          if(Number.isFinite(oldTime)&&Math.abs(oldTime-target)>0.002)v.currentTime=Math.min(oldTime,v.duration||oldTime);
          if(!wasPaused){
            const playPromise=v.play();
            if(playPromise&&playPromise.catch)playPromise.catch(()=>{});
          }
        }catch(_){}
        say('stage last frame assigned to FIRST FRAME');
      }catch(e){
        await uiAlert(String(e&&e.message?e.message:e),'Could not capture last frame');
      }finally{
        btn.classList.remove('working');btn.textContent=originalText;
      }
    }
    $('stage_last_to_first').onclick=stageLastFrameToFirst;
    $('clear_stage').onclick=()=>{$('vwrap').innerHTML='<div id="empty">generated video appears here</div>';$('meta').textContent='';syncStageClear();say('stage cleared')};
    syncStageClear();

    function setPanelMin(panel,on){panel.classList.toggle('minimized',!!on)}
    $('history_hide').onclick=()=>{$('history_panel').style.display='none'};
    $('queue_hide').onclick=()=>{$('queue_panel').style.display='none'};
    $('show_history').onclick=()=>{setPanelMin($('history_panel'),false);$('history_panel').style.display='block';$('history_panel').style.zIndex=1210};
    $('show_queue').onclick=()=>{setPanelMin($('queue_panel'),false);$('queue_panel').style.display='block';$('queue_panel').style.zIndex=1210};
    $('show_console').onclick=()=>{$('consolebox').style.display='block';$('consolebox').style.zIndex=1220};
    $('history_expand').onclick=()=>{const p=$('history_panel');const big=p.dataset.big==='1';p.dataset.big=big?'0':'1';p.style.width=big?'':'min(500px,calc(100vw - 20px))';$('history_expand').textContent=big?'⛶ Expand':'↙ Normal'};
    function makeFloating(panel){
      const head=panel.querySelector('.floathead');let drag=null;
      head.addEventListener('pointerdown',e=>{if(e.target.closest('button'))return;const r=panel.getBoundingClientRect();drag={dx:e.clientX-r.left,dy:e.clientY-r.top};head.setPointerCapture(e.pointerId)});
      head.addEventListener('pointermove',e=>{if(!drag)return;const x=Math.max(4,Math.min(window.innerWidth-panel.offsetWidth-4,e.clientX-drag.dx));const y=Math.max(4,Math.min(window.innerHeight-panel.offsetHeight-4,e.clientY-drag.dy));panel.style.left=x+'px';panel.style.top=y+'px';panel.style.right='auto';panel.style.bottom='auto'});
      head.addEventListener('pointerup',e=>{drag=null;try{head.releasePointerCapture(e.pointerId)}catch(_){}});
    }
    makeFloating($('history_panel'));makeFloating($('queue_panel'));makeFloating($('consolebox'));

    // Live raw stdout/stderr from the Python/ComfyUI process. This is global because
    // the studio only allows one GPU generation at a time.
    let consoleSeq=0;
    let consolePaused=false;
    $('clearconsole').onclick=e=>{e.preventDefault();$('console').textContent='';};
    $('copyconsole').onclick=async e=>{
      e.preventDefault();
      const text=$('console').textContent||'';
      const btn=$('copyconsole');
      try{
        if(navigator.clipboard&&window.isSecureContext){
          await navigator.clipboard.writeText(text);
        }else{
          const ta=document.createElement('textarea'); ta.value=text; ta.style.position='absolute'; ta.style.left='-9999px';
          document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove();
        }
        const old=btn.textContent; btn.textContent='COPIED'; setTimeout(()=>btn.textContent=old,900);
      }catch(err){
        const old=btn.textContent; btn.textContent='COPY FAILED'; setTimeout(()=>btn.textContent=old,1200);
      }
    };
    $('minconsole').onclick=e=>{e.preventDefault();$('consolebox').style.display='none'};
    async function pollConsole(){
      try{
        const r=await fetch('/api/console?since='+consoleSeq,{cache:'no-store'});
        const d=await r.json();
        if(Array.isArray(d.lines)&&d.lines.length){
          const box=$('console');
          const nearBottom=(box.scrollHeight-box.scrollTop-box.clientHeight)<50;
          for(const row of d.lines){
            const text=(row.stream==='stderr'?'[stderr] ':'')+row.text+'\n';
            box.appendChild(document.createTextNode(text));
            consoleSeq=Math.max(consoleSeq,Number(row.seq||0));
          }
          // Avoid unbounded browser DOM growth while retaining a useful raw tail.
          if(box.textContent.length>240000) box.textContent=box.textContent.slice(-180000);
          if(nearBottom) box.scrollTop=box.scrollHeight;
        }else if(Number(d.latest||0)>consoleSeq){
          consoleSeq=Number(d.latest||0);
        }
      }catch(e){}
      setTimeout(pollConsole,700);
    }
    pollConsole();

    // Continuous GPU telemetry. This is independent of job polling, so it remains
    // visible during model load/unload, VAE decode, muxing, and after an error.
    async function pollGPU(){
      try{
        const r=await fetch('/api/gpu',{cache:'no-store'});
        const d=await r.json();
        if(d.ok){
          const util=Number(d.util||0), mu=Number(d.mem_util||0);
          const used=Number(d.mem_used_mb||0)/1024, total=Number(d.mem_total_mb||0)/1024;
          const temp=Number(d.temp_c||0), pw=Number(d.power_w||0), pl=Number(d.power_limit_w||0);
          $('gpu_util').textContent=util.toFixed(0)+'%';
          $('gpu_vram').textContent=used.toFixed(1)+' / '+total.toFixed(1)+' GiB';
          $('gpu_memutil').textContent=mu.toFixed(0)+'%';
          $('gpu_temp').textContent=temp.toFixed(0)+' °C';
          $('gpu_power').textContent=pw.toFixed(0)+' / '+pl.toFixed(0)+' W';
          $('gpu_clock').textContent=Number(d.clock_mhz||0).toFixed(0)+' MHz';
          $('gpu_util').className='gpuv '+(util>=70?'busy':'');
          $('gpu_temp').className='gpuv '+(temp>=80?'hot':'');
        }else{
          $('gpu_util').textContent='nvidia-smi unavailable';
        }
      }catch(e){}
      setTimeout(pollGPU,1000);
    }
    pollGPU();

    // H3 uses a fixed 24-fps latent clock and legal frame lengths 17*n+5.
    function snapFrames(v){
      v=Number(v||5);
      let k=Math.round((v-5)/17);
      return Math.max(5,Math.min(3592,17*Math.max(0,k)+5));
    }
    function updateDur(){
      const mode=$('length_mode').value;
      const speed=Math.max(.05,Number($('playback_speed').value||1));
      let f;
      if(mode==='frames'){
        f=snapFrames(Number($('frames').value||124));
      }else{
        const finalSec=Math.max(.01,Number($('duration').value||7));
        f=snapFrames(finalSec*speed*24);
      }
      const modelSec=f/24;
      const finalSec=(mode==='frames'||$('continuity_enabled').checked)?modelSec/speed:Number($('duration').value||7);
      const trained=f>=124&&f<=362;
      syncMotionPace();
      $('durhint').innerHTML=`→ H3 model: <b>${f} frames / ${modelSec.toFixed(2)}s</b> · final MP4 ≈ <b>${finalSec.toFixed(2)}s</b> · motion pace ${speed.toFixed(2)}×`+
        (trained?'':`<br><span style="color:#c9a227">outside the best-tested 124–362 frame range (≈5.2–15.1s model time); H3 accepts it, but quality/memory are less predictable.</span>`);
    }
    $('duration').addEventListener('input',()=>{$('length_mode').value='seconds';updateDur();});
    $('frames').addEventListener('input',()=>{$('length_mode').value='frames';updateDur();});
    $('playback_speed').addEventListener('input',updateDur);

    function updateSparseUI(source){
      let pct;
      if(source==='slider'){
        pct=Number($('sparse_slider').value||0);
        $('sparse_percent').value=pct;
      }else{
        pct=Math.max(0,Math.min(100,Number($('sparse_percent').value||0)));
        $('sparse_percent').value=pct;
        $('sparse_slider').value=pct;
      }
      const m=window.H3META||{};
      if(m.sparse_available===false){
        $('sparsehint').textContent='Sparse attention is unavailable in this session. Set this to 0% or restart V37.';
      }else if(pct<=0){
        $('sparsehint').innerHTML='<b>Dense / max quality.</b> Sparse attention is disabled.';
      }else{
        $('sparsehint').innerHTML=`<b>${pct.toFixed(1)}% video-attention budget.</b> Lower is faster; raise this if detail or motion quality drops. 0% = dense.`;
      }
    }
    $('sparse_slider').addEventListener('input',()=>updateSparseUI('slider'));
    $('sparse_percent').addEventListener('input',()=>updateSparseUI('number'));
    $('length_mode').addEventListener('change',updateDur);
    updateDur();

    let firstImageDims=null;
    function snap32(v){return Math.max(32,Math.round(v/32)*32)}
    function fitCanvas(){
      if(!firstImageDims){say('choose a first frame first');return}
      const short=Math.max(256,snap32(Number($('short_edge').value||768)));
      const ar=firstImageDims.w/firstImageDims.h;
      let w,h;
      if(ar>=1){h=short;w=Math.max(32,Math.floor((short*ar)/32)*32)}
      else{w=short;h=Math.max(32,Math.floor((short/ar)/32)*32)}
      $('width').value=w;$('height').value=h;
      say(`canvas fitted to ${w}×${h}`);
    }
    function releaseSlotObjectURL(img){const u=img.dataset.objectUrl;if(u){try{URL.revokeObjectURL(u)}catch(_){}delete img.dataset.objectUrl}}
    function clearImageSlot(kind,{keepContinuation=false}={}){
      const input=$(kind+'_frame'),img=$(kind+'_preview'),slot=$(kind+'_slot');
      releaseSlotObjectURL(img);input.value='';img.removeAttribute('src');slot.classList.remove('has-image');delete slot.dataset.source;
      if(kind==='first'){firstImageDims=null;if(!keepContinuation){stageButtonActive(false);refreshStageState(true)}}
    }
    function showImageModal(src){if(!src)return;$('image_view_full').src=src;$('image_view_modal').classList.add('show')}
    function closeImageModal(){$('image_view_modal').classList.remove('show');$('image_view_full').removeAttribute('src')}
    $('image_view_close').onclick=closeImageModal;$('image_view_modal').addEventListener('click',e=>{if(e.target===$('image_view_modal'))closeImageModal()});
    function bindImageSlot(kind,isFirst){
      const input=$(kind+'_frame'),img=$(kind+'_preview'),slot=$(kind+'_slot'),trash=$(kind+'_trash');
      function openOrPick(){if(slot.classList.contains('has-image')&&img.src)showImageModal(img.src);else input.click()}
      slot.addEventListener('click',e=>{if(e.target.closest('.slottrash'))return;openOrPick()});
      slot.addEventListener('keydown',e=>{if((e.key==='Enter'||e.key===' ')&&!e.target.closest('.slottrash')){e.preventDefault();openOrPick()}});
      trash.addEventListener('click',e=>{e.preventDefault();e.stopPropagation();clearImageSlot(kind);say(kind+' frame cleared')});
      input.addEventListener('change',()=>{
        const f=input.files[0];if(!f){clearImageSlot(kind,{keepContinuation:true});return}
        if(isFirst){stageButtonActive(false);refreshStageState(true)}
        releaseSlotObjectURL(img);const u=URL.createObjectURL(f);img.dataset.objectUrl=u;
        img.onload=()=>{slot.classList.add('has-image');slot.dataset.source='upload';if(isFirst){firstImageDims={w:img.naturalWidth,h:img.naturalHeight};if($('auto_aspect').checked)fitCanvas()}};
        img.src=u;
      });
    }
    bindImageSlot('first',true);bindImageSlot('last',false);
    function clearRefImageSlot(index){const input=$('ref_image_'+index),img=$('ref_image_preview_'+index),slot=$('ref_image_slot_'+index);releaseSlotObjectURL(img);input.value='';img.removeAttribute('src');slot.classList.remove('has-image');delete slot.dataset.source}
    function bindRefImageSlot(index){const input=$('ref_image_'+index),img=$('ref_image_preview_'+index),slot=$('ref_image_slot_'+index),trash=$('ref_image_trash_'+index);function openOrPick(){if(slot.classList.contains('has-image')&&img.src)showImageModal(img.src);else input.click()}slot.addEventListener('click',e=>{if(e.target.closest('.slottrash'))return;openOrPick()});slot.addEventListener('keydown',e=>{if((e.key==='Enter'||e.key===' ')&&!e.target.closest('.slottrash')){e.preventDefault();openOrPick()}});trash.addEventListener('click',e=>{e.preventDefault();e.stopPropagation();clearRefImageSlot(index);say('reference image '+index+' cleared')});input.addEventListener('change',()=>{const f=input.files[0];if(!f){clearRefImageSlot(index);return}releaseSlotObjectURL(img);const u=URL.createObjectURL(f);img.dataset.objectUrl=u;img.onload=()=>{slot.classList.add('has-image');slot.dataset.source='upload'};img.src=u})}
    function bindNamedFileInput(prefix,index,emptyLabel){const input=$(prefix+'_'+index),pick=$(prefix+'_pick_'+index),clear=$(prefix+'_clear_'+index),name=$(prefix+'_name_'+index);const sync=()=>{const f=input.files[0];name.textContent=f?f.name:emptyLabel;clear.disabled=!f};pick.onclick=e=>{e.preventDefault();input.click()};clear.onclick=e=>{e.preventDefault();input.value='';sync();say(prefix.replace('_',' ')+' '+index+' cleared')};input.addEventListener('change',sync);sync()}
    function releaseRefVideoURL(video){const u=video&&video.dataset?video.dataset.objectUrl:'';if(u){try{URL.revokeObjectURL(u)}catch(e){}delete video.dataset.objectUrl}}
    const REF_VIDEO_EDIT_STATE={1:{start:0,end:null,duration:0},2:{start:0,end:null,duration:0},3:{start:0,end:null,duration:0}};
    let REF_VIDEO_MODAL_INDEX=0,REF_VIDEO_MODAL_DRAFT=null;
    function firstEmptyRefImageSlot(){for(let i=1;i<=9;i++)if(!$('ref_image_'+i).files[0])return i;return 9}
    function validRefVideoLength(seconds){return seconds>=2&&seconds<=15.05}
    function syncRefVideoTrimLabel(index){
      const st=REF_VIDEO_EDIT_STATE[index],el=$('ref_video_trim_label_'+index);if(!el)return;
      if(!st||!st.duration){el.textContent='No trim';el.classList.remove('edited');return}
      const end=Number.isFinite(st.end)?st.end:st.duration,sel=Math.max(0,end-st.start);
      const edited=st.start>.015||end<st.duration-.015,valid=validRefVideoLength(sel);
      el.textContent=!valid?`Needs trim · ${sel.toFixed(2)} s selected (2–15 s required)`:(edited?`Trim ${st.start.toFixed(2)}–${end.toFixed(2)} s · ${sel.toFixed(2)} s selected`:`Full clip · ${st.duration.toFixed(2)} s`);
      el.textContent+=' · <Video '+index+'>';
      el.classList.toggle('edited',edited||!valid);
    }
    function bindRefVideoInput(index){
      const input=$('ref_video_'+index),pick=$('ref_video_pick_'+index),clear=$('ref_video_clear_'+index),name=$('ref_video_name_'+index),preview=$('ref_video_preview_'+index),wrap=$('ref_video_preview_wrap_'+index);
      const clearPreview=()=>{try{preview.pause()}catch(e){}releaseRefVideoURL(preview);preview.removeAttribute('src');try{preview.load()}catch(e){}wrap.classList.remove('show')};
      const sync=(resetState=false)=>{
        const f=input.files[0];name.textContent=f?f.name:'No video selected';clear.disabled=!f;clearPreview();
        if(resetState)REF_VIDEO_EDIT_STATE[index]={start:0,end:null,duration:0};
        if(!f){syncRefVideoTrimLabel(index);return}
        const u=URL.createObjectURL(f);preview.dataset.objectUrl=u;preview.src=u;wrap.classList.add('show');
        preview.onloadedmetadata=()=>{
          const d=Number(preview.duration||0);const st=REF_VIDEO_EDIT_STATE[index];st.duration=d;if(!Number.isFinite(st.end)||st.end<=0||st.end>d)st.end=d;
          try{if(d>0.06)preview.currentTime=Math.min(.08,d*.02)}catch(e){}syncRefVideoTrimLabel(index);
          if(index===1&&$('ref_follow').checked)syncReferenceFollow();
        };
        preview.onerror=()=>{name.textContent=f.name+' · preview unavailable'};try{preview.load()}catch(e){}
      };
      pick.onclick=e=>{e.preventDefault();input.click()};
      clear.onclick=e=>{e.preventDefault();input.value='';sync(true);say('reference video '+index+' cleared')};
      wrap.onclick=e=>{e.preventDefault();if(input.files[0])openRefVideoEditor(index)};
      wrap.onkeydown=e=>{if((e.key==='Enter'||e.key===' ')&&input.files[0]){e.preventDefault();openRefVideoEditor(index)}};
      input.addEventListener('change',()=>sync(true));sync(false);
    }
    function refVideoOutputSize(video){
      if(!video.videoWidth||!video.videoHeight)return null;
      const projection=_managedOutputState();
      if(projection.vr180||projection.equirect360)return null;
      // Change the aspect ratio at roughly the current render cost.
      const pixels=(Number($('width').value)||768)*(Number($('height').value)||768);
      const ratio=video.videoWidth/video.videoHeight;
      if(!(pixels>0))return null;
      return {width:snap32(Math.sqrt(pixels*ratio)),height:snap32(Math.sqrt(pixels/ratio))};
    }
    function matchRefVideoOutput(size,seconds){
      $('width').value=size.width;
      $('height').value=size.height;
      $('length_mode').value='seconds';
      $('duration').value=seconds.toFixed(2);
      $('playback_speed').value='1';
      $('frames').value=snapFrames(seconds*24);
      updateDur();
    }
    function syncReferenceFollow(){
      const follow=$('ref_follow').checked;
      $('ref_follow_details').hidden=!follow;
      for(const id of ['ref_first_guide','ref_last_guide']){
        const field=$(id);
        if(follow&&!field.disabled)field.dataset.previous=field.value;
        if(follow)field.value=id==='ref_first_guide'?'1':'0';
        else if(field.disabled)field.value=field.dataset.previous||'0';
        field.disabled=follow;
      }
      if(!follow)return;
      const st=REF_VIDEO_EDIT_STATE[1],seconds=(st.end??st.duration)-st.start;
      const size=refVideoOutputSize($('ref_video_preview_1'));
      if(size&&validRefVideoLength(seconds))matchRefVideoOutput(size,seconds);
    }
    $('ref_follow').addEventListener('change',syncReferenceFollow);
    function syncRefVideoEditor(changed='',typing=false){
      const idx=REF_VIDEO_MODAL_INDEX;if(!idx||!REF_VIDEO_MODAL_DRAFT)return;const st=REF_VIDEO_MODAL_DRAFT,v=$('ref_video_editor');
      const d=Math.max(.01,Number(st.duration||v.duration||0));
      const sn=$('ref_video_start_num'),en=$('ref_video_end_num'),sr=$('ref_video_start_range'),er=$('ref_video_end_range');
      let start=Number(changed==='start_range'?sr.value:sn.value);let end=Number(changed==='end_range'?er.value:en.value);
      if(!Number.isFinite(start))start=0;if(!Number.isFinite(end))end=d;start=Math.max(0,Math.min(d,start));end=Math.max(0,Math.min(d,end));
      if(start>end){if(changed.startsWith('start'))end=start;else start=end}
      st.start=start;st.end=end;
      for(const x of [sr,er,sn,en])x.max=String(d);
      sr.value=start.toFixed(2);er.value=end.toFixed(2);
      // Formatting on every keystroke moves the caret and breaks decimal entry.
      if(!typing){sn.value=start.toFixed(2);en.value=end.toFixed(2)}
      const selected=Math.max(0,end-start),valid=validRefVideoLength(selected);
      $('ref_video_editor_range').textContent=`${start.toFixed(2)}–${end.toFixed(2)} s of ${d.toFixed(2)} s`;
      $('ref_video_editor_length').innerHTML=`<b>${selected.toFixed(2)} s</b> selected`;
      $('ref_video_editor_length').style.color=valid?'':'#ff8181';
      const size=refVideoOutputSize(v);
      const following=$('ref_follow').checked;
      $('ref_video_match').disabled=!size||following;
      if(following)$('ref_video_match').checked=idx===1;
      $('ref_video_match_label').textContent=following&&idx!==1?'Output follows Video 1':
        !size?'Match unavailable with a fixed canvas':
        valid?`Match output · ${size.width}×${size.height} · ${selected.toFixed(2)} s · 1×`:
        'Match output duration and aspect ratio at 1×';
      if(changed.startsWith('start'))try{v.currentTime=start}catch(e){};if(changed.startsWith('end'))try{v.currentTime=end}catch(e){}
    }
    function openRefVideoEditor(index){
      const input=$('ref_video_'+index),preview=$('ref_video_preview_'+index);if(!input.files[0]||!preview.src)return;REF_VIDEO_MODAL_INDEX=index;
      $('ref_video_match').checked=false;
      $('ref_video_tag').textContent=`<Video ${index}>`;
      const st=REF_VIDEO_EDIT_STATE[index];REF_VIDEO_MODAL_DRAFT={start:Number(st.start||0),end:Number.isFinite(st.end)?Number(st.end):null,duration:Number(st.duration||0)};$('ref_video_modal_title').textContent=`Reference Video ${index} · trim + frame assignment`;
      const v=$('ref_video_editor');v.src=preview.src;v.onloadedmetadata=()=>{const d=REF_VIDEO_MODAL_DRAFT;d.duration=Number(v.duration||d.duration||0);if(!Number.isFinite(d.end)||d.end<=0||d.end>d.duration)d.end=d.duration;$('ref_video_start_num').value=String(d.start||0);$('ref_video_end_num').value=String(d.end||d.duration);syncRefVideoEditor();try{v.currentTime=d.start||0}catch(e){}};
      $('ref_video_assign_slot').value=String(firstEmptyRefImageSlot());$('ref_video_modal').classList.add('show');try{v.load()}catch(e){}
    }
    function closeRefVideoEditor(){
      $('ref_video_modal').classList.remove('show');const v=$('ref_video_editor');try{v.pause()}catch(e){}v.removeAttribute('src');try{v.load()}catch(e){}REF_VIDEO_MODAL_INDEX=0;REF_VIDEO_MODAL_DRAFT=null;
    }
    $('ref_video_modal_close').onclick=closeRefVideoEditor;$('ref_video_modal_cancel').onclick=closeRefVideoEditor;$('ref_video_modal').addEventListener('click',e=>{if(e.target===$('ref_video_modal'))closeRefVideoEditor()});
    for(const edge of ['start','end']){
      const field=$('ref_video_'+edge+'_num');
      field.addEventListener('input',()=>syncRefVideoEditor(edge+'_num',true));
      field.addEventListener('change',()=>syncRefVideoEditor(edge+'_num'));
      $('ref_video_'+edge+'_range').addEventListener('input',()=>syncRefVideoEditor(edge+'_range'));
    }
    $('ref_video_mark_in').onclick=()=>{const v=$('ref_video_editor');$('ref_video_start_num').value=Number(v.currentTime||0).toFixed(2);syncRefVideoEditor('start_num')};
    $('ref_video_mark_out').onclick=()=>{const v=$('ref_video_editor');$('ref_video_end_num').value=Number(v.currentTime||0).toFixed(2);syncRefVideoEditor('end_num')};
    $('ref_video_full_clip').onclick=()=>{const st=REF_VIDEO_MODAL_DRAFT;if(!st)return;$('ref_video_start_num').value='0';$('ref_video_end_num').value=String(st.duration||0);syncRefVideoEditor('end_num')};
    $('ref_video_modal_apply').onclick=async()=>{
      const idx=REF_VIDEO_MODAL_INDEX,draft=REF_VIDEO_MODAL_DRAFT;
      if(!idx||!draft)return;
      syncRefVideoEditor();
      const selected=draft.end-draft.start;
      if(!validRefVideoLength(selected)){
        await uiAlert(`Select between 2 and 15 seconds. Current selection is ${selected.toFixed(2)} s.`,'Reference video trim');
        return;
      }
      const size=$('ref_video_match').checked && refVideoOutputSize($('ref_video_editor'));
      if(size)matchRefVideoOutput(size,selected);
      REF_VIDEO_EDIT_STATE[idx]={start:draft.start,end:draft.end,duration:draft.duration};
      syncRefVideoTrimLabel(idx);
      closeRefVideoEditor();
      say(`reference video ${idx} trim · ${draft.start.toFixed(2)}–${draft.end.toFixed(2)} s`+
        (size?` · output ${size.width}×${size.height} · ${selected.toFixed(2)} s`:''));
    };
    $('ref_video_assign_frame').onclick=async()=>{
      const idx=REF_VIDEO_MODAL_INDEX,v=$('ref_video_editor'),slot=Math.max(1,Math.min(9,Number($('ref_video_assign_slot').value||1)));if(!idx||!v.videoWidth||!v.videoHeight)return;
      for(let i=1;i<slot;i++){if(!$('ref_image_'+i).files[0]){await uiAlert(`Picture ${slot} would create a gap. Fill Picture ${i} first, or assign this frame to the first empty slot.`,'Reference image slots');return}}
      if($('ref_image_'+slot).files[0]){const ok=await uiConfirm(`Picture ${slot} already has an image. Replace it with the current frame from Reference Video ${idx}?`,{title:'Replace reference image',confirmLabel:'Replace'});if(!ok)return}
      const canvas=document.createElement('canvas');canvas.width=v.videoWidth;canvas.height=v.videoHeight;canvas.getContext('2d').drawImage(v,0,0,canvas.width,canvas.height);
      const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));if(!blob){await uiAlert('Could not capture this video frame.','Frame capture');return}
      const file=new File([blob],`ref_video_${idx}_${Number(v.currentTime||0).toFixed(2)}s.png`,{type:'image/png'}),dt=new DataTransfer();dt.items.add(file);$('ref_image_'+slot).files=dt.files;$('ref_image_'+slot).dispatchEvent(new Event('change',{bubbles:true}));say(`Reference Video ${idx} frame ${Number(v.currentTime||0).toFixed(2)}s → Picture ${slot}`);
    };
    document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('ref_video_modal').classList.contains('show')){e.preventDefault();closeRefVideoEditor()}});
    for(let i=1;i<=9;i++)bindRefImageSlot(i);
    for(let i=1;i<=3;i++){bindRefVideoInput(i);bindNamedFileInput('ref_audio',i,'No audio selected')}
    window.addEventListener('beforeunload',()=>{for(let i=1;i<=3;i++){const v=$('ref_video_preview_'+i);if(v)releaseRefVideoURL(v)}});
    function clearFirstPreview(){clearImageSlot('first',{keepContinuation:true})}
    function stageButtonActive(on){$('use_stage_last').value=on?'1':'0'}
    async function refreshStageState(quiet=false){
      try{const s=await (await fetch('/api/stage_state')).json();window.STAGE_STATE=s||{ok:false};return s}catch(e){if(!quiet)console.warn(e);return null}
    }

    let firstMeta=true;
    function loadMeta(){
      const prevSampler=$('sampler_name').value,prevScheduler=$('scheduler').value,prevUnet=$('unet').value;
      return fetch('/api/meta',{cache:'no-store'}).then(async r=>{const m=await _readJsonResponse(r,'Studio metadata');if(!r.ok||m.error)throw new Error(m.error||`Studio metadata failed (HTTP ${r.status}).`);return m}).then(m=>{
        window.H3META=m;
        window.ADULT_ENABLED=!!m.adult_enabled;
        renderStorageState(m);
        syncAdultModeButton(m);
        if(firstMeta)ACTIVE_MODEL_PROFILE='stock_quality';

        $('sampler_name').innerHTML=(m.samplers||[]).map(s=>`<option>${esc(s)}</option>`).join('');
        $('scheduler').innerHTML=(m.schedulers||[]).map(s=>`<option>${esc(s)}</option>`).join('');
        if((m.samplers||[]).includes(prevSampler))$('sampler_name').value=prevSampler;
        else if((m.samplers||[]).includes(m.stock_quality_sampler||'res_multistep'))$('sampler_name').value=m.stock_quality_sampler||'res_multistep';
        if((m.schedulers||[]).includes(prevScheduler))$('scheduler').value=prevScheduler;
        else if((m.schedulers||[]).includes(m.stock_quality_scheduler||'simple'))$('scheduler').value=m.stock_quality_scheduler||'simple';

        syncModelProfileOptions(m);

        $('unet').innerHTML=(m.unets||[]).map(s=>`<option value="${esc(s)}">${esc(s)}</option>`).join('');
        if(prevUnet&&(m.unets||[]).includes(prevUnet))$('unet').value=prevUnet;
        else if(m.unet_default&&(m.unets||[]).includes(m.unet_default))$('unet').value=m.unet_default;

        renderNamedLoraRows(m);

        if(firstMeta){
          // Startup defaults to the built-in model with creative LoRAs off.
          $('length_mode').value='seconds';
          ACTIVE_MODEL_PROFILE='stock_quality';
          $('model_profile_select').value='stock_quality';
          $('duration').value=m.lowvram_t4?5.17:7;
          $('frames').value=m.lowvram_t4?124:175;
          if(m.lowvram_t4){
            $('width').value=640;$('height').value=480;$('short_edge').value=480;
          }
          LORA_CARD_STATE.clear();
          _setStrengthForKind('motion8',0,m);
          $('playback_speed').value=1.0;$('denoise').value=1.0;
          if(m.lowvram_t4){
            // T4 stays on its lean Q4 profile; the BF16 Lightning LoRA is intentionally unavailable there.
            ACTIVE_PERF_PRESET='fast';
            _setStrengthForKind('lightning',0,m);
            $('steps').value=8;
            if((m.samplers||[]).includes('euler'))$('sampler_name').value='euler';
            if((m.schedulers||[]).includes('simple'))$('scheduler').value='simple';
            $('shift_video').value=12;
            $('shift_audio').value=3;
            say('ready · T4 LOW-VRAM · FAST dense fallback');
          }else{
            // Default setting requested: use the matching Lightning/Turbo LoRA.
            ACTIVE_PERF_PRESET='fast';
            _setStrengthForKind('lightning',m.lightning_strength_default||1.0,m);
            $('steps').value=4;
            if((m.samplers||[]).includes('euler'))$('sampler_name').value='euler';
            if((m.schedulers||[]).includes('simple'))$('scheduler').value='simple';
            $('shift_video').value=currentModelMode()==='ref2va'?12:6;
            $('shift_audio').value=3;
            say('ready · FAST · 4-step Lightning · dense');
          }
          $('sparse_percent').value=0;$('sparse_slider').value=0;updateSparseUI('number');
          updateDur();
          firstMeta=false;
        }

        $('tab_ref2va').disabled=!m.ref2va_available;
        if(!m.ref2va_available && currentModelMode()==='ref2va'){
          localStorage.setItem(MODEL_MODE_STORE_KEY,'fl2va');$('input_mode').value='fl2va';
        }
        syncModelModeUI();
        syncModelProfileUI();
        syncUnifiedLoraCompatibility();

        const arch=$('arch_label');
        if(arch)arch.textContent=(m.gpu_arch_label||m.gpu_profile||'AUTO GPU').toUpperCase();
        return m;
      });
    }
    async function initializeStudio(){
      // Respect the user's prior UI storage choice. Drive mounting is now initiated
      // from the Studio itself, never from a blocking notebook input() prompt.
      const wantedStorage=localStorage.getItem(OUTPUT_STORAGE_STORE_KEY);
      if(wantedStorage==='drive'){
        try{await setOutputStorage('drive',{quiet:true,remember:false})}
        catch(e){console.warn('Saved Google Drive output preference could not be restored:',e);localStorage.setItem(OUTPUT_STORAGE_STORE_KEY,'local')}
      }

      try{
        const persisted=await loadDriveStudioConfig();
        if(persisted.exists&&persisted.config){
          const savedMode=persisted.config.input_mode==='ref2va'?'ref2va':'fl2va';
          $('input_mode').value=savedMode;
          localStorage.setItem(MODEL_MODE_STORE_KEY,savedMode);
        }
      }catch(e){
        DRIVE_CONFIG_STATUS={drive_connected:false,exists:false,config:null,error:String(e)};
        console.warn('Drive Studio config unavailable:',e);
      }

      syncModelModeUI();
      const m=await loadMeta();
      if(DRIVE_CONFIG_STATUS.exists&&DRIVE_CONFIG_STATUS.config){
        await restoreStudioConfig(DRIVE_CONFIG_STATUS.config,m);
      }else if(DRIVE_CONFIG_STATUS.drive_connected){
        say('ready · Drive connected · default config · first generation will save preferences');
      }
      renderStorageState(window.H3META||m);
    }
    initializeStudio().catch(e=>{console.error(e);fail(String(e&&e.message?e.message:e))});
    $('storage_local').onchange=async()=>{if(!$('storage_local').checked)return;try{await setOutputStorage('local')}catch(e){renderStorageState(window.H3META||{});await uiAlert(String(e&&e.message?e.message:e),'Output storage')}};
    $('storage_drive').onchange=async()=>{if(!$('storage_drive').checked)return;try{await setOutputStorage('drive')}catch(e){renderStorageState(window.H3META||{});await uiAlert(String(e&&e.message?e.message:e),'Google Drive storage')}};
    refreshStageState(true);
    refreshTimeline(true);
    $('project_menu_btn').onclick=()=>{$('project_popover').classList.toggle('show')};
    $('project_pop_close').onclick=()=>{$('project_popover').classList.remove('show')};
    document.addEventListener('click',e=>{const p=$('project_popover');if(!p.classList.contains('show'))return;if(e.target.closest('#project_popover')||e.target.closest('#project_menu_btn'))return;p.classList.remove('show')});
    $('refresh').onclick=e=>{e.preventDefault();loadMeta().then(m=>
      say(`${Math.max(0,(m.loras||[]).length-1)} visible LoRA(s) found`))};

    function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
    function previewTimelineFile(file){
      if(!file)return;
      $('vwrap').innerHTML=`<video controls autoplay src="/out/${encodeURIComponent(file)}?t=${Date.now()}"></video>`;
      syncStageClear();
    }
    async function deleteTimelineClip(segmentId){
      if(!(await uiConfirm('Remove this clip from the active timeline? The render will remain available in History.',{title:'Remove clip',confirmLabel:'Remove',danger:true})))return;
      const r=await(await fetch('/api/timeline/segment/'+encodeURIComponent(segmentId),{method:'DELETE'})).json();
      if(r.error){fail(r.error);return}await refreshTimeline(true);say('clip removed and sequence restitched');
    }
    async function sendTimelineOrder(){
      const order=[...document.querySelectorAll('#timeline .tclip')].map(el=>el.dataset.segment);
      const r=await(await fetch('/api/timeline/reorder',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({order})})).json();
      if(r.error){fail(r.error);return}await refreshTimeline(true);say('timeline reordered + restitched');
    }
    const timelineDropInflight=new Set();
    async function addHistoryToTimeline(historyId,index=null,dragId=null){
      const key=dragId||`${historyId}:${index===null?'end':index}`;
      if(timelineDropInflight.has(key))return;
      timelineDropInflight.add(key);
      try{
        const r=await(await fetch('/api/timeline/add_history',{
          method:'POST',
          headers:{'Content-Type':'application/json'},
          body:JSON.stringify({history_id:historyId,index,drag_id:dragId})
        })).json();
        if(r.error){fail(r.error);return}
        if(!r.duplicate_suppressed){
          await refreshTimeline(true);
          say('1 history clip added to active timeline');
        }
      }finally{
        timelineDropInflight.delete(key);
      }
    }
    function wireTimelineDnD(){
      const tl=$('timeline');
      let dragging=null;

      // Clip-level listeners live on freshly-rendered nodes, so these do not accumulate.
      [...tl.querySelectorAll('.tclip')].forEach(el=>{
        el.draggable=true;
        el.addEventListener('dragstart',e=>{
          dragging=el;
          el.classList.add('dragging');
          e.dataTransfer.effectAllowed='move';
          e.dataTransfer.setData('application/x-h3-segment',el.dataset.segment);
        });
        el.addEventListener('dragend',()=>{
          el.classList.remove('dragging');
          dragging=null;
          [...tl.querySelectorAll('.tclip')].forEach(x=>x.classList.remove('drop-before','drop-after'));
        });
        el.addEventListener('dragover',e=>{
          e.preventDefault();
          e.stopPropagation();
          timelineAutoScrollFromPointer(e.clientX);
          const r=el.getBoundingClientRect();
          el.classList.toggle('drop-before',e.clientX<r.left+r.width/2);
          el.classList.toggle('drop-after',e.clientX>=r.left+r.width/2);
        });
        el.addEventListener('dragleave',()=>el.classList.remove('drop-before','drop-after'));
        el.addEventListener('drop',async e=>{
          e.preventDefault();
          e.stopPropagation();
          const r=el.getBoundingClientRect();
          const before=e.clientX<r.left+r.width/2;
          const hid=e.dataTransfer.getData('application/x-h3-history');
          const dragId=e.dataTransfer.getData('application/x-h3-drag-id')||null;
          if(hid){
            const clips=[...tl.querySelectorAll('.tclip')];
            const idx=Math.max(0,clips.indexOf(el)+(before?0:1));
            await addHistoryToTimeline(hid,idx,dragId);
            return;
          }
          if(dragging&&dragging!==el){
            el.parentNode.insertBefore(dragging,before?el:el.nextSibling);
            await sendTimelineOrder();
          }
        });
      });

      // IMPORTANT: these are property handlers, not addEventListener().
      // refreshTimeline() calls wireTimelineDnD repeatedly, and addEventListener()
      // used to stack duplicate drop callbacks on the persistent timeline node.
      tl.ondragover=e=>{
        timelineAutoScrollFromPointer(e.clientX);
        if(e.dataTransfer && [...e.dataTransfer.types].includes('application/x-h3-history')){
          e.preventDefault();
          tl.classList.add('drop-target');
        }
      };
      tl.ondragleave=e=>{
        if(!tl.contains(e.relatedTarget))tl.classList.remove('drop-target');
      };
      tl.ondrop=async e=>{
        tl.classList.remove('drop-target');
        const hid=e.dataTransfer?.getData('application/x-h3-history');
        if(!hid)return;
        e.preventDefault();
        if(e.target.closest('.tclip'))return;
        const dragId=e.dataTransfer.getData('application/x-h3-drag-id')||null;
        await addHistoryToTimeline(hid,null,dragId);
      };
    }
    $('sequence_select').addEventListener('change',async e=>{
      if(!e.target.value)return;
      const r=await(await fetch('/api/timeline/select_sequence',{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({sequence_id:e.target.value})
      })).json();
      if(r.error){fail(r.error);return}
      refreshTimeline(true);
      say('active sequence changed');
    });

    let CLIP_TRIM_SEGMENT=null;
    function clipTrimFrameTime(seg,frameOneBased){
      const total=Math.max(1,Number(seg?.source_frames||seg?.frames||1));
      const dur=Math.max(.001,Number(seg?.source_duration||seg?.duration||0));
      return Math.max(0,Math.min(dur,(Number(frameOneBased)-1)*(dur/total)));
    }
    function syncClipTrimEditor(changed=''){
      const seg=CLIP_TRIM_SEGMENT;if(!seg)return;
      const total=Math.max(1,Math.round(Number(seg.source_frames||seg.frames||1)));
      const sn=$('clip_trim_start_num'),en=$('clip_trim_end_num'),sr=$('clip_trim_start'),er=$('clip_trim_end');
      let start=Math.round(Number((changed==='start_range'?sr.value:sn.value)||1));
      let end=Math.round(Number((changed==='end_range'?er.value:en.value)||total));
      start=Math.max(1,Math.min(total,start));end=Math.max(1,Math.min(total,end));
      if(start>end){if(changed.startsWith('start'))end=start;else start=end}
      sn.value=sr.value=String(start);en.value=er.value=String(end);
      sr.max=er.max=sn.max=en.max=String(total);
      const selected=end-start+1;
      const sourceDur=Math.max(.001,Number(seg.source_duration||seg.duration||0));
      const seconds=sourceDur*(selected/total);
      $('clip_trim_range').textContent=`Frames ${start}–${end} of ${total}`;
      $('clip_trim_length').innerHTML=`<b>${seconds.toFixed(2)} s</b> selected · ${sourceDur.toFixed(2)} s source`;
      const v=$('clip_trim_video');
      if(changed.startsWith('start')){try{v.currentTime=clipTrimFrameTime(seg,start)}catch(e){}}
      if(changed.startsWith('end')){try{v.currentTime=Math.min(sourceDur,clipTrimFrameTime(seg,end)+sourceDur/total)}catch(e){}}
    }
    function openClipTrim(segmentId){
      const seg=((window.H3TIMELINE||{}).segments||[]).find(x=>String(x.segment_id||x.job)===String(segmentId));
      if(!seg)return;
      CLIP_TRIM_SEGMENT=seg;
      const total=Math.max(1,Math.round(Number(seg.source_frames||seg.frames||1)));
      const start=Math.max(1,Math.min(total,Number(seg.trim_start_frame??0)+1));
      const end=Math.max(start,Math.min(total,Number(seg.trim_end_frame??(total-1))+1));
      for(const id of ['clip_trim_start','clip_trim_end']){$(id).min='1';$(id).max=String(total)}
      for(const id of ['clip_trim_start_num','clip_trim_end_num']){$(id).min='1';$(id).max=String(total)}
      $('clip_trim_start').value=$('clip_trim_start_num').value=String(start);
      $('clip_trim_end').value=$('clip_trim_end_num').value=String(end);
      const v=$('clip_trim_video');v.src='/out/'+encodeURIComponent(seg.file);v.currentTime=clipTrimFrameTime(seg,start);
      syncClipTrimEditor();
      $('clip_trim_modal').classList.add('show');
      setTimeout(()=>$('clip_trim_start_num').focus(),0);
      mlTrack('notebook_h3_timeline_trim_opened',{action:'open',target:String(segmentId),meta:{source_frames:total,start_frame:start,end_frame:end}});
    }
    function closeClipTrim(){
      $('clip_trim_modal').classList.remove('show');
      const v=$('clip_trim_video');try{v.pause()}catch(e){}v.removeAttribute('src');v.load();CLIP_TRIM_SEGMENT=null;
    }
    $('clip_trim_close').onclick=closeClipTrim;$('clip_trim_cancel').onclick=closeClipTrim;
    $('clip_trim_modal').addEventListener('click',e=>{if(e.target===$('clip_trim_modal'))closeClipTrim()});
    document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('clip_trim_modal').classList.contains('show')){e.preventDefault();closeClipTrim()}});
    $('clip_trim_start').addEventListener('input',()=>syncClipTrimEditor('start_range'));
    $('clip_trim_end').addEventListener('input',()=>syncClipTrimEditor('end_range'));
    $('clip_trim_start_num').addEventListener('input',()=>syncClipTrimEditor('start_num'));
    $('clip_trim_end_num').addEventListener('input',()=>syncClipTrimEditor('end_num'));
    $('clip_trim_reset').onclick=()=>{if(!CLIP_TRIM_SEGMENT)return;const total=Math.max(1,Number(CLIP_TRIM_SEGMENT.source_frames||CLIP_TRIM_SEGMENT.frames||1));$('clip_trim_start_num').value='1';$('clip_trim_end_num').value=String(total);syncClipTrimEditor('end_num')};
    $('clip_trim_apply').onclick=async()=>{
      const seg=CLIP_TRIM_SEGMENT;if(!seg)return;
      syncClipTrimEditor();
      const start=Math.max(1,Math.round(Number($('clip_trim_start_num').value||1)));
      const end=Math.max(start,Math.round(Number($('clip_trim_end_num').value||start)));
      const b=$('clip_trim_apply');b.disabled=true;const old=b.textContent;b.textContent='APPLYING…';
      try{
        const r=await(await fetch('/api/timeline/trim/'+encodeURIComponent(seg.segment_id||seg.job),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({start_frame:start-1,end_frame:end-1})})).json();
        if(r.error){await uiAlert(r.error,'Trim clip');return}
        mlTrack('notebook_h3_timeline_trim_applied',{action:'apply',target:String(seg.segment_id||seg.job),meta:{start_frame:start,end_frame:end,selected_frames:end-start+1},immediate:true});
        closeClipTrim();await refreshTimeline(true);say(`clip trimmed · frames ${start}–${end}`);
      }catch(e){await uiAlert(String(e?.message||e),'Trim clip')}
      finally{b.disabled=false;b.textContent=old}
    };

    async function refreshTimeline(quiet=false){
      let t;
      try{t=await (await fetch('/api/timeline')).json()}catch(e){if(!quiet)console.warn(e);return null}
      window.H3TIMELINE=t;
      const segs=t.segments||[];const seqs=t.sequences||[];const active=t.active_sequence||{};
      if(document.activeElement!==$('project_name')) $('project_name').value=t.project_name||'Current Project';
      updateContinuityAvailability(); $('timeline_retry').disabled=!segs.length;
      $('timeline_compile').disabled=!segs.length;
      $('timeline_seamless').disabled=!segs.length||!segs.every(s=>s.latent_available);
      $('timeline_clear').disabled=!segs.length;
      const dl=$('project_download');if(t.project_file){dl.classList.remove('disabled');dl.dataset.href='/out/timeline_projects/'+encodeURIComponent(t.project_file)}else{dl.classList.add('disabled');delete dl.dataset.href}
      const ps=$('project_select'),saved=t.saved_projects||[];ps.innerHTML=saved.length?saved.map(p=>`<option value="${esc(p.project_file)}" ${p.project_file===t.project_file?'selected':''}>${esc(p.project_name||p.project_file)} · ${p.clip_count||0} clip(s) · ${(Number(p.total_duration)||0).toFixed(2)}s</option>`).join(''):'<option value="">No saved timelines yet</option>';
      $('timeline_project_hint').textContent=`${t.project_name||'Current Project'} · ${seqs.length} sequence${seqs.length===1?'':'s'} · ${Number(t.project_clip_count||0)} clips · autosaved`;
      $('timeline_foot').textContent=`Active: ${(active.name||'Sequence')} · ${segs.length} clip${segs.length===1?'':'s'} · ${(Number(t.total_duration)||0).toFixed(2)} s`+(t.master_file?` · master ${t.master_file}`:'');
      $('timeline_context').textContent=`${active.name||'Sequence'} · ${segs.length} clip${segs.length===1?'':'s'} · ${(Number(t.total_duration)||0).toFixed(2)} s`;
      const seqSelect=$('sequence_select');
      if(seqs.length>1){
        seqSelect.innerHTML=seqs.map((s,i)=>`<option value="${esc(s.id)}" ${s.active?'selected':''}>${i+1}. ${esc(s.name||'Sequence')}</option>`).join('');
        seqSelect.classList.add('show');
      }else{
        seqSelect.innerHTML='';
        seqSelect.classList.remove('show');
      }
      if(!segs.length){$('timeline').innerHTML='<div class=timelineempty>Drop a History clip here or generate the first clip.</div>';wireTimelineDnD();return t}
      $('timeline').innerHTML=segs.map((s,i)=>{const thumb=s.last_frame_file?`<img src="/out/${encodeURIComponent(s.last_frame_file)}?t=${t.updated||0}">`:'';const p=esc((s.prompt||'').slice(0,58));const trim=s.trimmed?`<span class=ttrimmark> · FRAMES ${Number(s.trim_start_frame||0)+1}–${Number(s.trim_end_frame??((s.source_frames||1)-1))+1}/${Number(s.source_frames||s.frames||1)}</span>`:'';return `<div class="tclip ${s.trimmed?'trimmed':''}" data-segment="${esc(s.segment_id||s.job)}" data-file="${esc(s.timeline_file||s.file)}" title="Drag to move · click to preview · use ✂ to set in/out frames"><span class=dragbadge>⠿ ${i+1}</span><div class=ttools><button class=recallprompt data-prompt="${esc(s.prompt||'')}" title="Restore full prompt">P</button><button class=ttrim data-segment="${esc(s.segment_id||s.job)}" title="Set start and end frames">✂</button><button class=tdelete data-segment="${esc(s.segment_id||s.job)}" title="Delete clip">⌫</button></div><div class=tthumb>${thumb}</div><div class=tinfo><b>${s.continued?'LAST-FRAME CONTINUITY':'SHOT'}</b> · ${Number(s.duration||0).toFixed(2)}s${trim}<br>${s.width||'?'}×${s.height||'?'} · seed ${s.seed??'?'}<br>${p||'—'}</div></div>`}).join('');
      [...document.querySelectorAll('.tclip')].forEach(el=>el.addEventListener('click',e=>{if(!e.target.closest('button'))previewTimelineFile(el.dataset.file)}));
      [...document.querySelectorAll('.tclip .recallprompt')].forEach(b=>b.onclick=e=>{e.stopPropagation();restoreClipPrompt(b.dataset.prompt||'')});
      [...document.querySelectorAll('.ttrim')].forEach(b=>b.onclick=e=>{e.stopPropagation();openClipTrim(b.dataset.segment)});
      [...document.querySelectorAll('.tdelete')].forEach(b=>b.onclick=e=>{e.stopPropagation();deleteTimelineClip(b.dataset.segment)});
      applyTimelineZoom(TIMELINE_CLIP_WIDTH,{remember:false,preserveCenter:false});
      wireTimelineDnD();return t
    }

    function restoreClipPrompt(prompt){
      $('prompt').value=prompt||'';
      $('prompt').dispatchEvent(new Event('input',{bubbles:true}));
      $('prompt').focus();
      $('prompt').scrollIntoView({behavior:'smooth',block:'center'});
      say('clip prompt restored to editor');
    }

    async function refreshHistory(){
      try{const d=await(await fetch('/api/history',{cache:'no-store'})).json();const rows=d.items||[];$('history_count').textContent=rows.length; $('history_launch_count').textContent=rows.length?rows.length:'';
        if(!rows.length){$('history_body').innerHTML='<div class=floatempty>No completed generations yet.</div>';return}
        $('history_body').innerHTML=rows.map(h=>{const thumb=h.last_frame_file?`<img src="/out/${encodeURIComponent(h.last_frame_file)}?t=${h.created||0}">`:'';return `<article class=historyitem draggable=true data-history="${esc(h.history_id)}" data-file="${esc(h.file)}"><div class=histthumb>${thumb}</div><div class=histmain><div class=histstatus>✅ Done</div><div class=histsub>${Number(h.duration||0).toFixed(2)}s · ${h.width||'?'}×${h.height||'?'} · seed ${h.seed??'?'}</div><div class=addhist>drag to timeline · double-click to preview</div></div><button class=recallprompt data-prompt="${esc(h.prompt||'')}" title="Restore this clip's full prompt">PROMPT</button><button class=trash data-history="${esc(h.history_id)}" title="Remove from history">⌫</button></article>`}).join('');
        [...document.querySelectorAll('.historyitem')].forEach(el=>{
          el.addEventListener('dragstart',e=>{
            const dragId=(crypto&&crypto.randomUUID)?crypto.randomUUID():`${Date.now()}-${Math.random()}`;
            e.dataTransfer.effectAllowed='copy';
            e.dataTransfer.setData('application/x-h3-history',el.dataset.history);
            e.dataTransfer.setData('application/x-h3-drag-id',dragId);
          });
          el.addEventListener('dblclick',()=>previewTimelineFile(el.dataset.file));
        });
        [...document.querySelectorAll('.historyitem .recallprompt')].forEach(b=>b.onclick=e=>{e.stopPropagation();restoreClipPrompt(b.dataset.prompt||'')});
        [...document.querySelectorAll('.historyitem .trash')].forEach(b=>b.onclick=async e=>{e.stopPropagation();await fetch('/api/history/'+encodeURIComponent(b.dataset.history),{method:'DELETE'});refreshHistory()});
      }catch(e){}
    }
    async function refreshQueue(){
      try{
        const d=await(await fetch('/api/queue',{cache:'no-store'})).json();
        const rows=d.items||[];
        activeQueueJob=d.active||null;
        $('queue_count').textContent=rows.length?`${d.active?'1':'0'}/${rows.length}`:'0';
        $('queue_launch_count').textContent=rows.length?`(${rows.length})`:'';

        const active=rows.find(q=>q.status==='running');
        if(active){
          const stage=active.cancel_requested?'stopping…':(active.stage_label||active.stage||'running');
          const step=(active.stage==='sampling'&&Number(active.sample_steps||0)>0)
            ? ` · step ${Number(active.sample_step||0)}/${Number(active.sample_steps||0)}`
            : '';
          const eta=(active.stage==='sampling'&&active.sample_eta!=null)
            ? ` · ETA ~${Number(active.sample_eta)}s`
            : '';
          const gpu=active.gpu_busy
            ? ` · GPU ${Number(active.gpu_util||0).toFixed(0)}%`
            : '';
          const waiting=Number(d.queued||0)>0?` · ${Number(d.queued)} waiting`:'';
          dot(active.possible_stall?'err':'live');
          say(`${stage}${step} · stage ${Number(active.stage_elapsed||0)}s · total ${Number(active.elapsed||0)}s${eta}${gpu}${waiting}`);
          $('pb').style.width=Math.max(0,Math.min(100,Number(active.pipeline_pct||0)))+'%';
        }else if(Number(d.queued||0)>0){
          if(d.worker_alive===false){
            dot('err');
            say(`QUEUE WORKER STOPPED · ${Number(d.queued)} waiting`);
          }else{
            dot('live');
            say(`queue starting · ${Number(d.queued)} waiting`);
          }
          $('pb').style.width='0%';
        }

        if(!rows.length){
          $('queue_body').innerHTML='<div class=floatempty>Queue is empty. Generate repeatedly to stack jobs.</div>';
          return
        }

        $('queue_body').innerHTML=rows.map((q,i)=>{
          const thumb=q.thumb_file?`<img src="/out/${encodeURIComponent(q.thumb_file)}">`:'';
          const pct=Math.max(0,Math.min(100,Number(q.pipeline_pct||0)));
          const stage=q.status==='running'?(q.cancel_requested?'stopping…':(q.stage_label||q.stage||'running')):'queued';

          let health='';
          if(q.status==='running'){
            health=q.possible_stall
              ? '<span class=queuehealth warn>CHECK</span>'
              : q.gpu_busy
                ? `<span class=queuehealth busy>GPU ${Number(q.gpu_util||0).toFixed(0)}%</span>`
                : '<span class=queuehealth>ACTIVE</span>';
          }

          let detail='';
          if(q.status==='running'){
            const sample=(q.stage==='sampling'&&Number(q.sample_steps||0)>0)
              ? ` · step ${Number(q.sample_step||0)}/${Number(q.sample_steps||0)}`
              : '';
            const eta=(q.stage==='sampling'&&q.sample_eta!=null)
              ? ` · ETA ~${Number(q.sample_eta)}s`
              : '';
            detail=`<b>${esc(stage)}</b>${sample} · stage ${Number(q.stage_elapsed||0)}s · total ${Number(q.elapsed||0)}s${eta}`;
          }else{
            detail='waiting for active GPU job';
          }

          const action=q.status==='queued'
            ? `<button class=cancel data-job="${q.id}" title="Cancel this queued generation">CANCEL</button>`
            : `<button class=stoprun data-job="${q.id}" ${q.cancel_requested?'disabled':''} title="Stop at the next safe sampler/stage boundary">${q.cancel_requested?'STOPPING…':'STOP'}</button>`;

          return `<article class=queueitem><div class=qthumb>${thumb}</div><div class=qmain><div class=qstatus>${q.status==='running'?'⚙ Running':'⌛ Queued'} <span class=queuebadge>${i+1}/${rows.length}</span> ${health}</div><div class=qsub>${detail}<br>${esc((q.prompt||'').slice(0,64))||'generation'} · output ${Number(q.duration||0).toFixed(1)}s</div><div class=queueprogress title="${pct.toFixed(0)}% overall pipeline"><i style="width:${pct}%"></i></div></div>${action}</article>`;
        }).join('');

        [...document.querySelectorAll('.queueitem .cancel,.queueitem .stoprun')].forEach(b=>b.onclick=async()=>{
          b.disabled=true;
          b.textContent=b.classList.contains('stoprun')?'STOPPING…':'CANCELLING…';
          const r=await(await fetch('/api/queue/'+encodeURIComponent(b.dataset.job),{method:'DELETE'})).json();
          if(r.error)await uiAlert(r.error,'Queue');
          else say(r.running?'stop requested for running generation':'queued generation cancelled');
          refreshQueue();
        });
      }catch(e){}
    }

    $('queue_clear').onclick=async()=>{await fetch('/api/queue/clear',{method:'POST'});refreshQueue();say('all waiting jobs cancelled · running job left alone')};
    setInterval(refreshQueue,900);setInterval(refreshHistory,1800);refreshQueue();refreshHistory();

    async function applyPerformancePreset(kind){
      const m=window.H3META||{};
      const profile=ACTIVE_MODEL_PROFILE;
      const mode=currentModelMode();
      const accelerated=(kind==='fast'||kind==='ultra');
      const medium=(kind==='medium');

      if((accelerated||medium) && m.motion8_file && Math.abs(_strengthForKind('motion8',m))>1e-6){
        await uiAlert('FAST / ULTRA / MEDIUM use an acceleration LoRA, while Motion Enhancer is an alternative acceleration LoRA. Turn Motion Enhancer OFF first.','Preset conflict');
        return;
      }

      $('denoise').value=1.0;
      $('playback_speed').value=1.0;

      const cm=customModelForProfile(profile,m);
      if(cm&&cm.local_name&&[...$('unet').options].some(x=>x.value===cm.local_name))$('unet').value=cm.local_name;
      else if(!cm){
        const target=mode==='ref2va'?m.stock_ref2va_unet:m.base_fl2va_unet;
        if(target&&[...$('unet').options].some(x=>x.value===target))$('unet').value=target;
      }

      if(medium){
        if(!m.medium8_available){ await uiAlert('MEDIUM 8-Step is unavailable on this runtime.','Medium unavailable'); return; }
        _setStrengthForKind('lightning',0,m);
        $('steps').value=m.medium8_steps||8;
        if([...$('sampler_name').options].some(x=>x.value==='euler'))$('sampler_name').value='euler';
        if([...$('scheduler').options].some(x=>x.value==='simple'))$('scheduler').value='simple';
        $('shift_video').value=mode==='ref2va'?(m.ref2va_medium8_shift_video??12):(m.medium8_shift_video??6);
        $('shift_audio').value=m.medium8_shift_audio??3;
        $('sparse_percent').value=0;$('sparse_slider').value=0;updateSparseUI('number');
      }else if(accelerated){
        const accelAvailable=mode==='ref2va'?m.ref2va_lightning_available:m.lightning_available;
        if(!accelAvailable){
          // Low-VRAM/T4 currently has no matching Lightning package. Keep FAST selected
          // but use the best available dense base recipe instead of silently breaking.
          _setStrengthForKind('lightning',0,m);
          $('steps').value=8;
          if([...$('sampler_name').options].some(x=>x.value==='euler'))$('sampler_name').value='euler';
          if([...$('scheduler').options].some(x=>x.value==='simple'))$('scheduler').value='simple';
          $('shift_video').value=12;$('shift_audio').value=3;
          $('sparse_percent').value=0;$('sparse_slider').value=0;updateSparseUI('number');
          if(kind==='ultra')await uiAlert('ULTRA FAST requires the 4-step Lightning LoRA, which is unavailable on this runtime. FAST dense fallback was applied instead.','Ultra Fast unavailable');
          kind='fast';
        }else{
          _setStrengthForKind('lightning',m.lightning_strength_default||1.0,m);
          $('steps').value=4;
          if([...$('sampler_name').options].some(x=>x.value==='euler'))$('sampler_name').value='euler';
          if([...$('scheduler').options].some(x=>x.value==='simple'))$('scheduler').value='simple';
          $('shift_video').value=mode==='ref2va'?12:6;
          $('shift_audio').value=3;
          const sparse=kind==='ultra'?5:0;
          $('sparse_percent').value=sparse;$('sparse_slider').value=sparse;updateSparseUI('number');
        }
      }else{
        _setStrengthForKind('lightning',0,m);
        $('steps').value=m.stock_quality_steps||20;
        if([...$('sampler_name').options].some(x=>x.value===(m.stock_quality_sampler||'res_multistep')))$('sampler_name').value=m.stock_quality_sampler||'res_multistep';
        if([...$('scheduler').options].some(x=>x.value===(m.stock_quality_scheduler||'simple')))$('scheduler').value=m.stock_quality_scheduler||'simple';
        $('shift_video').value=m.stock_quality_shift_video??12;$('shift_audio').value=m.stock_quality_shift_audio??3;
        $('sparse_percent').value=0;$('sparse_slider').value=0;updateSparseUI('number');
        if(mode==='ref2va')$('ref_image_size').value='max';
      }

      window.TAOMATE_PRESET_ACTIVE=false;
      window.MEDIUM8_PRESET_ACTIVE=(kind==='medium');
      ACTIVE_PERF_PRESET=kind;
      updateDur();syncPresetUI();renderNamedLoraRows(window.H3META||{});
      const r=presetRecipe(profile,mode,kind);
      say(`${r.short} · ${r.summary}`);
    }

    $('fastpreset').onclick=e=>{e.preventDefault();applyPerformancePreset('fast')};
    $('mediumpreset').onclick=e=>{e.preventDefault();applyPerformancePreset('medium')};
    $('ultrafastpreset').onclick=e=>{e.preventDefault();applyPerformancePreset('ultra')};
    $('qualitypreset').onclick=e=>{e.preventDefault();applyPerformancePreset('quality')};

    $('reset_loras').onclick=e=>{e.preventDefault();resetNamedLoras();say('LoRA rack reset')};



    function fail(m){dot('err');say('failed');$('err').style.display='block';
      $('err').textContent=m;$('go').disabled=false;$('pb').style.width='0';refreshTimeline(true)}

    async function submitGeneration(){
      const conflict=accelerationConflict();
      if(conflict){
        mlTrack('notebook_h3_generate_validation_blocked',{action:'acceleration_conflict',target:'#go',meta:{code:'acceleration_conflict'},immediate:true});
        fail(conflict);
        await uiAlert(conflict,'Choose one acceleration option');
        return;
      }
      const mode=currentModelMode();
      if(mode==='ref2va'){
        let total=0;
        for(let i=1;i<=3;i++){
          if(!$('ref_video_'+i).files[0])continue;
          const st=REF_VIDEO_EDIT_STATE[i];
          if(!st.duration)continue; // The server can probe a file the browser cannot preview.
          const seconds=(st.end??st.duration)-st.start;
          if(!validRefVideoLength(seconds)){
            say(`Trim Video ${i} to 2–15 seconds, apply the trim, then queue again.`);
            openRefVideoEditor(i);
            return;
          }
          total+=seconds;
        }
        if(total>15.05){
          await uiAlert(`Selected ${total.toFixed(2)} s across all reference videos. Trim the combined selection to 15 seconds or less.`,'Reference video length');
          return;
        }
      }
      if(mode==='ref2va'&&$('ref_follow').checked){
        if(!$('ref_image_1').files[0]||!$('ref_video_1').files[0]){
          return uiAlert('Choose Picture 1 and Video 1 to use this option.','Follow Video 1');
        }
        if($('continuity_enabled').checked){
          return uiAlert('Turn off clip continuity to start a new shot on Picture 1.','Follow Video 1');
        }
        if(!refVideoOutputSize($('ref_video_preview_1'))||!REF_VIDEO_EDIT_STATE[1].duration){
          return uiAlert('Load a playable video and turn off fixed-size projection LoRAs to match its framing.','Follow Video 1');
        }
        syncReferenceFollow();
      }
      await applyManagedLoraOutputPreset({announce:false});
      try{
        await ensureActiveManagedLorasInstalled();
      }catch(err){
        const msg=String(err&&err.message||err||'Managed LoRA download failed.');
        fail(msg);
        await uiAlert(msg,'LoRA download failed');
        return;
      }
      const segs=((window.H3TIMELINE||{}).segments)||[];
      const usePrevious=$('continuity_enabled').checked && segs.length>0 && (mode==='fl2va'||$('continuation_mode').value==='motion');
      const timelineAction=usePrevious?'continue':'new';
      if(!usePrevious)stageButtonActive(false);

      if(usePrevious && $('continuity_keep_seed').checked){
        const prevSeed=Number(segs[segs.length-1]?.seed);
        if(Number.isFinite(prevSeed))$('seed').value=String(prevSeed);
      }

      $('err').style.display='none';const fd=new FormData();
      fd.append('taomate','0'); fd.append('taomate_strength','0');
      fd.append('medium8',window.MEDIUM8_PRESET_ACTIVE?'1':'0'); fd.append('medium8_strength',String((window.H3META||{}).medium8_strength_default||1.0));
      for(const k of ['prompt','width','height','duration','frames','length_mode','playback_speed','image_fit','steps','seed','denoise','shift_video','shift_audio','sparse_percent','sampler_name','scheduler','weight_dtype','unet','use_stage_last','delivery_resolution'])fd.append(k,$(k).value);
      const motion8Submit=submittedSpecialStrength('motion8'),lightningSubmit=submittedSpecialStrength('lightning');
      fd.append('motion8_strength',String(motion8Submit));fd.append('lightning_strength',String(lightningSubmit));
      fd.append('lora','none');fd.append('lora_strength','0');fd.append('lora_stack_json',JSON.stringify(activeCreativeLoraStack()));
      fd.append('studio_config_json',JSON.stringify(buildStudioConfig()));
      fd.append('model_profile',String(ACTIVE_MODEL_PROFILE||'stock_quality'));
      fd.append('performance_preset',String(ACTIVE_PERF_PRESET||''));
      if(NEXT_SCENE_PENDING_TOKEN)fd.append('story_director_token',NEXT_SCENE_PENDING_TOKEN);
      for(const [key,value] of Object.entries(continuitySettings()))fd.append(key,value);
      fd.append('review_before_timeline',$('review_before_timeline').checked?'1':'0');
      fd.append('timeline_action',timelineAction);fd.append('input_mode',mode);fd.append('ref_image_size',$('ref_image_size').value);fd.append('action','0');fd.append('action_strength','0');fd.append('lightning',Math.abs(lightningSubmit)>1e-6?'1':'0');
      if(mode==='ref2va'){
        if($('ref_follow').checked){
          fd.set('ref_follow','1');
          const direction=$('ref_follow_instruction').textContent.trim(),prompt=$('prompt').value.trim();
          if(!prompt.startsWith(direction))fd.set('prompt',[direction,prompt].filter(Boolean).join('\n\n'));
        }
        for(const k of ['ref_first_guide','ref_last_guide'])fd.append(k,$(k).value);
        fd.append('ref_video_audio',$('ref_video_audio').checked?'1':'0');
        for(let i=1;i<=9;i++) if($('ref_image_'+i).files[0]) fd.append('ref_image_'+i,$('ref_image_'+i).files[0]);
        for(let i=1;i<=3;i++) if($('ref_video_'+i).files[0]){
          fd.append('ref_video_'+i,$('ref_video_'+i).files[0]);
          const st=REF_VIDEO_EDIT_STATE[i]||{};fd.append('ref_video_start_'+i,String(Number(st.start||0)));fd.append('ref_video_end_'+i,String(Number.isFinite(st.end)?st.end:(st.duration||0)));
        }
        for(let i=1;i<=3;i++) if($('ref_audio_'+i).files[0]) fd.append('ref_audio_'+i,$('ref_audio_'+i).files[0]);
      }else{
        for(const k of ['first_frame','last_frame'])if($(k).files[0])fd.append(k,$(k).files[0]);
      }
      mlTrack('notebook_h3_generate_pressed',{action:'submit',target:'#go',meta:{...mlGenerationUiMeta(),timeline_action:timelineAction},immediate:true});
      dot('live');say(timelineAction==='continue'?'adding continuation to queue':(mode==='ref2va'?'adding Ref2VA generation to queue':'adding generation to queue'));
      const resp=await fetch('/api/generate',{method:'POST',body:fd});
      const r=await resp.json();
      if(r.adult_ack_required){
        dot('');say('adult acknowledgement required');
        const ok=await requestAdultAcknowledgement();
        if(ok){
          say('adult catalog unlocked · choose the model/LoRAs you want, then add the generation again');
          return;
        }
        say('adult request cancelled');
        return;
      }
      if(r.error){
        if(r.code==='free_limit_reached'){
          mlRenderAccess(r);
          mlShowUpgradeModal('free_limit');
        }
        mlTrack('notebook_h3_generate_rejected',{action:r.code||'error',target:'#go',meta:{code:r.code||'',message:String(r.error||'').slice(0,180)},immediate:true});
        fail(r.error);refreshTimeline(true);return
      }
      if(r.access)mlRenderAccess(r.access);else mlRefreshAccess();
      mlTrack('notebook_h3_generate_queued',{action:'queued',target:'#go',meta:{job_id:r.id||'',free_used:r.access?.used??null,free_remaining:r.access?.remaining??null},immediate:true});
      if(NEXT_SCENE_PENDING_TOKEN)NEXT_SCENE_PENDING_TOKEN='';
      job=r.id;poll(job);refreshQueue();
    }
    $('go').onclick=()=>submitGeneration();
    $('timeline_seamless').onclick=async()=>{
      try{
        const response=await fetch('/api/timeline/seamless_export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(continuitySettings())});
        const result=await response.json();
        if(!response.ok||result.error)throw new Error(result.error||'Could not queue export.');
        say('Seamless export queued · cancellable from Queue');
        const watch=async()=>{
          try{
            const status=await(await fetch('/api/job/'+result.id)).json();
            if(status.status==='done'){
              await refreshTimeline(true);previewTimelineFile(status.file);say('Seamless export ready');return;
            }
            if(status.status==='error'||status.status==='cancelled'){await uiAlert(status.msg||status.status,'Seamless export');return;}
            setTimeout(watch,1500);
          }catch(error){await uiAlert(error.message,'Export status unavailable');}
        };
        setTimeout(watch,1500);
      }catch(error){await uiAlert(error.message,'Seamless export');}
    };
    $('timeline_compile').onclick=async()=>{
      $('err').style.display='none';
      const b=$('timeline_compile');
      b.disabled=true;
      const old=b.textContent;
      b.textContent='COMPILING…';
      say('compiling active timeline');
      try{
        const r=await(await fetch('/api/timeline/compile_active',{method:'POST'})).json();
        if(r.error){fail(r.error);return}
        $('vwrap').innerHTML=`<video controls autoplay src="/out/${encodeURIComponent(r.file)}?t=${Date.now()}"></video>`;
        $('meta').textContent=`COMPILED · ${r.clip_count} clip${r.clip_count===1?'':'s'} · ${r.file}`;
        syncStageClear();
        say(`compiled ${r.clip_count} timeline clip${r.clip_count===1?'':'s'} · ${r.note||'ready'}`);
        await refreshTimeline(true);
      }finally{
        b.textContent=old;
        b.disabled=!(window.H3TIMELINE?.segments||[]).length;
      }
    };

    $('timeline_retry').onclick=async()=>{
      $('err').style.display='none';
      dot('live');say('adding retry to queue with a new seed');
      const resp=await fetch('/api/timeline/retry_last',{method:'POST'});
      const r=await resp.json();
      if(r.adult_ack_required){
        dot('');const ok=await requestAdultAcknowledgement();
        if(ok)return $('timeline_retry').click();
        say('adult retry cancelled');return;
      }
      if(r.error){
        if(r.code==='free_limit_reached'){
          mlRenderAccess(r);
          mlTrack('notebook_h3_upgrade_shown',{action:'retry_free_limit',target:'#ml_upgrade_link',meta:{free_used:r.used??5,free_remaining:0},immediate:true});
        }
        fail(r.error);refreshTimeline(true);return
      }
      if(r.access)mlRenderAccess(r.access);else mlRefreshAccess();
      $('seed').value=r.seed;
      mlTrack('notebook_h3_retry_queued',{action:'retry',target:'#timeline_retry',meta:{job_id:r.id||'',free_used:r.access?.used??null,free_remaining:r.access?.remaining??null},immediate:true});
      job=r.id;poll(job);refreshQueue();
    };
    $('timeline_new_sequence').onclick=async()=>{
      const name=await uiPrompt('Name this sequence.',`Sequence ${((window.H3TIMELINE?.sequences||[]).length||0)+1}`,{title:'New sequence',confirmLabel:'Create'});
      if(name===null)return;
      const r=await(await fetch('/api/timeline/new_sequence',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})})).json();
      if(r.error){fail(r.error);return}
      stageButtonActive(false);
      await refreshTimeline(true);
      say('new active sequence created');
    };
    $('timeline_duplicate').onclick=async()=>{
      const r=await(await fetch('/api/timeline/duplicate_active',{method:'POST'})).json();
      if(r.error){fail(r.error);return}
      await refreshTimeline(true);
      say('active sequence duplicated');
    };
    $('timeline_clear').onclick=async()=>{
      if(!(await uiConfirm('Clear every clip from the active timeline? Rendered clips will remain available in History.',{title:'Clear timeline',confirmLabel:'Clear timeline',danger:true})))return;
      const r=await(await fetch('/api/timeline/clear',{method:'POST'})).json();
      if(r.error){fail(r.error);return}
      stageButtonActive(false);
      await refreshTimeline(true);
      say('timeline cleared');
    };
    $('project_save').onclick=async()=>{
      const r=await(await fetch('/api/timeline/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({project_name:$('project_name').value||'Current Project'})})).json();
      if(r.error){fail(r.error);return}
      await refreshTimeline(true);
      say('timeline project saved');
    };
    $('project_load').onclick=async()=>{
      const project_file=$('project_select').value;
      if(!project_file){await uiAlert('Choose a saved project first.','Load project');return}
      const r=await(await fetch('/api/timeline/load',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({project_file})})).json();
      if(r.error){fail(r.error);return}
      stageButtonActive(false);
      await refreshTimeline(true);
      say('saved timeline loaded');
    };
    $('project_refresh').onclick=async()=>{await refreshTimeline(true);say('saved timeline list refreshed')};
    $('project_download').onclick=()=>{const u=$('project_download').dataset.href;if(u)window.open(u,'_blank')};

    async function poll(jid){
      const j=await(await fetch('/api/job/'+jid)).json();

      // Queue/run status is rendered centrally by refreshQueue(). Do not let the
      // newest submitted waiting jid overwrite the active job with "queued …".
      if(j.status==='queued'||j.status==='running'){
        setTimeout(()=>poll(jid),1300);
        return
      }

      if(j.status==='done'){
        job=jid;
        dot('');
        const directorAudit=j.story_director_canon_committed?` · Story Director canon ✓ ${j.story_director_audit_score||0}/100`:(j.story_director_review_required?` · Story Director review ${j.story_director_audit_score||0}/100 · RETRY LAST uses repaired prompt`:'');
        say(`done in ${j.secs}s · measured ${j.measured_total_sec||j.secs}s · sample ${j.sampling_sec||'?'}s · stitch ${j.stitch_sec||0}s · ${j.residency_mode||''} · ${(j.active_sequence_name||'sequence')} · output ${j.duration}s · ${j.frames} frames${directorAudit}`);
        $('pb').style.width='100%';
        const previewFile=j.file;
        $('vwrap').innerHTML=`<video controls autoplay src="/out/${previewFile}?t=${Date.now()}"></video>`;
        syncStageClear();
        $('meta').textContent=j.file+(j.active_sequence_name?` · ${j.active_sequence_name}`:'')+(j.note?` · ${j.note}`:'')+(j.story_director_canon_committed?` · canon committed ${j.story_director_audit_score||0}/100`:(j.story_director_review_required?` · director retry recommended ${j.story_director_audit_score||0}/100`:''));
        mlTrack('notebook_h3_result_viewed',{action:'done',target:'video_output',meta:{job_id:jid,elapsed_s:j.secs??null,duration_s:j.duration??null,frames:j.frames??null},immediate:true});
        if(!ML_ACCESS_STATE?.member && Number(ML_ACCESS_STATE?.remaining??1)<=0){
          mlShowUpgradeModal('fifth_generation_complete');
        }
        await refreshTimeline(true);
        await refreshHistory();
        await refreshQueue();
        return
      }

      if(j.status==='cancelled'){
        mlTrack('notebook_h3_result_viewed',{action:'cancelled',target:'generation',meta:{job_id:jid},immediate:true});
        await refreshQueue();
        return
      }

      mlTrack('notebook_h3_result_viewed',{action:'error',target:'generation',meta:{job_id:jid,message:String(j.msg||'unknown error').slice(0,180)},immediate:true});
      if(jid===activeQueueJob||!activeQueueJob)fail(j.msg||'unknown error');
      refreshQueue();
    }
    </script></body></html>"""

    # The optional editor lives alongside the script in the Extras checkout.
    # Isolated Colab child scripts can live in /tmp, so retain the checkout lookup.
    _swaps_root = next((p for p in [
        os.path.dirname(os.path.abspath(globals().get("__file__", "h3_studio_3.py"))),
        os.getcwd(), "/content/MissingLink-Extras/h3-studio",
    ] if os.path.isfile(os.path.join(p, "h3_swaps.py"))), None)
    if _swaps_root is None:
        raise RuntimeError("Missing Swaps editor files. Update the full MissingLink-Extras checkout.")
    import importlib.util as _swaps_importlib
    _swaps_spec = _swaps_importlib.spec_from_file_location("h3_swaps", os.path.join(_swaps_root, "h3_swaps.py"))
    _swaps_module = _swaps_importlib.module_from_spec(_swaps_spec)
    _swaps_spec.loader.exec_module(_swaps_module)
    _swaps_module.register_swaps(app, output_dir=lambda: OUT, api_key=_openai_api_key,
                                  image_request=_openai_image_request)
    PAGE = _swaps_module.inject_swaps(PAGE)

    @app.get("/")
    def index(): return Response(PAGE, mimetype="text/html")

    _ml_observe(
        "notebook_h3_setup_completed", action="ready_to_serve", target="colab_runtime",
        meta={"gpu_profile": str(GPU_PROFILE), "gpu_name": str(gpu)},
    )

    # ── 7. Serve + launch ──────────────────────────────────────────────────────
    if os.environ.get("H3_UI_BLOCKING_CHILD") == "1":
        log("="*74)
        log(f"🚀 V86 isolated CU130/Sage UI is READY on port {UI_PORT}")
        log("  Flask is running BLOCKING in the child process so it stays alive.")
        log("="*74)
        app.run(host="0.0.0.0", port=UI_PORT, threaded=True, use_reloader=False)
    else:
        with socket.socket() as s:
            try: s.bind(("0.0.0.0",UI_PORT))
            except OSError: s.bind(("0.0.0.0",0)); UI_PORT=s.getsockname()[1]

        threading.Thread(target=lambda: app.run(host="0.0.0.0",port=UI_PORT,
                         threaded=True,use_reloader=False), daemon=True).start()
        time.sleep(2)

    import requests
    IN_COLAB = "google.colab" in sys.modules
    url = mode = None

    if IN_COLAB:
        from google.colab import output as _co
        from IPython.display import display, HTML as _H

        # Colab's own transport first. This is reliable now that the page is our
        # Flask app — the origin-header middleware that broke it was ComfyUI's.
        # The iframe gives you a working UI immediately; the window link opens a
        # real tab. Both are shown so neither is a single point of failure.
        try:
            _co.serve_kernel_port_as_iframe(UI_PORT, height="900")
            mode = "iframe"
        except Exception as e:
            log(f"  iframe failed: {e}")
        try:
            _co.serve_kernel_port_as_window(
                UI_PORT, anchor_text="◤ Open MissingLink MiniMax Studio · Fast in a new tab")
            mode = (mode or "") + "+window"
        except Exception as e:
            log(f"  window failed: {e}")

        if not mode and TUNNEL_FALLBACK:
            BIN="/usr/local/bin/cloudflared"
            if not os.path.exists(BIN):
                urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/"
                    "releases/latest/download/cloudflared-linux-amd64",BIN)
                os.chmod(BIN, os.stat(BIN).st_mode|stat.S_IEXEC)
            tun=subprocess.Popen([BIN,"tunnel","--url",f"http://127.0.0.1:{UI_PORT}",
                "--no-autoupdate"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,bufsize=1)
            t0=time.time()
            for line in tun.stdout:
                m=re.search(r"https://[-a-z0-9]+\.trycloudflare\.com",line)
                if m: url,mode=m.group(0),"tunnel"; break
                if time.time()-t0>90: break
            threading.Thread(target=lambda:[None for _ in tun.stdout],daemon=True).start()
            if url:
                display(_H(f'<a href="{url}" target="_blank" style="color:#E8A917;'
                           f'font-size:18px;font-weight:bold">{url}</a>'))

        log(f"🚀 mode: {mode or 'none'}  ·  port {UI_PORT}")
    else:
        log(f"\n  http://localhost:{UI_PORT}\n")

    log("="*74)
    if STARTUP_GPU_PRELOADED:
        log(f"  ✓ Active H3 base model preloaded before UI ready · GPU profile={GPU_PROFILE}.")
        log("  ✓ Residency: sampler checks the active weights and free VRAM for each shot.")
    else:
        if LOWVRAM_T4_PROFILE:
            log(f"  ✓ T4/LOW-VRAM model: {T4_DIT_FILE} · Dynamic VRAM demand paging by design.")
        else:
            log("  ⚠ Startup preload did not complete; first GENERATE will retry model loading.")
    log("  Errors come back as a full traceback in the red panel.")
    log("="*74)
