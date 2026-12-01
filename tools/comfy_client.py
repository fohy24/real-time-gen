"""Minimal ComfyUI API client (stdlib only) for character preparation with Qwen-Image 2.1.

Talks to the headless ComfyUI started by scripts/comfy_headless.ps1 (http://127.0.0.1:8189).
Graphs mirror the bundled templates image_qwen_image_2_1_t2i / _image_edit with the optional
Qwen3.5 prompt-enhancer branch removed (the templates ship with it switched off).
"""

from __future__ import annotations

import json
import mimetypes
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

URL = "http://127.0.0.1:8189"
UNET = "qwen_image_2.1_int8_convrot.safetensors"
CLIP = "qwen3vl_8b_int8_convrot.safetensors"
VAE = "qwen_image_2.1_vae_bf16.safetensors"


def _post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        URL + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path} -> HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}") from e


def _get_json(path: str) -> dict:
    with urllib.request.urlopen(URL + path) as r:
        return json.loads(r.read())


def upload_image(path: Path, name: str | None = None) -> str:
    """Upload a local image into ComfyUI's input dir; returns the name to use in LoadImage."""
    name = name or path.name
    boundary = uuid.uuid4().hex
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + path.read_bytes() + (
        f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n"
    ).encode()
    req = urllib.request.Request(
        URL + "/upload/image", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())["name"]


def _model_nodes() -> dict:
    return {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "cache": {"class_type": "QwenImage21Cache", "inputs": {"model": ["unet", 0], "device": "auto", "dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP, "type": "qwen_image", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
    }


def _sample_tail(g: dict, seed: int, steps: int, latent: list, prefix: str) -> dict:
    g["sampler"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["cache", 0], "seed": seed, "steps": steps, "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "simple",
            "positive": ["enc", 0], "negative": ["enc", 1], "latent_image": latent, "denoise": 1.0,
        },
    }
    g["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["vae", 0]}}
    g["save"] = {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": prefix}}
    return g


def t2i_graph(prompt: str, width: int, height: int, seed: int, prefix: str, steps: int = 30) -> dict:
    g = _model_nodes()
    g["enc"] = {
        "class_type": "TextEncodeQwenImage21",
        "inputs": {"clip": ["clip", 0], "prompt": prompt, "negative_prompt": "", "resolution": 1024},
    }
    g["latent"] = {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}
    return _sample_tail(g, seed, steps, ["latent", 0], prefix)


def edit_graph(images: list[str], prompt: str, seed: int, prefix: str, steps: int = 25, resolution: int = 0) -> dict:
    """images: names returned by upload_image(). Output has the size of images[0] (resolution=0 keeps it)."""
    g = _model_nodes()
    enc_inputs = {
        "clip": ["clip", 0], "prompt": prompt, "negative_prompt": "", "resolution": resolution, "vae": ["vae", 0],
    }
    for i, name in enumerate(images, start=1):
        g[f"load{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        enc_inputs[f"images.image_{i}"] = [f"load{i}", 0]
    g["enc"] = {"class_type": "TextEncodeQwenImage21", "inputs": enc_inputs}
    return _sample_tail(g, seed, steps, ["enc", 2], prefix)


def run(graph: dict, out_root: Path, timeout_s: float = 1800) -> list[Path]:
    """Queue a graph, wait for it, return paths of the saved images (under ComfyUI's output dir = out_root)."""
    client_id = uuid.uuid4().hex
    pid = _post_json("/prompt", {"prompt": graph, "client_id": client_id})["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        hist = _get_json(f"/history/{pid}")
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error: {json.dumps(status.get('messages', []))[:2000]}")
            paths = []
            for node_out in entry.get("outputs", {}).values():
                for img in node_out.get("images", []):
                    if img.get("type") == "output":
                        # ComfyUI on Windows reports subfolders with backslashes; normalise for WSL callers.
                        sub = img.get("subfolder", "").replace("\\", "/")
                        paths.append(out_root / sub / img["filename"])
            return paths
        time.sleep(1.0)
    raise TimeoutError(f"prompt {pid} did not finish in {timeout_s}s")


def free_memory() -> None:
    """Ask ComfyUI to unload models and free VRAM (before handing the GPU back to the real-time pipeline)."""
    _post_json("/free", {"unload_models": True, "free_memory": True})


if __name__ == "__main__":
    print(json.dumps(_get_json("/system_stats"), indent=1)[:800])
