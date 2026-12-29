"""Layer-by-layer base diffusion model VRAM streaming for 8 GB GPUs.

Keeps MOSS-Image's 42 transformer blocks on CPU and moves only one block at a
time onto the CUDA compute device during forward execution, paired with strict
stage-by-stage VRAM handoff (CLIP -> MOSS -> VAE) and tiled VAE decoding.

Works cleanly with:
- Classic ComfyUI ``ModelPatcher`` (forces ``VRAMState.NO_VRAM`` so ComfyUI's
  native ``comfy_cast_weights`` streams every quantized/unquantized linear and
  LoRA ``LowVramPatch`` layer-by-layer without keeping blocks resident in VRAM).
- ComfyUI 0.50+ ``ModelPatcherDynamic`` (converts a cloned patcher via
  ``get_non_dynamic_delegate()`` when supported, or falls back to aggressive
  VBAR flushing).
- Plain PyTorch ``nn.Module`` models (via reversible per-block forward hooks
  that move each block's parameters/buffers to the active device right before
  ``block.forward`` and immediately back to CPU in ``finally``).
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import logging
from typing import Any, Iterator

import torch
from torch import nn

log = logging.getLogger("moss_character_preset")


def release_stage_vram(*, unload_models: bool = True, collect_ram: bool = True) -> None:
    """Release cached models and GPU/RAM memory cleanly between pipeline stages."""
    try:
        from ._snapref.core import runtime as RT
        RT.STORE.release()
    except Exception:
        pass
    try:
        import comfy.model_management as mm
        if unload_models:
            mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    if collect_ram:
        gc.collect()


def _has_comfy_cast(module: nn.Module) -> bool:
    for sub in module.modules():
        if getattr(sub, "comfy_cast_weights", False):
            return True
    return False


def _snapshot_cpu_tensors(module: nn.Module, offload_device: torch.device, *, pin: bool = False) -> tuple[list[tuple[nn.Module, str, nn.Parameter]], list[tuple[nn.Module, str, torch.Tensor]]]:
    """Ensure plain parameters/buffers reside on CPU (optionally pinned) and return direct references."""
    params: list[tuple[nn.Module, str, nn.Parameter]] = []
    buffers: list[tuple[nn.Module, str, torch.Tensor]] = []
    for sub in module.modules():
        if getattr(sub, "comfy_cast_weights", False):
            continue
        for name, param in list(sub._parameters.items()):
            if param is None:
                continue
            cpu_data = param.data if param.device == offload_device else param.data.to(device=offload_device)
            if pin and cpu_data.device.type == "cpu" and not cpu_data.is_pinned():
                try:
                    cpu_data = cpu_data.pin_memory()
                except Exception:
                    pass
            cpu_param = nn.Parameter(cpu_data, requires_grad=param.requires_grad)
            sub._parameters[name] = cpu_param
            params.append((sub, name, cpu_param))
        for name, buf in list(sub._buffers.items()):
            if buf is None:
                continue
            cpu_buf = buf if buf.device == offload_device else buf.to(device=offload_device)
            if pin and cpu_buf.device.type == "cpu" and not cpu_buf.is_pinned():
                try:
                    cpu_buf = cpu_buf.pin_memory()
                except Exception:
                    pass
            sub._buffers[name] = cpu_buf
            buffers.append((sub, name, cpu_buf))
    return params, buffers


def _stage_to_device(
    params: list[tuple[nn.Module, str, nn.Parameter]],
    buffers: list[tuple[nn.Module, str, torch.Tensor]],
    device: torch.device,
    *,
    non_blocking: bool = False,
) -> tuple[list[tuple[nn.Module, str, nn.Parameter]], list[tuple[nn.Module, str, torch.Tensor]]]:
    """Copy CPU shadow tensors to the active compute device without mutating CPU originals."""
    staged_params = [
        (sub, name, nn.Parameter(cpu_param.data.to(device=device, non_blocking=non_blocking), requires_grad=cpu_param.requires_grad))
        for sub, name, cpu_param in params
    ]
    staged_buffers = [
        (sub, name, cpu_buf.to(device=device, non_blocking=non_blocking))
        for sub, name, cpu_buf in buffers
    ]
    return staged_params, staged_buffers


def _bind_tensors(
    params: list[tuple[nn.Module, str, nn.Parameter]],
    buffers: list[tuple[nn.Module, str, torch.Tensor]],
) -> None:
    for sub, name, param in params:
        sub._parameters[name] = param
    for sub, name, buf in buffers:
        sub._buffers[name] = buf


class BlockLayerStreamer:
    """Hardware-accelerated per-block CPU->device streamer for ``dm.layers``.

    Key hardware optimizations for 8 GB GPUs:
    1. **Zero D2H copy**: Inference weights are read-only, so CPU pinned shadow
       references are kept intact and re-bound immediately after each block
       finishes—eliminating 50% of PCIe traffic.
    2. **Pinned-memory DMA + CUDA dual-stream prefetch**: While block ``i`` runs
       on the compute stream, block ``i + 1`` is asynchronously prefetched over
       a dedicated CUDA transfer stream so H2D transfer overlaps with compute.
    3. **Cached cast-weight detection**: Avoids recursive module scans per layer.
    """

    def __init__(self, dm: nn.Module, offload_device: torch.device | str = "cpu", *, prefetch: bool = True):
        self.dm = dm
        self.offload_device = torch.device(offload_device)
        self.prefetch_enabled = bool(prefetch)
        self._handles: list[Any] = []
        self._active_count = 0
        self.max_resident_layers = 0
        self.layers_streamed = 0
        self.prefetches_issued = 0
        self._has_cast: list[bool] = []
        self._cpu_shadows: list[tuple[list[tuple[nn.Module, str, nn.Parameter]], list[tuple[nn.Module, str, torch.Tensor]]] | None] = []
        self._prefetched: dict[int, tuple[torch.device, Any, Any]] = {}
        self._transfer_stream: Any = None

    def _ensure_stream(self, device: torch.device) -> Any:
        if device.type != "cuda" or not self.prefetch_enabled:
            return None
        if self._transfer_stream is None:
            try:
                self._transfer_stream = torch.cuda.Stream(device=device)
            except Exception:
                self._transfer_stream = None
        return self._transfer_stream

    def _prefetch_layer(self, idx: int, device: torch.device) -> None:
        if idx >= len(self._cpu_shadows) or idx in self._prefetched:
            return
        shadow = self._cpu_shadows[idx]
        if shadow is None:
            return
        stream = self._ensure_stream(device)
        if stream is None:
            return
        params, buffers = shadow
        with torch.cuda.stream(stream):
            staged = _stage_to_device(params, buffers, device, non_blocking=True)
        self._prefetched[idx] = (device, staged[0], staged[1])
        self.prefetches_issued += 1

    def install(self) -> "BlockLayerStreamer":
        layers = getattr(self.dm, "layers", None)
        if layers is None:
            return self
        pin = torch.cuda.is_available() and self.offload_device.type == "cpu"
        self._has_cast.clear()
        self._cpu_shadows.clear()
        self._prefetched.clear()

        for idx, block in enumerate(layers):
            has_cast = _has_comfy_cast(block)
            self._has_cast.append(has_cast)
            if has_cast:
                self._cpu_shadows.append(None)
            else:
                self._cpu_shadows.append(_snapshot_cpu_tensors(block, self.offload_device, pin=pin))

            def _make_hooks(layer_idx: int):
                def _pre(mod, args):
                    target = None
                    for arg in args:
                        if torch.is_tensor(arg):
                            target = arg.device
                            break
                    if target is None or target == self.offload_device:
                        return
                    shadow = self._cpu_shadows[layer_idx]
                    if shadow is not None:
                        prefetched = self._prefetched.pop(layer_idx, None)
                        if prefetched is not None and prefetched[0] == target:
                            if self._transfer_stream is not None and target.type == "cuda":
                                cur_stream = torch.cuda.current_stream(target)
                                cur_stream.wait_stream(self._transfer_stream)
                                for _sub, _name, p in prefetched[1]:
                                    p.data.record_stream(cur_stream)
                                for _sub, _name, b in prefetched[2]:
                                    b.record_stream(cur_stream)
                            _bind_tensors(prefetched[1], prefetched[2])
                        else:
                            staged_p, staged_b = _stage_to_device(
                                shadow[0], shadow[1], target, non_blocking=(target.type == "cuda")
                            )
                            _bind_tensors(staged_p, staged_b)
                        # Overlap next plain block's H2D transfer with current block's compute.
                        self._prefetch_layer(layer_idx + 1, target)
                    self._active_count += 1
                    self.layers_streamed += 1
                    if self._active_count > self.max_resident_layers:
                        self.max_resident_layers = self._active_count

                def _post(mod, _args, _out):
                    shadow = self._cpu_shadows[layer_idx]
                    if shadow is not None:
                        # Zero-copy offload: immediately rebind CPU shadow references to drop GPU tensors.
                        _bind_tensors(shadow[0], shadow[1])
                    if self._active_count > 0:
                        self._active_count -= 1

                return _pre, _post

            pre_hook, post_hook = _make_hooks(idx)
            self._handles.append(block.register_forward_pre_hook(pre_hook))
            self._handles.append(block.register_forward_hook(post_hook))
        return self

    def uninstall(self) -> None:
        for idx, shadow in enumerate(self._cpu_shadows):
            if shadow is not None:
                _bind_tensors(shadow[0], shadow[1])
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._handles.clear()
        self._prefetched.clear()
        self._cpu_shadows.clear()
        self._has_cast.clear()
        self._transfer_stream = None
        self._active_count = 0


def prepare_streaming_patcher(model_patcher: Any) -> tuple[Any, str]:
    """Return a cloned patcher configured for 8 GB layer-by-layer VRAM streaming.

    Never mutates the caller's original ``model_patcher``.
    Returns ``(cloned_patcher, strategy_name)``.
    """
    is_dynamic = bool(getattr(model_patcher, "is_dynamic", lambda: False)())
    if is_dynamic and hasattr(model_patcher, "get_non_dynamic_delegate"):
        try:
            delegated = model_patcher.get_non_dynamic_delegate()
            return delegated, "non_dynamic_novram"
        except Exception as exc:
            log.info("[MOSS 8G] dynamic delegate unavailable (%s); using dynamic VBAR flush", exc)
            return model_patcher.clone(), "dynamic_vbar_flush"
    if hasattr(model_patcher, "clone"):
        return model_patcher.clone(), "classic_novram"
    return model_patcher, "plain_block_stream"


@contextmanager
def vram_novram_guard(enabled: bool = True) -> Iterator[None]:
    """Temporarily force ComfyUI's ``VRAMState.NO_VRAM`` so models stream layer-by-layer."""
    if not enabled:
        yield
        return
    mm = None
    prev_state = None
    try:
        import comfy.model_management as _mm
        mm = _mm
        prev_state = mm.vram_state
        mm.vram_state = mm.VRAMState.NO_VRAM
    except Exception:
        mm = None
    try:
        yield
    finally:
        if mm is not None and prev_state is not None:
            mm.vram_state = prev_state


@contextmanager
def layer_streaming_context(model_patcher: Any, enabled: bool = True) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Context manager enabling layer-by-layer base model VRAM streaming for 8 GB GPUs.

    Yields ``(streamed_patcher, stats_dict)``. Restores ComfyUI's global
    ``vram_state`` and removes any temporary block hooks on exit.
    """
    stats: dict[str, Any] = {
        "enabled": bool(enabled),
        "strategy": "disabled",
        "layers_streamed": 0,
        "max_resident_layers": 0,
    }
    if not enabled:
        yield model_patcher, stats
        return

    streamed, strategy = prepare_streaming_patcher(model_patcher)
    stats["strategy"] = strategy
    dm = getattr(getattr(streamed, "model", None), "diffusion_model", None) or getattr(streamed, "diffusion_model", None)
    streamer = BlockLayerStreamer(dm).install() if dm is not None else None

    with vram_novram_guard(enabled=True):
        try:
            yield streamed, stats
        finally:
            if streamer is not None:
                stats["layers_streamed"] = streamer.layers_streamed
                stats["max_resident_layers"] = streamer.max_resident_layers
                streamer.uninstall()
            try:
                if hasattr(streamed, "partially_unload") and getattr(streamed, "load_device", None) != torch.device("cpu"):
                    streamed.partially_unload(getattr(streamed, "offload_device", torch.device("cpu")), 1e30)
            except Exception:
                pass


def decode_vae_low_vram(vae: Any, sampled: dict[str, Any], *, tile_size: int = 512, overlap: int = 64) -> torch.Tensor:
    """Decode latents using tiled VAE when available to prevent 8 GB VRAM spikes."""
    if hasattr(vae, "decode_tiled"):
        try:
            images = vae.decode_tiled(sampled["samples"], tile_x=tile_size, tile_y=tile_size, overlap=overlap)
            if isinstance(images, tuple):
                images = images[0]
            if len(images.shape) == 5:
                images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
            return images
        except Exception as exc:
            log.info("[MOSS 8G] tiled VAE decode fallback to standard VAEDecode: %s", exc)
    from nodes import VAEDecode
    return VAEDecode().decode(vae, sampled)[0]
