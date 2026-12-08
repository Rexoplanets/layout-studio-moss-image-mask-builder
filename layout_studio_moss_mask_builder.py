import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import folder_paths
import torch
import torch.nn.functional as F
import comfy.sd
import comfy.utils

try:
    from server import PromptServer
except Exception:
    PromptServer = None

NUM_CHARACTER_SLOTS = 5


def _parse_bbox(
    bbox: Any, width: int, height: int
) -> Optional[Tuple[float, float, float, float]]:
    """
    Convert a character bounding box into pixel coordinates (x0, y0, x1, y1).
    Supports x/y/w/h dicts, centralized yxyx coords, and standard xyxy/yxyx sequences.
    """
    if bbox is None:
        return None

    if isinstance(bbox, str):
        stripped = bbox.strip()
        if not stripped:
            return None
        try:
            bbox = json.loads(stripped)
        except Exception:
            return None

    if isinstance(bbox, (list, tuple)):
        if len(bbox) == 0:
            return None
        if len(bbox) == 1 and isinstance(bbox[0], (list, tuple, dict)):
            return _parse_bbox(bbox[0], width, height)
        if len(bbox) < 4:
            return None

        vals = [float(v) for v in bbox[:4]]
        if any(math.isnan(v) or math.isinf(v) for v in vals):
            return None

        if min(vals) < 0.0:
            y0_c, x0_c, y1_c, x1_c = vals
            cx, cy = width / 2.0, height / 2.0
            if max(abs(v) for v in vals) <= 1.5:
                x0 = cx + x0_c * cx
                y0 = cy + y0_c * cy
                x1 = cx + x1_c * cx
                y1 = cy + y1_c * cy
            else:
                x0 = cx + x0_c
                y0 = cy + y0_c
                x1 = cx + x1_c
                y1 = cy + y1_c
        else:
            if max(vals) <= 1.0:
                y0, x0, y1, x1 = (
                    vals[0] * height,
                    vals[1] * width,
                    vals[2] * height,
                    vals[3] * width,
                )
            else:
                y0, x0, y1, x1 = vals

    elif isinstance(bbox, dict):
        if all(k in bbox for k in ("x", "y", "w", "h")):
            x0 = float(bbox["x"])
            y0 = float(bbox["y"])
            x1 = x0 + float(bbox["w"])
            y1 = y0 + float(bbox["h"])
        elif all(k in bbox for k in ("x", "y", "width", "height")):
            x0 = float(bbox["x"])
            y0 = float(bbox["y"])
            x1 = x0 + float(bbox["width"])
            y1 = y0 + float(bbox["height"])
        elif all(k in bbox for k in ("x0", "y0", "x1", "y1")):
            x0 = float(bbox["x0"])
            y0 = float(bbox["y0"])
            x1 = float(bbox["x1"])
            y1 = float(bbox["y1"])
        elif all(k in bbox for k in ("xmin", "ymin", "xmax", "ymax")):
            x0 = float(bbox["xmin"])
            y0 = float(bbox["ymin"])
            x1 = float(bbox["xmax"])
            y1 = float(bbox["ymax"])
        elif all(k in bbox for k in ("left", "top", "right", "bottom")):
            x0 = float(bbox["left"])
            y0 = float(bbox["top"])
            x1 = float(bbox["right"])
            y1 = float(bbox["bottom"])
        else:
            return None
    else:
        return None

    if any(math.isnan(v) or math.isinf(v) for v in (x0, y0, x1, y1)):
        return None

    x_min, x_max = sorted((max(0.0, min(float(width), x0)), max(0.0, min(float(width), x1))))
    y_min, y_max = sorted((max(0.0, min(float(height), y0)), max(0.0, min(float(height), y1))))

    if (x_max - x_min) < 1.0 or (y_max - y_min) < 1.0:
        return None

    return (x_min, y_min, x_max, y_max)


def _build_feathered_box_mask(
    box: Tuple[float, float, float, float],
    width: int,
    height: int,
    feather_px: float,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Create a (H, W) float32 mask in [0, 1] for a pixel bbox with optional edge feathering."""
    x0, y0, x1, y1 = box
    mask = torch.zeros((height, width), dtype=torch.float32, device=device)

    ix0 = max(0, min(width, int(math.floor(x0))))
    iy0 = max(0, min(height, int(math.floor(y0))))
    ix1 = max(0, min(width, int(math.ceil(x1))))
    iy1 = max(0, min(height, int(math.ceil(y1))))

    if ix1 <= ix0 or iy1 <= iy0:
        return mask

    mask[iy0:iy1, ix0:ix1] = 1.0

    if feather_px > 0.0:
        radius = max(1, int(math.ceil(feather_px * 2.0)))
        kernel_size = radius * 2 + 1
        sigma = max(0.5, float(feather_px))
        coords = torch.arange(kernel_size, dtype=torch.float32, device=device) - radius
        kernel_1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = (kernel_1d[:, None] * kernel_1d[None, :]).view(1, 1, kernel_size, kernel_size)

        padded = F.pad(mask.unsqueeze(0).unsqueeze(0), (radius, radius, radius, radius), mode="replicate")
        blurred = F.conv2d(padded, kernel_2d).squeeze(0).squeeze(0)
        mask = torch.clamp(blurred, 0.0, 1.0)
        if mask.max() > 0:
            mask = mask / mask.max()

    return mask


def _resolve_character_weight_maps(
    raw_masks: List[torch.Tensor],
    overlap_mode: str,
) -> List[torch.Tensor]:
    """
    Return per-character 2D spatial masks (H, W) in [0.0, 1.0] resolved across overlaps.
    LoRA strength scaling is applied separately in the hook using each slot's lora_strength.
    """
    if not raw_masks:
        return []

    clamped = [torch.clamp(m, 0.0, 1.0) for m in raw_masks]

    if overlap_mode == "additive":
        return clamped

    if overlap_mode == "priority":
        result: List[torch.Tensor] = []
        occupied = torch.zeros_like(clamped[0])
        for m in clamped:
            effective_m = torch.clamp(m * (1.0 - occupied), 0.0, 1.0)
            result.append(effective_m)
            occupied = torch.clamp(occupied + m, 0.0, 1.0)
        return result

    # Default: 'normalized'
    sum_masks = torch.zeros_like(clamped[0])
    for m in clamped:
        sum_masks = sum_masks + m
    denom = torch.clamp(sum_masks, min=1.0)
    return [m / denom for m in clamped]

def _build_two_interior_coords_json(
    box: Optional[Tuple[float, float, float, float]],
) -> str:
    """
    Return a JSON string of 2 interior pixel points [{"x": ..., "y": ...}, ...]
    inside a pixel bounding box (x0, y0, x1, y1), or "[]" if no valid box exists.
    """
    if box is None:
        return "[]"

    x0, y0, x1, y1 = box
    w = max(0.0, x1 - x0)
    h = max(0.0, y1 - y0)

    # Inset horizontally by 25% of width, and place points at 35% and 65% of height
    cx = int(round(x0 + 0.5 * w))
    pt1_x = int(round(x0 + 0.35 * w)) if w >= 8.0 else cx
    pt2_x = int(round(x0 + 0.65 * w)) if w >= 8.0 else cx
    pt1_y = int(round(y0 + 0.35 * h))
    pt2_y = int(round(y0 + 0.65 * h))

    coords = [
        {"x": pt1_x, "y": pt1_y},
        {"x": pt2_x, "y": pt2_y},
    ]
    return json.dumps(coords)

def _infer_grid_hw(seq_len: int, img_width: int, img_height: int) -> Optional[Tuple[int, int]]:
    """
    Infer (h_grid, w_grid) matching the image aspect ratio for a token count.
    """
    if seq_len <= 1 or img_width <= 0 or img_height <= 0:
        return None
    aspect = img_width / float(img_height)
    # h * w == seq_len and w / h ~= aspect  =>  h ~= sqrt(seq_len / aspect)
    h_est = max(1, int(round(math.sqrt(seq_len / max(aspect, 1e-6)))))
    for dh in range(0, min(16, h_est)):
        for h_cand in (h_est - dh, h_est + dh):
            if h_cand > 0 and seq_len % h_cand == 0:
                w_cand = seq_len // h_cand
                if w_cand > 0:
                    return (h_cand, w_cand)
    return None


def _align_weight_map_to_tensor(
    weight_2d: torch.Tensor,
    tensor: torch.Tensor,
    img_width: int,
    img_height: int,
) -> Optional[torch.Tensor]:
    """
    Resize a (H, W) spatial weight map to match:
      - 4D feature map: (B, C, h, w) -> (B, 1, h, w)
      - 3D token sequence: (B, N, D) -> (B, N, 1) (only modulating spatial image tokens)
    """
    w_map = weight_2d.to(device=tensor.device, dtype=tensor.dtype)

    if tensor.ndim == 4:
        _, _, h, w = tensor.shape
        if h <= 0 or w <= 0:
            return None
        resized = F.interpolate(
            w_map.unsqueeze(0).unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False
        )
        return resized.expand(tensor.shape[0], 1, h, w)

    if tensor.ndim == 3:
        b, seq_len, _ = tensor.shape
        # Check full sequence first, then trailing image-token slice (common after text tokens)
        grid = _infer_grid_hw(seq_len, img_width, img_height)
        if grid is not None:
            gh, gw = grid
            resized = F.interpolate(
                w_map.unsqueeze(0).unsqueeze(0), size=(gh, gw), mode="bilinear", align_corners=False
            )
            return resized.reshape(1, seq_len, 1).expand(b, seq_len, 1)

        for candidate_len in (seq_len // 2, seq_len // 4):
            if candidate_len > 16:
                sub_grid = _infer_grid_hw(candidate_len, img_width, img_height)
                if sub_grid is not None:
                    gh, gw = sub_grid
                    resized = F.interpolate(
                        w_map.unsqueeze(0).unsqueeze(0),
                        size=(gh, gw),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape(1, candidate_len, 1)
                    prefix = torch.ones(
                        (1, seq_len - candidate_len, 1),
                        device=tensor.device,
                        dtype=tensor.dtype,
                    )
                    return torch.cat([prefix, resized], dim=1).expand(b, seq_len, 1)

    return None


def _send_warning_toast(message: str) -> None:
    if PromptServer is None:
        return
    try:
        PromptServer.instance.send_sync(
            "moss.layout.spatial_hook.lora_mismatch",
            {"message": message},
        )
    except Exception:
        pass


class LayoutStudioMOSSMaskBuilder:
    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        lora_files = ["None"] + folder_paths.get_filename_list("loras")

        optional_inputs: Dict[str, Any] = {
            "clip": ("CLIP",),
            "positive": ("CONDITIONING",),
        }

        for i in range(1, NUM_CHARACTER_SLOTS + 1):
            optional_inputs[f"char_{i}_prompt"] = ("STRING", {"forceInput": True})
            optional_inputs[f"char_{i}_bbox"] = ("*", {"forceInput": True})
            optional_inputs[f"lora_{i}_name"] = (lora_files, {"default": "None"})
            optional_inputs[f"lora_{i}_strength"] = (
                "FLOAT",
                {"default": 0.65, "min": -2.0, "max": 3.0, "step": 0.05},
            )
            optional_inputs[f"prompt_{i}_strength"] = (
                "FLOAT",
                {"default": 0.40, "min": 0.0, "max": 1.0, "step": 0.05},
            )

        return {
            "required": {
                "model": ("MODEL",),
                "width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 16}),
                "enable_hooks": ("BOOLEAN", {"default": True}),
                "overlap_mode": (
                    ["normalized", "priority", "additive"],
                    {"default": "normalized"},
                ),
                "feather_px": (
                    "FLOAT",
                    {"default": 12.0, "min": 0.0, "max": 256.0, "step": 1.0},
                ),
            },
            "optional": optional_inputs,
            "hidden": {
                "prompt": "PROMPT",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = (
        "MODEL", "CONDITIONING", "MASK",
        "STRING", "STRING", "STRING", "STRING", "STRING",
        "STRING",
    )
    RETURN_NAMES = (
        "model", "positive", "masks",
        "char_1_pos_coords", "char_2_pos_coords", "char_3_pos_coords", "char_4_pos_coords", "char_5_pos_coords",
        "info",
    )
    FUNCTION = "apply_spatial_hooks"
    CATEGORY = "MOSS-Image/The Layout Studio"

    def _encode_spatial_conditioning(
        self,
        clip: Any,
        base_conditioning: Optional[List[Tuple[torch.Tensor, Dict[str, Any]]]],
        char_entries: List[Dict[str, Any]],
        feather_px: float,
        width: int,
        height: int,
    ) -> Optional[List[Tuple[torch.Tensor, Dict[str, Any]]]]:
        if base_conditioning is None or clip is None:
            return base_conditioning

        active_regional = [
            entry
            for entry in char_entries
            if entry["bbox"] is not None
            and entry["prompt"].strip()
            and entry["prompt_strength"] > 0.0
        ]
        if not active_regional:
            return base_conditioning

        out_cond = [(cond.clone(), dict(meta)) for cond, meta in base_conditioning]

        for entry in active_regional:
            tokens = clip.tokenize(entry["prompt"].strip())
            cond_tensor, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
            meta_dict: Dict[str, Any] = {}
            if pooled is not None:
                meta_dict["pooled_output"] = pooled

            mask_2d = _build_feathered_box_mask(
                entry["bbox"], width=width, height=height, feather_px=feather_px
            )
            meta_dict["mask"] = mask_2d.unsqueeze(0)
            meta_dict["strength"] = float(entry["prompt_strength"])
            meta_dict["set_cond_area"] = "default"
            out_cond.append((cond_tensor, meta_dict))

        return out_cond

    def _attach_spatial_lora_hooks(
        self,
        cloned_model: Any,
        active_loras: List[Dict[str, Any]],
        width: int,
        height: int,
    ) -> List[str]:
        notes: List[str] = []
        layer_lora_specs: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]]] = {}

        for item in active_loras:
            lora_name = item["lora_name"]
            strength = float(item["lora_strength"])
            weight_2d = item["weight_map"]
            slot_idx = item["slot"]

            lora_path = folder_paths.get_full_path("loras", lora_name)
            if not lora_path or not os.path.exists(lora_path):
                notes.append(f"Char {slot_idx}: LoRA '{lora_name}' not found, skipped.")
                continue

            lora_sd = comfy.utils.load_torch_file(lora_path, safe_load=True)
            paired: Dict[str, Dict[str, Any]] = {}

            for key, tensor in lora_sd.items():
                if not isinstance(tensor, torch.Tensor):
                    continue
                for suffix, role in (
                    (".lora_down.weight", "down"),
                    (".lora_up.weight", "up"),
                    (".lora_A.weight", "down"),
                    (".lora_B.weight", "up"),
                    (".alpha", "alpha"),
                ):
                    if key.endswith(suffix):
                        prefix = key[: -len(suffix)]
                        paired.setdefault(prefix, {})[role] = tensor
                        break

            matched_count = 0
            for prefix, parts in paired.items():
                if "down" in parts and "up" in parts:
                    scale = strength
                    if "alpha" in parts:
                        rank = float(parts["down"].shape[0])
                        alpha_val = float(parts["alpha"].item())
                        if rank > 0:
                            scale = strength * (alpha_val / rank)

                    clean_prefix = prefix
                    for strip_prefix in (
                        "diffusion_model.",
                        "model.diffusion_model.",
                        "transformer.",
                        "model.",
                    ):
                        if clean_prefix.startswith(strip_prefix):
                            clean_prefix = clean_prefix[len(strip_prefix) :]
                            break

                    layer_lora_specs.setdefault(clean_prefix, []).append(
                        (parts["down"], parts["up"], scale, weight_2d)
                    )
                    matched_count += 1

            notes.append(
                f"Char {slot_idx}: hooked '{lora_name}' (base_strength={strength:.2f}, {matched_count} pairs)."
            )

        if not layer_lora_specs:
            return notes

        diffusion_model = cloned_model.get_model_object("diffusion_model")
        if diffusion_model is None:
            return notes

        hook_count = 0
        for mod_name, module in diffusion_model.named_modules():
            matching_specs: List[Tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]] = []
            for prefix, specs in layer_lora_specs.items():
                if mod_name == prefix or mod_name.endswith("." + prefix):
                    matching_specs.extend(specs)

            if not matching_specs:
                continue

            def _make_hook(specs_for_mod):
                def _spatial_lora_forward_hook(mod, inputs, output):
                    if not inputs:
                        return output
                    x = inputs[0]
                    if not isinstance(x, torch.Tensor):
                        return output

                    main_out = output[0] if isinstance(output, tuple) else output
                    if not isinstance(main_out, torch.Tensor):
                        return output

                    delta_total = torch.zeros_like(main_out)
                    for down_w, up_w, scale, weight_2d in specs_for_mod:
                        down_t = down_w.to(device=x.device, dtype=x.dtype)
                        up_t = up_w.to(device=x.device, dtype=x.dtype)

                        if isinstance(mod, torch.nn.Conv2d):
                            h_out = F.conv2d(
                                x,
                                down_t,
                                stride=mod.stride,
                                padding=mod.padding,
                                dilation=mod.dilation,
                                groups=1,
                            )
                            step_delta = F.conv2d(h_out, up_t) * scale
                        else:
                            h_out = F.linear(x, down_t)
                            step_delta = F.linear(h_out, up_t) * scale

                        sp_weight = _align_weight_map_to_tensor(
                            weight_2d, step_delta, img_width=width, img_height=height
                        )
                        if sp_weight is not None:
                            step_delta = step_delta * sp_weight
                        else:
                            step_delta = torch.zeros_like(step_delta)

                        delta_total = delta_total + step_delta

                    updated_out = main_out + delta_total
                    if isinstance(output, tuple):
                        return (updated_out,) + output[1:]
                    return updated_out

                return _spatial_lora_forward_hook

            module.register_forward_hook(_make_hook(matching_specs))
            hook_count += 1

        notes.append(f"Registered spatial LoRA forward hooks on {hook_count} module(s).")
        return notes

    def _find_refiner_lora_mismatches(
        self,
        char_entries: List[Dict[str, Any]],
        prompt: Optional[Dict[str, Any]],
        unique_id: Any,
    ) -> List[str]:
        if not isinstance(prompt, dict):
            return []

        configured_slots = [
            (entry["slot"], entry["lora_name"])
            for entry in char_entries
            if entry.get("lora_name") and entry["lora_name"] != "None"
        ]
        if not configured_slots:
            return []

        global_lora_substrings = ("dmd2", "4step")
        refiner_loras: List[Tuple[str, str]] = []

        for nid, ndata in prompt.items():
            if not isinstance(ndata, dict):
                continue
            if ndata.get("class_type") != "LoraLoaderModelOnly":
                continue
            inputs = ndata.get("inputs") or {}
            ref_lora = inputs.get("lora_name")
            if not isinstance(ref_lora, str) or not ref_lora or ref_lora == "None":
                continue
            if any(sub in ref_lora.lower() for sub in global_lora_substrings):
                continue
            refiner_loras.append((str(nid), ref_lora))

        if not refiner_loras:
            return []

        mismatches: List[str] = []
        for idx, (slot, hook_lora) in enumerate(configured_slots):
            if idx < len(refiner_loras):
                ref_nid, ref_lora = refiner_loras[idx]
                if ref_lora != hook_lora:
                    mismatches.append(
                        f"Order/Slot mismatch at position #{idx + 1} (Slot {slot}): "
                        f"MaskBuilder has '{hook_lora}', but refiner node #{ref_nid} has '{ref_lora}'."
                    )
        return mismatches

    def apply_spatial_hooks(
        self,
        model: Any,
        width: int,
        height: int,
        enable_hooks: bool = True,
        overlap_mode: str = "normalized",
        feather_px: float = 12.0,
        clip: Any = None,
        positive: Optional[List[Tuple[torch.Tensor, Dict[str, Any]]]] = None,
        prompt: Optional[Dict[str, Any]] = None,
        unique_id: Any = None,
        **kwargs: Any,
    ) -> Tuple[Any, Optional[List[Tuple[torch.Tensor, Dict[str, Any]]]], torch.Tensor, str, str, str, str, str, str]:
        cloned_model = model.clone()

        char_entries: List[Dict[str, Any]] = []
        info_lines: List[str] = []

        for i in range(1, NUM_CHARACTER_SLOTS + 1):
            prompt_text = kwargs.get(f"char_{i}_prompt", "") or ""
            raw_bbox = kwargs.get(f"char_{i}_bbox", None)
            lora_name = kwargs.get(f"lora_{i}_name", "None") or "None"
            lora_strength = float(kwargs.get(f"lora_{i}_strength", 0.0))
            prompt_strength = float(kwargs.get(f"prompt_{i}_strength", 0.0))

            parsed_box = _parse_bbox(raw_bbox, width=width, height=height)
            pos_coords_json = _build_two_interior_coords_json(parsed_box)
            char_entries.append(
                {
                    "slot": i,
                    "prompt": prompt_text,
                    "bbox": parsed_box,
                    "pos_coords_json": pos_coords_json,
                    "lora_name": lora_name,
                    "lora_strength": lora_strength,
                    "prompt_strength": prompt_strength,
                }
            )

        info_lines.append("Slot -> LoRA mapping:")
        for entry in char_entries:
            box_status = "bbox ok" if entry["bbox"] is not None else "no bbox"
            info_lines.append(
                f"  Slot {entry['slot']} -> {entry['lora_name']} "
                f"(strength={entry['lora_strength']:.2f}, {box_status}, pos_coords={entry['pos_coords_json']})"
            )

        valid_slots: List[Dict[str, Any]] = []
        raw_masks: List[torch.Tensor] = []
        raw_strengths: List[float] = []

        for entry in char_entries:
            slot = entry["slot"]
            if entry["bbox"] is None:
                info_lines.append(f"  [hook] Char {slot}: no valid bbox (no-op).")
                continue

            mask_2d = _build_feathered_box_mask(
                entry["bbox"], width=width, height=height, feather_px=feather_px
            )

            lora_active = entry["lora_name"] != "None" and abs(entry["lora_strength"]) > 1e-6
            if not lora_active:
                info_lines.append(
                    f"  [hook] Char {slot}: bbox valid, LoRA inactive/0.0 (skipped LoRA hook)."
                )
                continue

            valid_slots.append(entry)
            raw_masks.append(mask_2d)
            raw_strengths.append(entry["lora_strength"])

        mismatches = self._find_refiner_lora_mismatches(char_entries, prompt, unique_id)
        if mismatches:
            combined_msg = " ".join(mismatches)
            _send_warning_toast(combined_msg)
            for msg in mismatches:
                info_lines.append(f"  WARNING: {msg}")
            raise ValueError(
                "Layout Studio Mask Builder — Character LoRA mismatch detected:\n"
                + "\n".join(mismatches)
            )

        out_masks = torch.stack(raw_masks, dim=0) if raw_masks else torch.zeros((1, height, width), dtype=torch.float32)

        if not enable_hooks:
            info_lines.append("enable_hooks=False: returning cloned base model & passthrough conditioning.")
            pos_outputs = [entry["pos_coords_json"] for entry in char_entries]
            return (cloned_model, positive, out_masks, *pos_outputs, "\n".join(info_lines))

        resolved_weight_maps = _resolve_character_weight_maps(
            raw_masks=raw_masks,
            overlap_mode=overlap_mode,
        )

        active_lora_items: List[Dict[str, Any]] = []
        for entry, w_map, raw_s in zip(valid_slots, resolved_weight_maps, raw_strengths):
            item = dict(entry)
            item["weight_map"] = w_map
            item["lora_strength"] = float(raw_s)
            active_lora_items.append(item)

        if active_lora_items:
            hook_notes = self._attach_spatial_lora_hooks(
                cloned_model=cloned_model,
                active_loras=active_lora_items,
                width=width,
                height=height,
            )
            info_lines.extend(hook_notes)
        else:
            info_lines.append("No active character LoRAs to attach.")

        out_positive = self._encode_spatial_conditioning(
            clip=clip,
            base_conditioning=positive,
            char_entries=char_entries,
            feather_px=feather_px,
            width=width,
            height=height,
        )

        pos_outputs = [entry["pos_coords_json"] for entry in char_entries]
        return (cloned_model, out_positive, out_masks, *pos_outputs, "\n".join(info_lines))


NODE_CLASS_MAPPINGS = {
    "LayoutStudioMOSSMaskBuilder": LayoutStudioMOSSMaskBuilder,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LayoutStudioMOSSMaskBuilder": "Layout Studio Mask Builder",
}
