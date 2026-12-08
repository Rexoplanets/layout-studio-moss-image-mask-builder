# The Layout Studio for MOSS-Image Mask-Builder Node

When hooked up to [The Layout Studio for MOSS-Image node](https://github.com/Rexoplanets/layout-studio-moss-image-comfy-node) and The Studio's [Regional LoRA Adapter node](https://github.com/Rexoplanets/layout-studio-moss-image-regional-loras-adapter), this **Mask-Builder Node** lets you place multiple character LoRAs into specific areas of a single image during the very first generation pass—so your characters appear in the right spots right away without bleeding into each other or the background.

In the Layout Studio for MOSS-Image's Regional LoRA workflow, while the optional SAM 3 inpainting passes act as a second-stage "detail retoucher" that repaints each character afterward, this node guides the initial image creation from scratch, giving you faster single-pass results with full multi-character control.

The Mask Builder also gives better results than the SAM 3 refiner passes when characters are interacting (for example, hugging).

## 👉 [Full details on The Layout Studio for MOSS-Image Regional LoRA solution](https://github.com/Rexoplanets/layout-studio-moss-image-regional-loras-adapter)

## Installation

### RECOMMENDED: To install this node as part of The Layout Studio for MOSS-Image Regional LoRA solution, [follow these instructions](https://github.com/Rexoplanets/layout-studio-moss-image-regional-loras-adapter#installation).

---

To install this node manually:

1. **Locate your ComfyUI `custom_nodes` directory:**
   ```bash
   cd /path/to/ComfyUI/custom_nodes
   ```
2. **Clone this repository into `custom_nodes`:**
   ```bash
   git clone https://github.com/Rexoplanets/layout-studio-moss-image-regional-loras.git
   ```
OR:

1. Download the latest Release in .ZIP form.
2. Quit ComfyUI, if it's running.
2. Unzip the archive and place the `layout-studio-moss-image-mask-builder` folder inside the `~/ComfyUI/custom_nodes/` folder.
3. Re-start ComfyUI.

---

## Key Settings Explained

* **`enable_hooks` (`true` / `false`)**
  * Quickly toggle spatial LoRA and regional prompt injection on or off without rewiring your graph. (You can also bypass the node directly in ComfyUI with `Ctrl+B` / `mode: 4` to revert Pass #1 to standard global generation.)
* **`overlap_mode` (`normalized` | `priority` | `additive`)**
  * **`normalized` (Recommended Default):** Divides overlapping mask weights by their combined sum wherever boxes intersect so total LoRA strength never spikes above `1.0x` in shared borders.
  * **`priority`:** Treats slots in order (`Char 1` > `Char 2` > ... > `Char 5`), masking out overlapping areas from lower-priority characters so a foreground character cleanly takes precedence.
  * **`additive`:** Sums raw LoRA deltas in overlapping regions without clamping. Useful only if you intentionally want combined styling where boxes meet.
* **`feather_px` (Default: `16.0`)**
  * Softens the edges of each character's bounding-box mask. Higher values (`24`–`48`) help characters blend naturally into shared lighting and backgrounds, while lower values (`0`–`8`) keep LoRA effects tightly confined to each box.

---

## How It Works

Unlike standard LoRA loaders that apply weight modifications globally across the entire latent canvas, the mask-building **One-Pass Node** scopes each character LoRA and regional prompt strictly to its bounding box during Pass #1:

1. **Non-Destructive Model Cloning:** Before making any modifications, the node calls `model.clone()` on the incoming `ModelPatcher` so upstream branches and downstream refinement passes remain completely unpolluted.
2. **Coordinate Normalization & Feathered Mask Construction:** Character bounding boxes from `MOSSLayoutCharacterMasksNode` (including centralized `yxyx`, `xyxy`, and normalized coordinates) are converted into pixel-space masks aligned to the canvas dimensions and softened via separable Gaussian edge feathering (`feather_px`) to eliminate harsh rectangular seams.
3. **Overlap Resolution:** When character bounding boxes intersect, spatial weights are resolved across active slots according to the chosen `overlap_mode` (`normalized`, `priority`, or `additive`) to prevent double-applied LoRA amplification in overlap zones.
4. **Token/Grid-Aligned Forward Hooks:** The node matches LoRA `down`/`up` (`lora_A`/`lora_B`) weight pairs against the DiT diffusion model's modules and registers PyTorch forward hooks. On each forward pass, the LoRA weight delta ($\Delta W \cdot x$) is computed and multiplied by a bilinearly interpolated spatial mask matching the active 4D feature map or 3D token sequence grid.
5. **Spatial Conditioning Blending:** When `CLIP` and `positive` conditioning are connected, per-character captions with `prompt_N_strength > 0` are encoded and attached with regional mask metadata, while keeping `positive` as a clean passthrough whenever the node is bypassed (`mode: 4`).
6. **Zero-Overhead No-Ops:** Any slot with `"None"` selected, `lora_N_strength == 0.0`, or an empty/invalid bounding box is skipped prior to disk loading or hook registration.

---

## Node Reference

### Inputs, Widgets & Outputs

| Component | Type | Description |
| :--- | :--- | :--- |
| **`model`** | `MODEL` (Input) | The base MOSS-Image `MODEL` stream (typically from `ComfySwitchNode` / `SkipLayerGuidanceDiTSimple`). |
| **`width` / `height`** | `INT` (Input) | Canvas dimensions in pixels, wired directly from `LayoutStudioMOSSImageNode`. |
| **`clip`** | `CLIP` (Optional Input) | Text encoder (`CLIPLoader`) used to encode per-character regional prompts during Pass #1. |
| **`positive`** | `CONDITIONING` (Optional Input) | Global prompt conditioning (`CLIPTextEncode`). Passed through unchanged if hooks are disabled or the node is bypassed. |
| **`char_1_bbox` .. `char_5_bbox`** | `*` / `BOUNDING_BOX` (Optional Inputs) | Bounding boxes for Characters 1–5 wired from `MOSSLayoutCharacterMasksNode`. Empty slots are safely ignored. |
| **`char_1_prompt` .. `char_5_prompt`** | `STRING` (Optional Inputs) | Per-character descriptions wired from `MOSSLayoutCharacterMasksNode`. |
| **`enable_hooks`** | `BOOLEAN` (Widget) | Master on/off switch (`true` by default). When set to `false`, returns the cloned base model and unmodified `positive` conditioning without attaching hooks. |
| **`overlap_mode`** | `COMBO` (Widget) | Controls how LoRA weights behave where two character bounding boxes overlap (see details below). |
| **`feather_px`** | `FLOAT` (Widget) | Gaussian blur radius (in pixels, `0`–`256`) applied to bounding-box edges to create smooth transitions into the surrounding scene. |
| **`lora_1_name` .. `lora_5_name`** | `COMBO` (Widgets) | Character LoRA checkpoint for each slot. Leave as `"None"` for unused character slots. |
| **`lora_1_strength` .. `lora_5_strength`** | `FLOAT` (Widgets) | LoRA weight multiplier for each character (`-2.0` to `3.0`, default `1.0`). Setting to `0.0` skips that slot. |
| **`prompt_1_strength` .. `prompt_5_strength`** | `FLOAT` (Widgets) | Regional conditioning blend weight (`0.0` to `1.0`, default `0.35`) for steering each character's prompt inside its bounding box during Pass #1. Set to `0.0` to rely solely on the global prompt. |
| **`model`** | `MODEL` (Output) | Cloned `MODEL` with spatial LoRA forward hooks attached, wired into Pass #1 `KSampler`. |
| **`positive`** | `CONDITIONING` (Output) | Conditioning output containing the global prompt plus any active regional character conditioning, wired into Pass #1 `KSampler`. |
| **`masks`** | `MASK` (Output) | Batch tensor of the generated spatial masks for active character slots (useful for debugging or previewing). |
| **`info`** | `STRING` (Output) | Diagnostic summary listing which character slots were hooked, skipped, or no-oped. |

---

## Changelog

### Version 1.2.0

*8 December 2026*

- Initial Release. Instead of launching with "1.0.0", this initial release version aligns with the current version 1.2.0 of [the standalone web app](https://github.com/Rexoplanets/layout-studio-moss-image), in order to avoid any confusion.
