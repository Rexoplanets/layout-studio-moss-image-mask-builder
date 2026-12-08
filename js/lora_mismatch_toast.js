import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "moss.layout.spatial_hook.toast",
    setup() {
        api.addEventListener("moss.layout.spatial_hook.lora_mismatch", (event) => {
            // const msg = event?.detail?.message || "Character LoRA mismatch detected. Make sure the LoRA order is the same in both the Layout Studio Mask Builder and the LoRA loaders in the Refiner Group passes.";
            const msg = "Character LoRA mismatch detected. Make sure the LoRA order is the same in both the Layout Studio Mask Builder and the LoRA loaders in the Refiner Group passes.";
            app.extensionManager?.toast?.add({
                severity: "warn",
                summary: "Layout Studio LoRA Mismatch",
                detail: msg,
                life: 10000,
            });
        });
    },
});
