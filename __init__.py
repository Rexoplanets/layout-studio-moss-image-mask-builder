from .layout_studio_moss_mask_builder import LayoutStudioMOSSMaskBuilder

WEB_DIRECTORY = "./js"

NODE_CLASS_MAPPINGS = {
    "LayoutStudioMOSSMaskBuilder": LayoutStudioMOSSMaskBuilder,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LayoutStudioMOSSMaskBuilder": "Layout Studio Mask Builder",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
