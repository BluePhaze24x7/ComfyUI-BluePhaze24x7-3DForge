from .asset_packer import BP3D_AssetPacker
from .emission_extract import BP3D_EmissionExtractor
from .mask_cleanup import BP3D_MaskCleanup
from .marigold_iid import BP3D_MarigoldIID
from .ortho_view_align import BP3D_OrthoViewAlign
from .pbr_delight_calibrate import BP3D_FrequencyDelight, BP3D_PBRCalibrator

NODE_CLASS_MAPPINGS = {
    "BP3D_MaskCleanup": BP3D_MaskCleanup,
    "BP3D_MarigoldIID": BP3D_MarigoldIID,
    "BP3D_OrthoViewAlign": BP3D_OrthoViewAlign,
    "BP3D_FrequencyDelight": BP3D_FrequencyDelight,
    "BP3D_PBRCalibrator": BP3D_PBRCalibrator,
    "BP3D_EmissionExtractor": BP3D_EmissionExtractor,
    "BP3D_AssetPacker": BP3D_AssetPacker,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BP3D_MaskCleanup": "Mask Cleanup (BluePhaze24x7)",
    "BP3D_MarigoldIID": "Marigold IID Appearance (BluePhaze24x7)",
    "BP3D_OrthoViewAlign": "Ortho View Align (BluePhaze24x7)",
    "BP3D_FrequencyDelight": "Frequency-Separated Delight (BluePhaze24x7)",
    "BP3D_PBRCalibrator": "PBR Metallic & Roughness Calibrator (BluePhaze24x7)",
    "BP3D_EmissionExtractor": "Emission Extractor (BluePhaze24x7)",
    "BP3D_AssetPacker": "Game-Ready Asset Packer & QC (BluePhaze24x7)",
}
