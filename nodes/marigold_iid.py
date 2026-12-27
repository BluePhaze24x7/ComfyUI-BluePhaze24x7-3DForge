import os
from pathlib import Path

import torch


MODEL_REPO = "prs-eth/marigold-iid-appearance-v1-1"
MODEL_REVISION = "e7280a0a0fc5a0df0b36050882b3d8b77da22fd9"
MODEL_FOLDER = "marigold"
# Widget -> (flat file name in models/marigold, upstream file path). Unique flat names let
# ComfyUI's Missing Models dialog list and place every weight file individually.
WEIGHT_FILES = {
    "unet_name": ("marigold-iid-appearance-v1-1_unet_fp16.safetensors",
                  "unet/diffusion_pytorch_model.fp16.safetensors"),
    "vae_name": ("marigold-iid-appearance-v1-1_vae_fp16.safetensors",
                 "vae/diffusion_pytorch_model.fp16.safetensors"),
    "text_encoder_name": ("marigold-iid-appearance-v1-1_text_encoder_fp16.safetensors",
                          "text_encoder/model.fp16.safetensors"),
}

# Component configs copied from MODEL_REPO at MODEL_REVISION, so only weight files are downloaded.
PIPELINE_CONFIG = {
    "prediction_type": "intrinsics",
    "default_denoising_steps": 4,
    "default_processing_resolution": 768,
    "target_properties": {
        "target_names": ["albedo", "material"],
        "albedo": {"prediction_space": "srgb"},
        "material": {"prediction_space": "stack", "sub_target_names": ["roughness", "metallicity", None]},
        "roughness": {"prediction_space": "linear", "up_to_scale": False},
        "metallicity": {"prediction_space": "linear", "up_to_scale": False},
    },
}
SCHEDULER_CONFIG = {
    "beta_end": 0.012, "beta_schedule": "scaled_linear", "beta_start": 0.00085, "clip_sample": False,
    "clip_sample_range": 1.0, "dynamic_thresholding_ratio": 0.995, "num_train_timesteps": 1000,
    "prediction_type": "v_prediction", "rescale_betas_zero_snr": True, "sample_max_value": 1.0,
    "set_alpha_to_one": False, "steps_offset": 1, "thresholding": False, "timestep_spacing": "trailing",
    "trained_betas": None,
}
TEXT_ENCODER_CONFIG = {
    "attention_dropout": 0.0, "bos_token_id": 0, "dropout": 0.0, "eos_token_id": 2, "hidden_act": "gelu",
    "hidden_size": 1024, "initializer_factor": 1.0, "initializer_range": 0.02, "intermediate_size": 4096,
    "layer_norm_eps": 1e-05, "max_position_embeddings": 77, "num_attention_heads": 16,
    "num_hidden_layers": 23, "pad_token_id": 1, "projection_dim": 512, "vocab_size": 49408,
}
UNET_CONFIG = {
    "act_fn": "silu", "addition_embed_type": None, "addition_embed_type_num_heads": 64,
    "addition_time_embed_dim": None, "attention_head_dim": [5, 10, 20, 20], "attention_type": "default",
    "block_out_channels": [320, 640, 1280, 1280], "center_input_sample": False, "class_embed_type": None,
    "class_embeddings_concat": False, "conv_in_kernel": 3, "conv_out_kernel": 3, "cross_attention_dim": 1024,
    "cross_attention_norm": None,
    "down_block_types": ["CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D"],
    "downsample_padding": 1, "dropout": 0.0, "dual_cross_attention": False, "encoder_hid_dim": None,
    "encoder_hid_dim_type": None, "flip_sin_to_cos": True, "freq_shift": 0, "in_channels": 12,
    "layers_per_block": 2, "mid_block_only_cross_attention": None, "mid_block_scale_factor": 1,
    "mid_block_type": "UNetMidBlock2DCrossAttn", "norm_eps": 1e-05, "norm_num_groups": 32,
    "num_attention_heads": None, "num_class_embeds": None, "only_cross_attention": False, "out_channels": 8,
    "projection_class_embeddings_input_dim": None, "resnet_out_scale_factor": 1.0,
    "resnet_skip_time_act": False, "resnet_time_scale_shift": "default",
    "reverse_transformer_layers_per_block": None, "sample_size": 96, "time_cond_proj_dim": None,
    "time_embedding_act_fn": None, "time_embedding_dim": None, "time_embedding_type": "positional",
    "timestep_post_act": None, "transformer_layers_per_block": 1,
    "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"],
    "upcast_attention": False, "use_linear_projection": True,
}
VAE_CONFIG = {
    "act_fn": "silu", "block_out_channels": [128, 256, 512, 512],
    "down_block_types": ["DownEncoderBlock2D"] * 4, "force_upcast": True, "in_channels": 3,
    "latent_channels": 4, "latents_mean": None, "latents_std": None, "layers_per_block": 2,
    "norm_num_groups": 32, "out_channels": 3, "sample_size": 768, "scaling_factor": 0.18215,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
}
# Upstream CLIPTokenizer output for Marigold's empty prompt ("", no padding): <|startoftext|><|endoftext|>.
EMPTY_PROMPT_IDS = (49406, 49407)

try:
    import folder_paths

    folder_paths.add_model_folder_path(MODEL_FOLDER, os.path.join(folder_paths.models_dir, MODEL_FOLDER))
except ImportError:
    folder_paths = None


def _weight_files():
    if folder_paths is None:
        return []
    return [name for name in folder_paths.get_filename_list(MODEL_FOLDER) if name.endswith(".safetensors")]


def _material_maps(prediction, properties, height, width):
    names = properties["target_names"]
    channels = properties["material"]["sub_target_names"]
    if tuple(prediction.shape) != (len(names), 3, height, width):
        raise ValueError(f"Unexpected Marigold IID prediction shape: {tuple(prediction.shape)}")
    albedo = prediction[names.index("albedo")].movedim(0, -1)
    material = prediction[names.index("material")]
    metallic = material[channels.index("metallicity")].unsqueeze(-1).expand(-1, -1, 3)
    roughness = material[channels.index("roughness")].unsqueeze(-1).expand(-1, -1, 3)
    return albedo, metallic, roughness


def _empty_module(build):
    from accelerate import init_empty_weights

    with init_empty_weights():
        return build()


def _load_weights(module, path):
    from safetensors.torch import load_file

    keys = set(module.state_dict())
    state = load_file(str(path))
    # transformers 5 dropped CLIPTextModel's "text_model." prefix; upstream files still carry it.
    state = {
        key[len("text_model."):] if key not in keys and key.startswith("text_model.") else key: value
        for key, value in state.items()
    }
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    # Older transformers saved CLIP position_ids as a persistent buffer; it is rebuilt at init.
    missing = [key for key in missing if not key.endswith("position_ids")]
    unexpected = [key for key in unexpected if not key.endswith("position_ids")]
    if missing or unexpected:
        raise ValueError(
            f"{Path(path).name} does not match the Marigold IID v1.1 component "
            f"(missing {missing[:3]}, unexpected {unexpected[:3]})"
        )
    return module.to(torch.float16).eval()


def _load_components(paths):
    try:
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import CLIPTextConfig, CLIPTextModel
    except ImportError as exc:
        raise RuntimeError("Marigold IID requires diffusers, transformers and accelerate.") from exc
    unet = _load_weights(_empty_module(lambda: UNet2DConditionModel.from_config(UNET_CONFIG)), paths["unet_name"])
    vae = _load_weights(_empty_module(lambda: AutoencoderKL.from_config(VAE_CONFIG)), paths["vae_name"])
    text_encoder = _load_weights(
        _empty_module(lambda: CLIPTextModel(CLIPTextConfig(**TEXT_ENCODER_CONFIG))), paths["text_encoder_name"],
    )
    return unet, vae, text_encoder


def _assemble_pipeline(unet, vae, text_encoder, device):
    from diffusers import DDIMScheduler, MarigoldIntrinsicsPipeline

    text_encoder.to(device)
    empty_text_embedding = text_encoder(torch.tensor([EMPTY_PROMPT_IDS], device=device))[0]
    text_encoder.cpu()
    pipe = MarigoldIntrinsicsPipeline(
        unet=unet, vae=vae, scheduler=DDIMScheduler.from_config(SCHEDULER_CONFIG),
        text_encoder=None, tokenizer=None, **PIPELINE_CONFIG,
    )
    pipe.empty_text_embedding = empty_text_embedding
    return pipe.to(device)


class BP3D_MarigoldIID:
    CATEGORY = "BluePhaze24x7 3D/PBR"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("albedo", "metallic", "roughness")
    FUNCTION = "decompose"
    DESCRIPTION = "Marigold IID Appearance v1.1: sRGB albedo and linear metallic/roughness in input view order."

    @classmethod
    def INPUT_TYPES(cls):
        weights = _weight_files()
        return {
            "required": {
                "images": ("IMAGE",),
                "unet_name": (weights,),
                "vae_name": (weights,),
                "text_encoder_name": (weights,),
                "steps": ("INT", {"default": 4, "min": 1, "max": 50}),
                "processing_resolution": ("INT", {"default": 1024, "min": 256, "max": 1536, "step": 64}),
            }
        }

    @torch.inference_mode()
    def decompose(self, images, unet_name, vae_name, text_encoder_name, steps, processing_resolution):
        from comfy import model_management

        paths = {}
        for widget, name in (("unet_name", unet_name), ("vae_name", vae_name),
                             ("text_encoder_name", text_encoder_name)):
            path = folder_paths.get_full_path(MODEL_FOLDER, name)
            if path is None:
                expected, upstream = WEIGHT_FILES[widget]
                raise FileNotFoundError(
                    f"{widget} {name!r} is not in models/{MODEL_FOLDER}. Download "
                    f"https://huggingface.co/{MODEL_REPO}/resolve/main/{upstream} and save it as "
                    f"models/{MODEL_FOLDER}/{expected}."
                )
            paths[widget] = path

        device = model_management.get_torch_device()
        if device.type != "cuda":
            raise RuntimeError("The Marigold IID fp16 template requires CUDA.")
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        pipe = _assemble_pipeline(*_load_components(paths), device)
        try:
            views = []
            for image in images:
                model_management.throw_exception_if_processing_interrupted()
                result = pipe(
                    image.movedim(-1, 0).unsqueeze(0),
                    num_inference_steps=steps, processing_resolution=processing_resolution,
                    generator=torch.Generator(device=device).manual_seed(0), output_type="pt",
                )
                views.append(_material_maps(
                    result.prediction.float().cpu(), PIPELINE_CONFIG["target_properties"], *image.shape[:2],
                ))
        finally:
            del pipe
            model_management.soft_empty_cache()
        albedos, metallics, roughnesses = zip(*views)
        return torch.stack(albedos), torch.stack(metallics), torch.stack(roughnesses)
