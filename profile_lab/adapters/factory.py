from pathlib import Path
from profile_lab.adapters.gen_v1_diffusers import run_diffusers_colorize
from profile_lab.adapters.gen_v2_sdxl import run_sdxl_colorize


def run_generator(
    gen_cfg: dict,
    analysis_path: str,
    lineart_path: str,
    output_path: str,
) -> Path:
    gen_type = gen_cfg.get("type", "sd15_controlnet")

    if gen_type == "sd15_controlnet":
        return run_diffusers_colorize(
            analysis_path=analysis_path,
            lineart_path=lineart_path,
            output_path=output_path,
            base_model_id=gen_cfg.get("base_model", "runwayml/stable-diffusion-v1-5"),
            controlnet_id=gen_cfg.get("controlnet_model", "lllyasviel/control_v11p_sd15_lineart"),
            steps=gen_cfg.get("steps", 20),
            guidance_scale=gen_cfg.get("guidance_scale", 7.0),
            controlnet_scale=gen_cfg.get("controlnet_scale", 0.85),
            seed=gen_cfg.get("seed", 42),
        )

    if gen_type == "sdxl_controlnet":
        return run_sdxl_colorize(
            analysis_path=analysis_path,
            lineart_path=lineart_path,
            output_path=output_path,
            base_model_id=gen_cfg.get("base_model", "stabilityai/stable-diffusion-xl-base-1.0"),
            controlnet_id=gen_cfg.get("controlnet_model", "diffusers/controlnet-canny-sdxl-1.0"),
            steps=gen_cfg.get("steps", 25),
            guidance_scale=gen_cfg.get("guidance_scale", 6.5),
            controlnet_scale=gen_cfg.get("controlnet_scale", 0.8),
            seed=gen_cfg.get("seed", 42),
        )

    raise ValueError(f"지원하지 않는 generator.type: {gen_type}")