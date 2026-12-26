from pathlib import Path
import json
import torch
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler


def run_diffusers_colorize(
    analysis_path: str,
    lineart_path: str,
    output_path: str,
    controlnet_id: str = "lllyasviel/control_v11p_sd15_lineart",
    base_model_id: str = "runwayml/stable-diffusion-v1-5",
    steps: int = 20,
    guidance_scale: float = 7.0,
    controlnet_scale: float = 0.85,
    seed: int = 42,
) -> Path:
    analysis = json.loads(Path(analysis_path).read_text(encoding="utf-8"))
    prompt = analysis["t2i_prompt_en"]
    negative_prompt = analysis.get("negative_prompt_en", "")

    lineart = Image.open(lineart_path).convert("RGB")

    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    dtype = torch.float16 if has_cuda else torch.float32

    controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        base_model_id,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    if has_cuda:
        pipe.enable_attention_slicing()

    generator = torch.Generator(device=device).manual_seed(seed)

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=lineart,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        controlnet_conditioning_scale=controlnet_scale,
        generator=generator,
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(out_file)
    return out_file