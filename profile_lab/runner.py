from datetime import datetime
from pathlib import Path
import time
import yaml

from profile_lab.adapters.caption_v1_ollama import run_ollama_caption
from profile_lab.adapters.gen_v1_diffusers import run_diffusers_colorize
from profile_lab.schemas import RunManifest


def main(config_path: str = "configs/base.yaml") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg["output_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1단계: 선화 -> analysis.json
    t0 = time.perf_counter()
    analysis = run_ollama_caption(
        image_path=cfg["input_image"],
        model=cfg["captioner"]["model"],
        temperature=cfg["captioner"].get("temperature", 0.2),
    )
    elapsed_caption = round(time.perf_counter() - t0, 2)

    analysis_path = run_dir / "analysis.json"
    analysis_path.write_text(
        analysis.model_dump_json(indent=2, exclude_none=True), encoding="utf-8"
    )

    # 2단계: analysis.json + 선화 -> output_raw.png
    gen_cfg = cfg.get("generator", {})
    elapsed_gen = None
    if gen_cfg.get("enabled", False):
        t1 = time.perf_counter()
        run_diffusers_colorize(
            analysis_path=str(analysis_path),
            lineart_path=cfg["input_image"],
            output_path=str(run_dir / "output_raw.png"),
            base_model_id=gen_cfg.get("base_model", "runwayml/stable-diffusion-v1-5"),
            controlnet_id=gen_cfg.get("controlnet_model", "lllyasviel/control_v11p_sd15_lineart"),
            steps=gen_cfg.get("steps", 20),
            guidance_scale=gen_cfg.get("guidance_scale", 7.0),
            controlnet_scale=gen_cfg.get("controlnet_scale", 0.85),
            seed=gen_cfg.get("seed", 42),
        )
        elapsed_gen = round(time.perf_counter() - t1, 2)

    manifest = RunManifest(
        run_id=run_id,
        input_image=cfg["input_image"],
        model=cfg["captioner"]["model"],
        temperature=cfg["captioner"].get("temperature", 0.2),
        elapsed_sec=round(elapsed_caption + (elapsed_gen or 0.0), 2),
    )
    (run_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    print(f"완료: {run_dir} (caption={elapsed_caption}s, gen={elapsed_gen}s)")


if __name__ == "__main__":
    main()