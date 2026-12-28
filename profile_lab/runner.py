import argparse
from datetime import datetime
from pathlib import Path
import time
import yaml

from profile_lab.adapters.caption_v1_ollama import run_ollama_caption
from profile_lab.adapters.factory import run_generator
from profile_lab.schemas import RunManifest


def main(config_path: str = "configs/base.yaml") -> None:
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"설정 파일 없음: {config_path}")

    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    input_image = Path(cfg["input_image"])
    if not input_image.exists():
        raise FileNotFoundError(
            f"입력 이미지 없음: {input_image} (data/inputs/에 선화를 넣고 configs/*.yaml 경로를 확인하세요)"
        )

    gen_cfg = cfg.get("generator", {})
    gen_enabled = bool(gen_cfg.get("enabled", False))
    gen_type = gen_cfg.get("type", "sd15_controlnet") if gen_enabled else None

    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{gen_type or 'caption_only'}"
    run_dir = Path(cfg.get("output_dir", "runs")) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1단계: 캡션/분석
    t0 = time.perf_counter()
    analysis = run_ollama_caption(
        image_path=str(input_image),
        model=cfg["captioner"]["model"],
        temperature=cfg["captioner"].get("temperature", 0.3),
    )
    elapsed_caption = round(time.perf_counter() - t0, 2)

    analysis_path = run_dir / "analysis.json"
    analysis_path.write_text(
        analysis.model_dump_json(indent=2, exclude_none=True), encoding="utf-8"
    )

    # 2단계: 생성 모델 분기 실행
    elapsed_gen: float | None = None
    if gen_enabled:
        t1 = time.perf_counter()
        run_generator(
            gen_cfg=gen_cfg,
            analysis_path=str(analysis_path),
            lineart_path=str(input_image),
            output_path=str(run_dir / "output_raw.png"),
        )
        elapsed_gen = round(time.perf_counter() - t1, 2)

    manifest = RunManifest(
        run_id=run_id,
        config_path=str(cfg_file),
        input_image=str(input_image),
        caption_model=cfg["captioner"]["model"],
        temperature=cfg["captioner"].get("temperature", 0.2),
        generator_enabled=gen_enabled,
        generator_type=gen_type,
        base_model=gen_cfg.get("base_model") if gen_enabled else None,
        controlnet_model=gen_cfg.get("controlnet_model") if gen_enabled else None,
        seed=gen_cfg.get("seed") if gen_enabled else None,
        elapsed_caption_sec=elapsed_caption,
        elapsed_gen_sec=elapsed_gen,
        elapsed_total_sec=round(elapsed_caption + (elapsed_gen or 0.0), 2),
    )
    (run_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    print(f"완료: {run_dir} (caption={elapsed_caption}s, gen={elapsed_gen}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    main(args.config)