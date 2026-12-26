from datetime import datetime
from pathlib import Path
import time
import yaml

from profile_lab.adapters.caption_v1_ollama import run_ollama_caption
from profile_lab.schemas import RunManifest


def main(config_path: str = "configs/base.yaml") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg["output_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    analysis = run_ollama_caption(
        image_path=cfg["input_image"],
        model=cfg["captioner"]["model"],
        temperature=cfg["captioner"].get("temperature", 0.2),
    )
    elapsed = round(time.perf_counter() - start, 2)

    manifest = RunManifest(
        run_id=run_id,
        input_image=cfg["input_image"],
        model=cfg["captioner"]["model"],
        temperature=cfg["captioner"].get("temperature", 0.2),
        elapsed_sec=elapsed,
    )

    (run_dir / "analysis.json").write_text(
        analysis.model_dump_json(indent=2, exclude_none=True), encoding="utf-8"
    )
    (run_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    print(f"완료: {run_dir} ({elapsed}s)")


if __name__ == "__main__":
    main()