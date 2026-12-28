from pathlib import Path
import re
import tempfile
import ollama
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from profile_lab.schemas import LineartAnalysis

HALLUCINATION_BLOCKLIST = {
    "cyberpunk",
    "armor",
    "wings",
    "halo",
    "horns",
    "sword",
    "katana",
    "sci-fi",
    "mecha",
    "neon city",
    "landscape background",
}


class _StrictFacts(BaseModel):
    framing: str = Field(default="uncertain", description="bust | portrait | half_body | full_body | uncertain")
    hair_summary: str = Field(default="uncertain", description="보이는 머리 길이/형태만, 없으면 uncertain")
    expression: str = Field(default="uncertain", description="보이는 표정만, 없으면 uncertain")
    visible_features: list[str] = Field(default_factory=list, description="명확히 보이는 요소만")
    uncertain_areas: list[str] = Field(default_factory=list, description="흐리거나 잘린 부위")


def _supports_vision(model: str) -> bool:
    try:
        info = ollama.show(model)
    except Exception:
        return True
    caps = getattr(info, "capabilities", None)
    if caps is None and isinstance(info, dict):
        caps = info.get("capabilities", [])
    return "vision" in (caps or [])


def _prepare_caption_image(image_path: Path, tmp_dir: Path) -> Path:
    """원본 파일은 건드리지 않고 캡션용 고대비·크롭 사본만 생성."""
    with Image.open(image_path) as img:
        gray = ImageOps.exif_transpose(img).convert("L")
        # 여백 제거용 반전 마스크 (어두운 선 기준)
        inverted = ImageOps.invert(gray)
        bbox = inverted.point(lambda x: 255 if x > 32 else 0).getbbox()
        if bbox:
            pad = 16
            x0 = max(0, bbox[0] - pad)
            y0 = max(0, bbox[1] - pad)
            x1 = min(gray.width, bbox[2] + pad)
            y1 = min(gray.height, bbox[3] + pad)
            gray = gray.crop((x0, y0, x1, y1))

        max_side = 1024
        if max(gray.size) > max_side:
            gray.thumbnail((max_side, max_side))

        # 옅은 연필/스캔 잡티 완화
        cleaned = gray.point(lambda x: 0 if x < 90 else (255 if x > 220 else x))
        out_path = tmp_dir / "caption_input.png"
        cleaned.convert("RGB").save(out_path)
        return out_path


def _sanitize_facts(facts: _StrictFacts) -> _StrictFacts:
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(w) for w in HALLUCINATION_BLOCKLIST) + r")\b",
        flags=re.IGNORECASE,
    )
    filtered: list[str] = []
    for item in facts.visible_features:
        text = item.strip()
        if not text:
            continue
        if pattern.search(text):
            facts.uncertain_areas.append(f"blocked:{text}")
            continue
        if text not in filtered:
            filtered.append(text)
    facts.visible_features = filtered[:8]
    facts.uncertain_areas = list(dict.fromkeys(x.strip() for x in facts.uncertain_areas if x.strip()))[:6]
    return facts


def _extract_facts(image_path: Path, model: str) -> _StrictFacts:
    prompt = (
        "Inspect this black-and-white character line art strictly as an auditor. "
        "Record ONLY what is visibly drawn. Never guess colors, lighting, backgrounds, lore, or hidden items. "
        "Use 'uncertain' or [] whenever something is unclear or cropped."
    )
    resp = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Strict visual fact extractor. Zero speculation. Output valid JSON only.",
            },
            {"role": "user", "content": prompt, "images": [str(image_path)]},
        ],
        format=_StrictFacts.model_json_schema(),
        options={"temperature": 0.0},
    )
    facts = _StrictFacts.model_validate_json(resp["message"]["content"])
    return _sanitize_facts(facts)


def run_ollama_caption(image_path: str, model: str, temperature: float = 0.2) -> LineartAnalysis:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"이미지 없음: {image_path}")

    if not _supports_vision(model):
        raise ValueError(
            f"모델 '{model}'은 이미지(vision) 입력을 지원하지 않습니다. "
            "멀티모달 모델을 지정하거나 캡션 단계를 별도 태그기/외부 결과로 분리하세요."
        )

    with tempfile.TemporaryDirectory() as tmp:
        caption_img = _prepare_caption_image(path, Path(tmp))
        facts = _extract_facts(caption_img, model=model)

        compose_prompt = (
            "아래 관측 팩트(JSON)만 근거로 LineartAnalysis JSON을 작성해라. "
            "관측 팩트에 없는 소품·배경·직업·장식을 새로 추가하지 마라.\n"
            "- subject, lineart_features, coloring_style: 한국어\n"
            "- suggested_palette 값, t2i_prompt_en, negative_prompt_en: 영어\n"
            "- t2i_prompt_en은 ControlNet 없이 단독 T2I로 새로 그릴 수 있게 작성하되, "
            "원본 선화 복사/트레이싱 문구는 넣지 마라.\n\n"
            f"facts={facts.model_dump_json()}"
        )
        resp = ollama.chat(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "Grounded prompt builder. Stay strictly faithful to provided facts.",
                },
                {"role": "user", "content": compose_prompt, "images": [str(caption_img)]},
            ],
            format=LineartAnalysis.model_json_schema(),
            options={"temperature": min(temperature, 0.2)},
        )

    analysis = LineartAnalysis.model_validate_json(resp["message"]["content"])
    base_neg = "extra limbs, deformed hands, watermark, text, tracing, lineart copy"
    if analysis.negative_prompt_en:
        if base_neg not in analysis.negative_prompt_en:
            analysis.negative_prompt_en = f"{analysis.negative_prompt_en}, {base_neg}"
    else:
        analysis.negative_prompt_en = base_neg
    return analysis