from pathlib import Path
import ollama
from profile_lab.schemas import LineartAnalysis


def _supports_vision(model: str) -> bool:
    info = ollama.show(model)
    caps = getattr(info, "capabilities", None) or info.get("capabilities", [])
    return "vision" in caps


def run_ollama_caption(image_path: str, model: str, temperature: float = 0.2) -> LineartAnalysis:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"이미지 없음: {image_path}")

    if not _supports_vision(model):
        raise ValueError(
            f"모델 '{model}'은 이미지(vision) 입력을 지원하지 않습니다. "
            "멀티모달 모델을 지정하거나 캡션 단계를 별도 태그기/외부 결과로 분리하세요."
        )

    system_prompt = (
        "Analyze the attached uncolored black-and-white line art character image. "
        "Describe only what is visible, then suggest a clean color palette and "
        "an English prompt suitable for ControlNet Lineart / Img2Img."
    )
    user_prompt = (
        "이 선화 캐릭터를 분석해서 JSON 형식으로 답해줘. "
        "설명 필드(subject, lineart_features, coloring_style)는 한국어로, "
        "suggested_palette 값과 t2i_prompt_en, negative_prompt_en은 영어로 작성해줘."
    )

    resp = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt, "images": [str(path)]},
        ],
        format=LineartAnalysis.model_json_schema(),
        options={"temperature": temperature},
    )
    return LineartAnalysis.model_validate_json(resp["message"]["content"])