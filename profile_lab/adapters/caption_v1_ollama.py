from pathlib import Path
import ollama
from pydantic import BaseModel, Field


class StrictLineartFacts(BaseModel):
    framing: str = Field(description="bust | portrait | half_body | full_body | uncertain")
    hair_style: str = Field(description="확실한 머리 길이/형태, 불확실하면 uncertain")
    expression: str = Field(description="표정, 불확실하면 uncertain")
    visible_items: list[str] = Field(
        default_factory=list,
        description="선화에 명확히 보이는 소품/의상 요소만 (추측 금지)",
    )
    uncertain_areas: list[str] = Field(
        default_factory=list,
        description="흐리거나 잘려서 판별 불가한 부위",
    )


def extract_strict_facts(image_path: str, model: str = "gemma3:4b") -> StrictLineartFacts:
    prompt = (
        "You are a strict line-art auditor. List ONLY what is visibly drawn in the black-and-white line art. "
        "Do NOT guess colors, lighting, backgrounds, lore, or hidden accessories. "
        "If a detail is unclear or cut off, put 'uncertain' or add the area to uncertain_areas."
    )
    resp = ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [str(Path(image_path))],
            }
        ],
        format=StrictLineartFacts.model_json_schema(),
        options={"temperature": 0.0},
    )
    facts = StrictLineartFacts.model_validate_json(resp["message"]["content"])
    facts.visible_items = [x.strip() for x in facts.visible_items if x.strip()][:8]
    return facts