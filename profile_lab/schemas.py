from pydantic import BaseModel, Field


class LineartAnalysis(BaseModel):
    subject: str = Field(description="캐릭터 기본 인상 및 구도")
    lineart_features: list[str] = Field(description="헤어, 눈, 의상, 표정 등 선화 특징")
    suggested_palette: dict[str, str] = Field(description="hair, eyes, outfit, background 색 제안")
    coloring_style: str = Field(description="추천 채색 스타일")
    t2i_prompt_en: str = Field(description="ControlNet/Img2Img용 영어 프롬프트")
    negative_prompt_en: str = Field(description="영어 네거티브 프롬프트")


class RunManifest(BaseModel):
    run_id: str
    config_path: str
    input_image: str
    caption_model: str
    temperature: float
    generator_enabled: bool
    generator_type: str | None = None
    base_model: str | None = None
    controlnet_model: str | None = None
    seed: int | None = None
    elapsed_caption_sec: float
    elapsed_gen_sec: float | None = None
    elapsed_total_sec: float