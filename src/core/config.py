from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    patch_grid_size: int = 8
    embed_dim: int = 128
    use_int8_quantization: bool = True
    crop_padding_ratio: float = 0.12
    min_maxsim_confidence: float = 0.18
    max_pdf_pages: int = 50
    max_pdf_bytes: int = 15_000_000
    render_dpi: int = 120
    highres_crop_dpi: int = 180
    vlm_backend: str = "grounded_local"
    colqwen_model_id: str = "vidore/colqwen2-v1.0"
    qwen_vlm_model_id: str = "Qwen/Qwen2-VL-2B-Instruct"


settings = Settings()
