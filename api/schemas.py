
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any

BlurType = Literal["mosaic", "gaussian", "black"]

class BlurConfig(BaseModel):
    type: BlurType = "mosaic"
    strength: int = 12  # mosaic tile size or gaussian sigma

class Options(BaseModel):
    targets: List[Literal["face","plate"]] = ["face","plate"]
    blur: BlurConfig = BlurConfig()
    margin_ratio: float = Field(0.12, ge=0.0, le=1.0)
    downscale_to: int = Field(720, ge=64)
    detect_every: int = Field(2, ge=1)
    smoothing_alpha: float = Field(0.6, gt=0.0, le=1.0)
    min_persistence: int = Field(3, ge=1)

class JobStatus(BaseModel):
    job_id: str
    status: Literal["waiting","processing","done","failed"]
    progress: float = 0.0
    message: Optional[str] = None
    metrics: Dict[str, Any] = {}
    result_url: Optional[str] = None
