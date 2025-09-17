
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any

BlurType = Literal["mosaic", "gaussian", "black"]

class BlurConfig(BaseModel):
    type: BlurType = "mosaic"
    strength: int = 12  # mosaic tile size or gaussian sigma

class Options(BaseModel):
    targets: List[Literal["face","plate"]] = ["face","plate"]
    blur: BlurConfig = BlurConfig()
    margin_ratio: float = 0.12

class JobStatus(BaseModel):
    job_id: str
    status: Literal["waiting","processing","done","failed"]
    progress: float = 0.0
    message: Optional[str] = None
    metrics: Dict[str, Any] = {}
    result_url: Optional[str] = None
