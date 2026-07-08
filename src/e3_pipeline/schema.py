from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class NormalizedIncident(BaseModel):
    incident_id: str
    incident_text: str = ""
    veris_actor: List[str] = Field(default_factory=list)
    veris_action: List[str] = Field(default_factory=list)
    veris_asset: List[str] = Field(default_factory=list)
    veris_attribute: List[str] = Field(default_factory=list)
    year: str = ""
    source_file: str = ""


class LLMMappingResult(BaseModel):
    incident_id: str
    predicted_attack_ids: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    justification: str
    matched_veris_fields: List[str] = Field(default_factory=list)
