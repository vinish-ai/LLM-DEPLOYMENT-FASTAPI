from pydantic import BaseModel
from typing import List

class TextInput(BaseModel):
    text: str

class EmbeddingOutput(BaseModel):
    embedding: List[float]
    dimensions: int