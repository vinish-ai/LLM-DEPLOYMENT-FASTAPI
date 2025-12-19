from pydantic import BaseModel

class TextInput(BaseModel):
    text: str

class ClassificationOutput(BaseModel):
    label: str
    score: float