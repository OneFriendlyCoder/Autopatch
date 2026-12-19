"""The one data type every indexing step passes around."""
import hashlib
from typing import Literal, Optional

from pydantic import BaseModel, Field

class Chunk(BaseModel):
    id: str
    file_path: str
    name: str
    kind: Literal["function", "method", "class"]
    parent: Optional[str] = None
    start_line: int
    end_line: int
    signature: str
    header: str
    code: str
    code_hash: str
    # the functions that this chunk calls
    calls: list[str] = Field(default_factory=list)

    @staticmethod
    def make_id(file_path: str, name: str) -> str:
        return hashlib.sha256(f"{file_path}:{name}".encode()).hexdigest()[:16]

    @staticmethod
    def hash_code(code: str) -> str:
        return hashlib.sha256(code.encode()).hexdigest()

    def embed_text(self) -> str:
        return f"{self.name} {self.signature} {self.header} {self.code}"
