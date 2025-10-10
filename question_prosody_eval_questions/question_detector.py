import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class QuestionType(Enum):
    """Types of questions for prosodic analysis."""
    YES_NO = "yes_no"           # Questions expecting yes/no answer
    WH_QUESTION = "wh"          # Questions starting with wh-words
    TAG_QUESTION = "tag"        # Questions with tag at end
    UNKNOWN = "unknown"         # Could not classify


@dataclass
class QuestionInfo:
    """Information about a detected question."""
    text: str
    question_type: QuestionType
    start_char: int
    end_char: int
    wh_word: Optional[str] = None
    confidence: float = 1.0

