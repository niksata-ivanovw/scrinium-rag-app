from typing import List, Literal

from pydantic import BaseModel


class SuggestedQuestionItem(BaseModel):
    question: str
    document_id: int  # the document the question was written from


class SuggestionsResponse(BaseModel):
    # ready: questions has 1 to 3 items; no_documents: nothing indexed yet;
    # unavailable: the model could not write any (e.g. Ollama is not running)
    status: Literal["ready", "no_documents", "unavailable"]
    questions: List[SuggestedQuestionItem] = []
