from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message to send to the agent")
    session_id: str = Field(default="default", description="Conversation session id")


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    used_tool: bool
