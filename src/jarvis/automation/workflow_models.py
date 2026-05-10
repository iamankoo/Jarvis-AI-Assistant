import uuid
import datetime
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class WorkflowStep(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    action: str
    params: Dict[str, Any] = Field(default_factory=dict)
    requires_confirm: bool = False
    can_undo: bool = False
    status: str = "pending" # pending, running, completed, failed, cancelled
    result: Optional[str] = None
    error: Optional[str] = None

class WorkflowPlan(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    steps: List[WorkflowStep]
    created_at: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)
    status: str = "pending" # pending, running, completed, failed, cancelled

class WorkflowResult(BaseModel):
    plan_id: str
    success: bool
    completed_steps: int
    failed_step: Optional[str] = None
    duration: float = 0.0
