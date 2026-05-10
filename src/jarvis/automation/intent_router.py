from enum import Enum
import logging
from typing import Callable, Awaitable, Any

logger = logging.getLogger(__name__)

class SafetyLevel(Enum):
    SAFE = 1
    CONFIRM_REQUIRED = 2
    DANGEROUS = 3

class IntentRouter:
    def __init__(self):
        # Maps string regex patterns to handler tuple (Callable, SafetyLevel)
        self._routes: list[tuple[str, Callable[..., Awaitable[Any]], SafetyLevel]] = []

    def register(self, pattern: str, safety: SafetyLevel = SafetyLevel.SAFE):
        def decorator(func: Callable[..., Awaitable[Any]]):
            self._routes.append((pattern, func, safety))
            return func
        return decorator

    async def route(self, action: str, target: str | None, confirmation_state: bool = False) -> str:
        """
        Routes the action to the correct handler.
        If action is CONFIRM_REQUIRED or DANGEROUS and confirmation_state is False, it returns a prompt for confirmation.
        """
        if not action:
            return "I am not sure what you want me to do."

        for pattern, handler, safety in self._routes:
            if pattern == action:
                if safety in (SafetyLevel.CONFIRM_REQUIRED, SafetyLevel.DANGEROUS) and not confirmation_state:
                    logger.warning(f"Action {action} blocked, awaiting confirmation.")
                    return "This action requires confirmation. Are you sure you want to proceed?"
                
                try:
                    logger.info(f"Executing {action} on {target}")
                    return await handler(target)
                except Exception as e:
                    logger.error(f"Execution failed for {action}: {e}")
                    return f"I encountered an error while trying to {action}."
        
        return "I don't know how to do that yet. Please ask for clarification."
