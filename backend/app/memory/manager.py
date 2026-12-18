import re
from sqlalchemy.orm import Session

from backend.app.memory.history import get_recent_messages

_VERIFICATION_NOTICE_RE = re.compile(
    r"\n*>\s*⚠️?\s*\*{0,2}Verification Notice:.*?(?:\*{2}|$)",
    flags=re.IGNORECASE,
)


def strip_verification_notices(content: str) -> str:
    """Remove appended guardrail Verification Notice blockquotes from history text."""
    return _VERIFICATION_NOTICE_RE.sub("", content).strip()


class ConversationMemoryManager:
    """Manage conversation history for the RAG pipeline."""
    def __init__(self, history_limit: int = 10):
        if history_limit <= 0:
            raise ValueError("History limit must be positive.")
        
        self.history_limit = history_limit
    
    def load_history(
        self,
        db: Session,
        conversation_id: int,
        user_id: int
    ) -> list[dict[str, str]]:
        # Load recent conversation messages from PostgreSQL, stripping UI verification notices.
        messages = get_recent_messages(
            db = db,
            conversation_id = conversation_id,
            user_id = user_id,
            limit = self.history_limit
        )
        return [
            {
                "role": msg["role"],
                "content": (
                    strip_verification_notices(msg["content"])
                    if msg.get("role") == "assistant"
                    else msg["content"]
                ),
            }
            for msg in messages
        ]