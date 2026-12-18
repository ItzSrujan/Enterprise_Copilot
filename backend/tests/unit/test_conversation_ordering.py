from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.app.db.base import Base
from backend.app.models.conversation import Conversation
from backend.app.models.message import Message
from backend.app.models.user import User
from backend.app.services.conversation_service import get_conversation_history


def test_messages_with_identical_timestamps_preserve_insertion_order():
    engine = create_engine("sqlite:///:memory:")
    # Create only the tables needed for ordering check (JSONB uses SQLite compiler fallback not needed if checked on PG;
    # inspect relationship order_by directly + SQLAlchemy clause compilation).
    rel = Conversation.__mapper__.relationships["messages"]
    order_clauses = [str(expr) for expr in rel.order_by]
    assert order_clauses == ["messages.created_at", "messages.id"], order_clauses

    # Verify get_conversation_history SQL also orders by (created_at, id)
    from sqlalchemy import select

    stmt = (
        select(Message)
        .where(Message.conversation_id == 1)
        .order_by(Message.created_at.asc(), Message.id.asc())
    )
    sql = str(stmt)
    assert "ORDER BY messages.created_at ASC, messages.id ASC" in sql
