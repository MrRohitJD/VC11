"""FastAPI routes for LangChain-native Gmail RAG and AI Assistant.

Provides:
- POST /api/rag/chat: Run 10-pattern Gmail AI Assistant with citations and tool reasoning
- POST /api/rag/index: Trigger incremental PostgreSQL pgvector indexing for user emails
- GET  /api/rag/status: Diagnostic overview of PostgreSQL vector and metadata sync status
- GET  /api/rag/sessions: User conversational sessions list
- GET  /api/rag/sessions/{id}: Message history and citation logs for a session
- DELETE /api/rag/sessions/{id}: Delete a chat session
- GET  /api/rag/approvals: List human-in-the-loop pending email draft approvals
- POST /api/rag/approvals/{id}/approve: Grant human authorization to send email
- POST /api/rag/approvals/{id}/reject: Reject drafted email
- GET  /api/rag/sources/{id}: Detailed email view for cited sources
"""

from __future__ import annotations
from app.services.ai_budget import check_ai_budget, estimate_tokens, log_ai_usage
from app.services.concurrency_manager import acquire_operation_lease
from app.services.ip_trust import digest_ip, extract_client_ip
from app.services.visitor_service import get_visitor_id, visitor_hash

import logging
import json
from queue import Queue, Empty
from contextvars import copy_context
from threading import Thread, Event
from datetime import datetime, timezone
from email.utils import parseaddr
from time import perf_counter
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.database.connection import get_db, SessionLocal
from app.services.chat_quota import reserve_chat_request
from app.services.gmail_service import normalize_recipient_header, send_gmail_message
from app.rag.activity import activity_context
from app.models.email import Email, EmailLabel, GmailAccount, Label, User
from app.models.rag import (
    Attachment,
    ChatMessage,
    ChatRetrieval,
    ChatSession,
    EmailChunk,
    EmailEmbedding,
    EmailSendApproval,
)
from app.rag.graph_agent import default_assistant
from app.rag.graph_agent import LangGraphMailboxAssistant
from app.rag.agent import GmailAIAssistant
from app.rag.chains import generate_answer_ui, personal_chat_model
from app.rag.preprocessing import clean_email_text
from app.rag.query_constraints import mailbox_time_context
from app.rag.indexing import default_pipeline
from app.rag.memory import list_user_sessions
from app.rag.vectorstore import default_vectorstore
from app.rag.retrieval import normalize_key_points
from app.core.config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag", tags=["rag"])


# ---------------------------------------------------------------------------
# Authentication Helper with Development Fallback
# ---------------------------------------------------------------------------
def get_user_for_rag(request: Request, db: Session = Depends(get_db)) -> User:
    """Never substitute another account when a session is absent or invalid."""
    return get_current_user(request, db)


# ---------------------------------------------------------------------------
# Request & Response Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    query: str = Field(..., description="User question or instruction")
    session_id: Optional[str] = Field(None, description="Optional existing session UUID")
    top_k: int = Field(5, ge=1, le=8, description="Number of source citations to retrieve")
    filter_dict: Optional[Dict[str, Any]] = Field(None, description="Optional metadata filters")
    sender: Optional[str] = Field(None, description="Filter by sender email or domain")
    label: Optional[str] = Field(None, description="Filter by label or category")
    is_read: Optional[bool] = Field(None, description="Filter by read status")
    thread_id: Optional[str] = Field(None, description="Filter by thread ID")
    use_multi_query: Optional[bool] = Field(None, description="None selects automatically; true/false overrides query expansion")
    use_gmail_mcp: Optional[bool] = Field(None, description="Whether to include Gmail MCP live mailbox discovery")


class CitationItem(BaseModel):
    email_id: str
    subject: str
    sender: str
    date: str
    snippet: str
    score: float
    key_points: List[str] = Field(default_factory=list, description="Key points extracted from email as single-sentence bullets")


class ChatResponse(BaseModel):
    answer: str
    presentation: Optional[Dict[str, Any]] = None
    intent: str
    citations: List[CitationItem]
    steps: List[Dict[str, Any]]
    plan: Optional[List[str]] = None
    approval_required: bool = False
    approval_id: Optional[str] = None
    approval_preview: Optional[Dict[str, Any]] = None
    session_id: str
    message_id: str
    key_points: List[str] = Field(default_factory=list, description="Extracted key points based on user query in single-sentence bullets")
    search_plan: Optional[Dict[str, Any]] = None
    trace_id: Optional[str] = None
    trace_url: Optional[str] = None
    tracing_enabled: bool = False
    duration_ms: Optional[int] = None


class IndexRequest(BaseModel):
    batch_size: Optional[int] = Field(None, ge=1, le=500, description="Maximum emails to process (capped at 500)")
    full_reindex: bool = Field(False, description="Whether to reprocess all emails")
    sync_wait: bool = Field(False, description="Whether to wait synchronously for batch completion")


class ApprovalActionResponse(BaseModel):
    approval_id: str
    status: str
    message: str


class ApprovalDraftUpdate(BaseModel):
    """Editable fields for a pending outbound draft.

    Updates are accepted only while the approval is still PENDING. The final
    approval request applies the same validation immediately before delivery,
    so the user reviews and authorizes the exact bytes that are sent.
    """

    recipient_email: str = Field(..., min_length=3, max_length=320)
    cc: str = Field("", max_length=5000)
    bcc: str = Field("", max_length=5000)
    subject: str = Field("", max_length=998)
    draft_body: str = Field(..., max_length=100_000)


def _validated_draft_values(body: ApprovalDraftUpdate) -> tuple[str, str, str, str, str]:
    try:
        recipient = normalize_recipient_header(body.recipient_email, "recipient", required=True)
        cc = normalize_recipient_header(body.cc, "Cc")
        bcc = normalize_recipient_header(body.bcc, "Bcc")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    subject = body.subject.strip()
    draft_body = body.draft_body.strip()
    if not draft_body:
        raise HTTPException(status_code=422, detail="The email body cannot be empty.")
    return recipient, cc, bcc, subject, draft_body


def _find_user_approval(db: Session, approval_id: str, user: User) -> EmailSendApproval:
    try:
        a_uuid = UUID(approval_id.strip())
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid approval UUID.")

    approval = db.scalar(
        select(EmailSendApproval).where(
            EmailSendApproval.id == a_uuid,
            EmailSendApproval.user_id == user.id,
        )
    )
    if not approval:
        raise HTTPException(status_code=404, detail="Approval request not found.")
    return approval


def _apply_draft_update(approval: EmailSendApproval, body: ApprovalDraftUpdate) -> None:
    recipient, cc, bcc, subject, draft_body = _validated_draft_values(body)
    approval.recipient_email = recipient
    approval.cc = cc or None
    approval.bcc = bcc or None
    approval.subject = subject
    approval.draft_body = draft_body


def _ensure_outbound_mail_enabled(user: User) -> None:
    """Keep the public demo assistant strictly read-only."""
    if user.is_demo:
        raise HTTPException(status_code=403, detail="Outbound email is disabled for the demo account.")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/chat", response_model=ChatResponse)
def chat_with_assistant(
    body: ChatRequest,
    request: Request,
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
    x_timezone: Optional[str] = Header(None, alias="X-Timezone"),
):
    """Execute grounded question answering or agent execution for the user's emails."""
    if not body.query or not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    check_ai_budget(db, user, request, body.query.strip())
    lease = reserve_chat_request(db, request, user)
    try:
        return _run_chat(body, user, db, x_timezone)
    finally:
        lease.release()


def _run_chat(body: ChatRequest, user: User, db: Session, x_timezone: Optional[str]) -> ChatResponse:
    started = perf_counter()
    try:
        f_dict = dict(body.filter_dict or {})
        if body.sender:
            f_dict["sender"] = body.sender
        if body.label:
            f_dict["label"] = body.label
        if body.is_read is not None:
            f_dict["is_read"] = body.is_read
        if body.thread_id:
            f_dict["thread_id"] = body.thread_id

        with mailbox_time_context(x_timezone):
            own_model = personal_chat_model()
            assistant = (LangGraphMailboxAssistant(model=own_model)
                         if own_model is not None and isinstance(default_assistant, LangGraphMailboxAssistant)
                         else GmailAIAssistant(model=own_model) if own_model is not None
                         else default_assistant)
            agent_res = assistant.run(
                query=body.query.strip(),
                db=db,
                user_id=user.id,
                session_id=body.session_id,
                top_k=body.top_k,
                filter_dict=f_dict if f_dict else None,
                use_multi_query=body.use_multi_query,
                use_gmail_mcp=body.use_gmail_mcp,
            )

        # The graph may synthesize a final answer after its RAG tool call and
        # discard the tool's presentation. Design from the actual final answer.
        if (agent_res.citations and agent_res.answer and not agent_res.approval_required
                and not (isinstance(agent_res.presentation, dict) and agent_res.presentation.get("html"))):
            try:
                designed_ui = generate_answer_ui(
                    assistant.model, body.query.strip(), agent_res.answer, agent_res.citations,
                )
                if designed_ui:
                    agent_res.presentation = designed_ui
                    if agent_res.message_id and agent_res.session_id:
                        message = db.get(ChatMessage, UUID(agent_res.message_id))
                        if message and message.chat_session_id == UUID(agent_res.session_id):
                            message.presentation = designed_ui
                            db.commit()
            except Exception as exc:
                db.rollback()
                logger.warning("Final answer UI generation failed: %s", type(exc).__name__)

        citation_items = [
            CitationItem(
                email_id=str(c.email_id),
                subject=c.subject,
                sender=c.sender,
                date=c.date,
                snippet=c.snippet,
                score=round(c.score, 4),
                key_points=normalize_key_points(getattr(c, "key_points", []) or []),
            )
            for c in agent_res.citations
        ]

        # Extract unique single-sentence key points across all retrieved citations
        extracted_key_points: List[str] = []
        seen_kp = set()
        for c in agent_res.citations:
            for kp in (getattr(c, "key_points", []) or []):
                normalized = normalize_key_points([kp], max_points=1)
                if not normalized:
                    continue
                kp = normalized[0]
                norm_kp = kp.strip().lower()
                if norm_kp and norm_kp not in seen_kp:
                    seen_kp.add(norm_kp)
                    extracted_key_points.append(kp)

        # Fallback if citations had snippets but no explicit key points
        if not extracted_key_points and agent_res.citations:
            for c in agent_res.citations:
                bullets = normalize_key_points([c.snippet], max_points=2)
                for b in bullets:
                    norm_b = b.strip().lower()
                    if norm_b and norm_b not in seen_kp:
                        seen_kp.add(norm_b)
                        extracted_key_points.append(b)

        # Record AI token and cost metrics
        try:
            p_tok = estimate_tokens(body.query)
            completion_text = agent_res.answer
            presentation = getattr(agent_res, "presentation", None)
            if presentation:
                completion_text += json.dumps(presentation, ensure_ascii=False)
            c_tok = estimate_tokens(completion_text)
            vid = getattr(user, "_visitor_id", None)
            v_h = visitor_hash(vid) if vid else None
            log_ai_usage(
                db=db,
                operation_type="chat",
                model_name=getattr(settings, "developer_openai_model", "gpt-4.1-mini"),
                provider="azure_openai",
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                ip_hash=getattr(user, "_ip_hash", "internal"),
                user_id=user.id if not user.is_demo else None,
                visitor_hash_val=v_h,
            )
        except Exception as _ai_log_exc:
            logger.warning("Could not persist AI usage log: %s", _ai_log_exc)

        return ChatResponse(
            answer=agent_res.answer,
            presentation=getattr(agent_res, "presentation", None),
            intent=agent_res.intent,
            citations=citation_items,
            steps=agent_res.steps,
            plan=agent_res.plan,
            approval_required=agent_res.approval_required,
            approval_id=agent_res.approval_id,
            approval_preview=agent_res.approval_preview,
            session_id=agent_res.session_id or "",
            message_id=agent_res.message_id or "",
            key_points=extracted_key_points,
            search_plan=getattr(agent_res, "search_plan", None),
            trace_id=getattr(agent_res, "trace_id", None),
            trace_url=getattr(agent_res, "trace_url", None),
            tracing_enabled=getattr(agent_res, "tracing_enabled", False),
            duration_ms=round((perf_counter() - started) * 1000),
        )
    except Exception as exc:
        logger.exception("RAG assistant execution error (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your request. Please try again.",
        )


@router.post("/chat/stream")
def stream_chat(
    body: ChatRequest,
    request: Request,
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
    x_timezone: Optional[str] = Header(None, alias="X-Timezone"),
):
    """Stream observable progress and one final response; never stream reasoning."""
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    check_ai_budget(db, user, request, body.query.strip())
    lease = reserve_chat_request(db, request, user)
    user_id = user.id
    events = Queue()
    disconnected = Event()

    def publish(step):
        if not disconnected.is_set():
            events.put(("activity", step))

    def work():
        try:
            # A SQLAlchemy session belongs to one worker, not the request thread.
            with SessionLocal() as db:
                scoped_user = db.get(User, user_id)
                if scoped_user is None:
                    raise ValueError("User session is unavailable")
                with activity_context(publish):
                    response = _run_chat(body, scoped_user, db, x_timezone)
                if not disconnected.is_set():
                    events.put(("result", response.model_dump()))
        except HTTPException as exc:
            logger.warning("Streaming mailbox request failed with HTTP error: %s", exc.detail)
            if not disconnected.is_set():
                events.put(("error", {"message": str(exc.detail)}))
        except Exception as exc:
            # Log the traceback for operators while keeping email content,
            # credentials, and raw exception messages out of the user stream.
            logger.exception("Streaming mailbox request failed (%s)", type(exc).__name__)
            if not disconnected.is_set():
                events.put(("error", {"message": "The mailbox request could not finish. Please try again.",
                                       "error_code": type(exc).__name__}))
        finally:
            lease.release()
            events.put(None)

    def generate():
        try:
            while True:
                try:
                    item = events.get(timeout=15)
                except Empty:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                kind, payload = item
                yield f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        finally:
            disconnected.set()

    # Start work when the request is accepted so a disconnect before the first
    # stream event cannot strand the concurrency lease.
    try:
        context = copy_context()
        Thread(target=lambda: context.run(work), daemon=True).start()
    except Exception:
        lease.release()
        raise

    return StreamingResponse(generate(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
    })


@router.post("/index")
def trigger_rag_indexing(
    request: Request,
    body: IndexRequest = IndexRequest(),
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
):
    """Trigger background incremental indexing or run synchronous batch processing."""
    from app.services.rate_limiter import check_rate_limit
    ip_h = digest_ip(extract_client_ip(request))
    allowed, retry_after, count, limit = check_rate_limit(
        db=db,
        bucket_key=f"rag:index:{user.id}",
        limit=getattr(settings, "rag_index_hourly_limit", 60),
        window_seconds=3600,
        ip_hash=ip_h,
        user_id=user.id,
        endpoint="/api/rag/index",
        http_method="POST",
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"RAG indexing rate limit reached ({limit} operations per hour). Try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    if body.sync_wait:
        try:
            with acquire_operation_lease(db, "rag_index", user.id, user_limit=1, global_limit=2):
                results = default_pipeline.index_user_emails(
                    db=db,
                    user_id=user.id,
                    batch_size=min(body.batch_size or 500, 500),
                    force=body.full_reindex,
                )
            return {
                "status": "success",
                "user_id": str(user.id),
                "results": results,
                "message": (
                    f"Indexing finished: {results['emails_indexed']} indexed, "
                    f"{results['emails_skipped']} skipped, {results['chunks_created']} chunks stored."
                ),
            }
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Indexing error: %s", type(exc).__name__)
            raise HTTPException(status_code=500, detail="Indexing failed. Please try again.")

    from app.services.rag_indexer import default_rag_service
    batch_sz = min(body.batch_size or 100, 500)
    job = default_rag_service.start_indexing_job(user.id, batch_size=batch_sz, force=body.full_reindex)
    return {
        "status": "success",
        "user_id": str(user.id),
        "job_id": job.get("job_id"),
        "job": job,
        "results": {
            "emails_indexed": job.get("emails_processed", 0),
            "emails_skipped": 0,
            "chunks_created": job.get("chunks_generated", 0),
        },
        "message": f"Background indexing started. {job.get('emails_pending', 0)} emails pending.",
    }


@router.get("/index/status")
def get_indexing_job_status(
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
):
    """Return live status and progress metrics for user's RAG indexing job."""
    from app.services.rag_indexer import default_rag_service
    return default_rag_service.get_job_state(user.id, db=db)


@router.post("/index/pause")
def pause_indexing(
    user: User = Depends(get_user_for_rag),
):
    """Pause the user's active background indexing job."""
    from app.services.rag_indexer import default_rag_service
    return default_rag_service.pause_indexing(user.id)


@router.post("/index/resume")
def resume_indexing(
    user: User = Depends(get_user_for_rag),
):
    """Resume the user's paused background indexing job."""
    from app.services.rag_indexer import default_rag_service
    return default_rag_service.resume_indexing(user.id)


@router.post("/index/retry")
def retry_indexing(
    user: User = Depends(get_user_for_rag),
):
    """Retry indexing unindexed or failed emails for the user."""
    from app.services.rag_indexer import default_rag_service
    return default_rag_service.retry_indexing(user.id)


@router.get("/status")
def get_rag_system_status(
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
):
    """Return live status of the PostgreSQL pgvector index, pending approvals, and indexing job."""
    from app.services.rag_indexer import default_rag_service
    vector_count = default_vectorstore.count(user.id)
    job_state = default_rag_service.get_job_state(user.id, db=db)

    total_chunks = db.scalar(
        select(func.count(EmailChunk.id))
        .join(Email, Email.id == EmailChunk.email_id)
        .join(GmailAccount, GmailAccount.id == Email.gmail_account_id)
        .where(GmailAccount.user_id == user.id)
    ) or 0

    total_embeddings_indexed = db.scalar(
        select(func.count(EmailEmbedding.id))
        .join(EmailChunk, EmailChunk.id == EmailEmbedding.chunk_id)
        .join(Email, Email.id == EmailChunk.email_id)
        .join(GmailAccount, GmailAccount.id == Email.gmail_account_id)
        .where(GmailAccount.user_id == user.id, EmailEmbedding.status == "INDEXED")
    ) or 0

    pending_approvals = db.scalar(
        select(func.count(EmailSendApproval.id))
        .where(EmailSendApproval.user_id == user.id, EmailSendApproval.status == "PENDING")
    ) or 0

    user_email_count = db.scalar(
        select(func.count(Email.id))
        .join(GmailAccount, GmailAccount.id == Email.gmail_account_id)
        .where(GmailAccount.user_id == user.id)
    ) or 0

    return {
        "status": "operational",
        "indexing_job": job_state,
        "vector_store": {
            "collection_name": default_vectorstore.collection_name,
            "backend": settings.vector_backend,
            "total_vectors": vector_count,
        },
        "postgresql": {
            "user_emails": user_email_count,
            "total_chunks": total_chunks,
            "indexed_embeddings": total_embeddings_indexed,
            "indexed_emails": db.scalar(select(func.count(func.distinct(Email.id))).join(EmailChunk, EmailChunk.email_id == Email.id).join(EmailEmbedding, EmailEmbedding.chunk_id == EmailChunk.id).join(GmailAccount, GmailAccount.id == Email.gmail_account_id).where(GmailAccount.user_id == user.id, EmailEmbedding.status == "INDEXED")) or 0,
            "pending_emails": max(0, user_email_count - (db.scalar(select(func.count(func.distinct(Email.id))).join(EmailChunk, EmailChunk.email_id == Email.id).join(EmailEmbedding, EmailEmbedding.chunk_id == EmailChunk.id).join(GmailAccount, GmailAccount.id == Email.gmail_account_id).where(GmailAccount.user_id == user.id, EmailEmbedding.status == "INDEXED")) or 0)),
            "pending_approvals": pending_approvals,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/sessions")
def get_chat_sessions(
    limit: int = 20,
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
):
    """List recent conversation sessions for the current user."""
    return list_user_sessions(db, user.id, limit=limit)


@router.get("/sessions/{session_id}")
def get_session_details(
    session_id: str,
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
):
    """Retrieve full message history and citations for a specific chat session."""
    try:
        s_uuid = UUID(session_id.strip())
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid session UUID format.")

    session_rec = db.scalar(
        select(ChatSession).where(
            ChatSession.id == s_uuid,
            ChatSession.user_id == user.id,
        )
    )
    if not session_rec:
        raise HTTPException(status_code=404, detail="Chat session not found.")

    messages = db.scalars(
        select(ChatMessage)
        .where(ChatMessage.chat_session_id == s_uuid)
        .order_by(ChatMessage.created_at.asc())
    ).all()

    serialized_messages = []
    for msg in messages:
        # Load citation chunks linked to this message
        retrievals = db.scalars(
            select(ChatRetrieval)
            .where(ChatRetrieval.chat_message_id == msg.id)
            .order_by(ChatRetrieval.retrieval_rank.asc())
        ).all()

        cits = []
        for r in retrievals:
            chunk = r.chunk
            if chunk and chunk.email:
                cits.append({
                    "email_id": str(chunk.email.id),
                    "subject": chunk.email.subject or "",
                    "sender": chunk.email.from_email or "",
                    "date": chunk.email.received_at.isoformat() if chunk.email.received_at else "",
                    "snippet": chunk.chunk_text[:200],
                    "score": round(r.similarity_score or 0.0, 4),
                })

        serialized_messages.append({
            "id": str(msg.id),
            "role": msg.role,
            "content": msg.content,
            "presentation": msg.presentation,
            "created_at": msg.created_at.isoformat() if msg.created_at else "",
            "citations": cits,
        })

    return {
        "id": str(session_rec.id),
        "title": session_rec.title or "Untitled Conversation",
        "created_at": session_rec.created_at.isoformat() if session_rec.created_at else "",
        "updated_at": session_rec.updated_at.isoformat() if session_rec.updated_at else "",
        "messages": serialized_messages,
    }


@router.delete("/sessions/{session_id}")
def delete_chat_session(
    session_id: str,
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
):
    """Delete a chat session and associated messages."""
    try:
        s_uuid = UUID(session_id.strip())
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid session UUID.")

    session_rec = db.scalar(
        select(ChatSession).where(
            ChatSession.id == s_uuid,
            ChatSession.user_id == user.id,
        )
    )
    if not session_rec:
        raise HTTPException(status_code=404, detail="Chat session not found.")

    db.delete(session_rec)
    db.commit()
    return {"status": "deleted", "session_id": str(s_uuid)}


@router.get("/approvals")
def get_approvals(
    status_filter: Optional[str] = None,
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
):
    """List pending or historical email send approvals (Human-in-the-Loop)."""
    query = select(EmailSendApproval).where(EmailSendApproval.user_id == user.id)
    if status_filter:
        query = query.where(EmailSendApproval.status == status_filter.upper())
    query = query.order_by(desc(EmailSendApproval.created_at))

    approvals = db.scalars(query).all()
    return [
        {
            "id": str(a.id),
            "recipient_email": a.recipient_email,
            "cc": a.cc or "",
            "bcc": a.bcc or "",
            "subject": a.subject or "",
            "draft_body": a.draft_body,
            "status": a.status,
            "created_at": a.created_at.isoformat() if a.created_at else "",
            "approved_at": a.approved_at.isoformat() if a.approved_at else None,
                "scheduled_for": a.scheduled_for.isoformat() if a.scheduled_for else None,
            "sent_at": a.sent_at.isoformat() if a.sent_at else None,
                "delivery_message_id": a.delivery_message_id,
        }
        for a in approvals
    ]


@router.patch("/approvals/{approval_id}", response_model=ApprovalActionResponse)
def update_email_draft(
    approval_id: str,
    body: ApprovalDraftUpdate,
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
):
    """Save edits to a draft without granting delivery approval."""
    approval = _find_user_approval(db, approval_id, user)
    if approval.status != "PENDING":
        raise HTTPException(status_code=400, detail=f"Draft cannot be edited from status '{approval.status}'.")
    _apply_draft_update(approval, body)
    db.commit()
    return ApprovalActionResponse(
        approval_id=str(approval.id),
        status=approval.status,
        message="Draft changes saved. Delivery still requires explicit approval.",
    )


@router.post("/approvals/{approval_id}/approve", response_model=ApprovalActionResponse)
def approve_email_send(
    approval_id: str,
    body: ApprovalDraftUpdate | None = None,
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
):
    """Explicit human approval to authorize sending drafted email."""
    _ensure_outbound_mail_enabled(user)
    approval = _find_user_approval(db, approval_id, user)

    if approval.status != "PENDING":
        raise HTTPException(status_code=400, detail=f"Draft cannot be approved from status '{approval.status}'.")

    # The review window may edit all outbound fields. Apply those edits before
    # changing status or calling Gmail so the approved record is the one sent.
    if body is not None:
        _apply_draft_update(approval, body)
    approval.status = "APPROVED"
    approval.approved_at = datetime.now(timezone.utc)

    # Scheduled approvals are queued only after this explicit confirmation;
    # the background worker performs delivery at the requested time.
    if approval.scheduled_for:
        approval.status = "SCHEDULED"
        db.commit()
        return ApprovalActionResponse(
            approval_id=str(approval.id),
            status="SCHEDULED",
            message=f"Email to {approval.recipient_email} scheduled for {approval.scheduled_for.isoformat()}.",
        )

    db.commit()
    try:
        delivery = send_gmail_message(
            db,
            user,
            approval.recipient_email,
            approval.subject,
            approval.draft_body,
            approval.cc,
            approval.bcc,
        )
    except Exception as exc:
        # A delivery failure must remain retryable; approval alone is not
        # evidence that Gmail accepted the message.
        approval.status = "PENDING"
        db.commit()
        logger.warning("Approved Gmail delivery failed for %s: %s", approval.id, type(exc).__name__)
        raise HTTPException(status_code=502, detail="Email was approved but could not be delivered. Please retry.") from exc

    approval.status = "SENT"
    approval.sent_at = datetime.now(timezone.utc)
    approval.delivery_message_id = delivery.get("id") if isinstance(delivery, dict) else None

    try:
        account = db.scalar(select(GmailAccount).where(GmailAccount.user_id == user.id))
        if account:
            sent_label = db.scalar(
                select(Label).where(Label.gmail_account_id == account.id, Label.label_id == "SENT")
            )
            if not sent_label:
                sent_label = Label(gmail_account_id=account.id, label_id="SENT", name="SENT", type="system")
                db.add(sent_label)
                db.flush()
            msg_id = approval.delivery_message_id or f"sent-{approval.id}"
            sent_email = Email(
                gmail_account_id=account.id,
                gmail_message_id=msg_id,
                from_email=account.email,
                to_email=approval.recipient_email,
                cc=approval.cc,
                bcc=approval.bcc,
                subject=approval.subject,
                snippet=(approval.draft_body or "")[:160],
                body=approval.draft_body,
                received_at=approval.sent_at,
                is_read=True,
            )
            db.add(sent_email)
            db.flush()
            db.add(EmailLabel(email_id=sent_email.id, label_id=sent_label.id, gmail_account_id=account.id))
    except Exception:
        logger.warning("Failed to record sent email locally for approval %s", approval.id, exc_info=True)
    db.commit()

    return ApprovalActionResponse(
        approval_id=str(approval.id),
        status="SENT",
        message=f"Email sent successfully to {approval.recipient_email}.",
    )


@router.post("/approvals/{approval_id}/reject", response_model=ApprovalActionResponse)
def reject_email_send(
    approval_id: str,
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
):
    """Explicit human rejection to cancel drafted email."""
    approval = _find_user_approval(db, approval_id, user)

    if approval.status != "PENDING":
        raise HTTPException(status_code=400, detail=f"Draft cannot be discarded from status '{approval.status}'.")

    approval.status = "REJECTED"
    db.commit()

    return ApprovalActionResponse(
        approval_id=str(approval.id),
        status="REJECTED",
        message=f"Draft email to {approval.recipient_email} rejected.",
    )


@router.get("/sources/{email_id}")
def get_source_email_details(
    email_id: str,
    user: User = Depends(get_user_for_rag),
    db: Session = Depends(get_db),
):
    """Fetch full email content and metadata for citation inspector."""
    try:
        e_uuid = UUID(email_id.strip())
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid email UUID.")

    email = db.scalar(
        select(Email)
        .join(GmailAccount, GmailAccount.id == Email.gmail_account_id)
        .where(Email.id == e_uuid, GmailAccount.user_id == user.id)
    )
    if not email:
        raise HTTPException(status_code=404, detail="Source email not found.")

    attachments = db.scalars(
        select(Attachment).where(Attachment.email_id == email.id)
    ).all()

    sender_name, sender_address = parseaddr(email.from_email or "")
    received_at = email.received_at
    if received_at and received_at.tzinfo is None:
        received_at = received_at.replace(tzinfo=timezone.utc)

    return {
        "id": str(email.id),
        "subject": email.subject or "",
        "from": email.from_email or "",
        "from_email": sender_address or email.from_email or "",
        "sender_name": email.sender_name or sender_name,
        "to": email.to_email or "",
        "cc": email.cc or "",
        "bcc": email.bcc or "",
        "date": received_at.isoformat() if received_at else None,
        "received_at": received_at.isoformat() if received_at else None,
        "snippet": email.snippet or "",
        "body": clean_email_text(email.body, email.body_html, remove_quotes=False, remove_signatures=False),
        "body_html": email.body_html or "",
        "is_read": email.is_read,
        "attachments": [
            {
                "id": str(a.id),
                "filename": a.filename,
                "mime_type": a.mime_type,
                "size_bytes": a.file_size_bytes,
                "extraction_status": a.extraction_status,
            }
            for a in attachments
        ],
    }
