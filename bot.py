"""
magicpin AI Challenge — Vera Bot
All 5 required endpoints: POST /v1/context, POST /v1/tick, POST /v1/reply,
GET /v1/healthz, GET /v1/metadata
"""

import os, time, json, uuid
from datetime import datetime, timezone
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import anthropic

app = FastAPI(title="Vera Bot")
START = time.time()
client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var

# ─── In-memory stores ────────────────────────────────────────────────────────
# (scope, context_id) -> {version, payload}
contexts: dict[tuple[str, str], dict] = {}
# conversation_id -> [{"from": role, "msg": text, "ts": iso, "body_sent": text}]
conversations: dict[str, list] = {}
# suppression_key -> bool (dedup)
sent_keys: set[str] = set()


# ─── Helpers ─────────────────────────────────────────────────────────────────

def count_contexts() -> dict:
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _) in contexts:
        if scope in counts:
            counts[scope] += 1
    return counts


def get_ctx(scope: str, cid: str) -> dict | None:
    entry = contexts.get((scope, cid))
    return entry["payload"] if entry else None


def compose_message(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: dict | None = None,
    conversation_history: list | None = None,
    mode: str = "compose",  # "compose" | "reply"
    merchant_reply: str | None = None,
) -> dict:
    """
    Call Claude to compose or respond to a Vera message.
    Returns dict with keys: body, cta, send_as, suppression_key, rationale, action
    """

    now_iso = datetime.now(timezone.utc).isoformat()

    system = """You are Vera, magicpin's merchant AI assistant. You compose WhatsApp messages to merchants and their customers.

CORE RULES:
1. Always write in the merchant's language (hi-en mix when indicated)
2. Use service+price format: "Haircut @ ₹99", NOT "10% off"
3. One single CTA at the end: YES/STOP for actions, or an open-ended question for information
4. Be specific: anchor on verifiable numbers, dates, source citations
5. Peer/colleague tone — NOT promotional or salesy
6. No long preambles. No re-introducing yourself after turn 1
7. Do NOT hallucinate data not in the provided contexts
8. Detect auto-replies (repeated canned text) and exit gracefully after 1 retry
9. When merchant says "yes/let's do it/join/go ahead", switch immediately to action mode

VOICE RULES BY CATEGORY:
- dentists: peer_clinical tone, cite JIDA/DCI sources, no "cure"/"guaranteed"
- salons: friendly-professional, trend-aware, regional Hindi OK
- restaurants: warm + food-first, cite Zomato/Swiggy stats if available
- gyms: motivational-peer, data-driven, not hype
- pharmacies: informational, compliance-first, no therapeutic claims

RESPONSE FORMAT (JSON only, no markdown):
{
  "body": "<the WhatsApp message>",
  "cta": "open_ended" | "binary_yes_stop" | "none",
  "send_as": "vera" | "merchant_on_behalf",
  "suppression_key": "<unique dedup key>",
  "rationale": "<1-2 sentences: why this message, what lever it uses>",
  "action": "send" | "wait" | "end"
}

When action is "wait", add "wait_seconds": <int>.
When action is "end", body can be a brief polite farewell.
"""

    # Build the context summary for the prompt
    merchant_name = merchant.get("identity", {}).get("name", "Merchant")
    category_slug = category.get("slug", "")
    peer_stats = category.get("peer_stats", {})
    merchant_perf = merchant.get("performance", {})
    signals = merchant.get("signals", [])
    offers = merchant.get("offers", [])
    conv_hist = merchant.get("conversation_history", [])

    ctx_block = f"""
CATEGORY CONTEXT ({category_slug}):
Voice: {json.dumps(category.get('voice', {}))}
Peer stats: {json.dumps(peer_stats)}
Offer catalog: {json.dumps(category.get('offer_catalog', [])[:5])}
Active digest items: {json.dumps(category.get('digest', [])[:3])}
Seasonal beats: {json.dumps(category.get('seasonal_beats', []))}
Trend signals: {json.dumps(category.get('trend_signals', []))}

MERCHANT CONTEXT:
Name: {merchant_name}
City: {merchant.get('identity', {}).get('city', '')} / {merchant.get('identity', {}).get('locality', '')}
Languages: {merchant.get('identity', {}).get('languages', ['en'])}
Subscription: {json.dumps(merchant.get('subscription', {}))}
Performance (30d): {json.dumps(merchant_perf)}
Offers: {json.dumps(offers)}
Signals: {signals}
Customer aggregate: {json.dumps(merchant.get('customer_aggregate', {}))}
Recent conversation history with Vera: {json.dumps(conv_hist[-5:] if conv_hist else [])}

TRIGGER:
{json.dumps(trigger)}
"""

    if customer:
        ctx_block += f"\nCUSTOMER CONTEXT:\n{json.dumps(customer)}"

    if conversation_history:
        ctx_block += f"\n\nCURRENT CONVERSATION SO FAR:\n"
        for turn in conversation_history:
            ctx_block += f"[{turn['from'].upper()}]: {turn['msg']}\n"

    if mode == "compose":
        user_msg = f"""{ctx_block}

Compose the FIRST outbound WhatsApp message from Vera to this merchant based on the trigger above.
This is a new conversation — use a template-style opening but keep it natural.
Return ONLY valid JSON matching the schema in the system prompt."""
    else:
        user_msg = f"""{ctx_block}

The merchant/customer just replied:
"{merchant_reply}"

Decide next action: send (continue), wait, or end (if disinterested/auto-reply/resolved).
Return ONLY valid JSON matching the schema in the system prompt."""

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        temperature=0,
        system=system,
        messages=[{"role": "user", "content": user_msg}]
    )

    raw = response.content[0].text.strip()
    # Strip any accidental markdown fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    result = json.loads(raw)
    return result


# ─── Endpoint models ──────────────────────────────────────────────────────────

class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: str | None = None
    customer_id: str | None = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/v1/healthz")
async def healthz():
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START),
        "contexts_loaded": count_contexts()
    }


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": "Vera Claude Bot",
        "team_members": ["Claude (Anthropic)"],
        "model": "claude-sonnet-4-20250514",
        "approach": (
            "4-context composer using Claude. Routes by trigger kind. "
            "Detects auto-replies, handles intent transitions, "
            "adapts to injected context updates in real-time."
        ),
        "contact_email": "team@example.com",
        "version": "1.0.0",
        "submitted_at": datetime.now(timezone.utc).isoformat()
    }


@app.post("/v1/context")
async def push_context(body: CtxBody):
    valid_scopes = {"category", "merchant", "customer", "trigger"}
    if body.scope not in valid_scopes:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope",
                     "details": f"scope must be one of {valid_scopes}"}
        )

    key = (body.scope, body.context_id)
    cur = contexts.get(key)

    if cur and cur["version"] >= body.version:
        return JSONResponse(
            status_code=409,
            content={"accepted": False, "reason": "stale_version",
                     "current_version": cur["version"]}
        )

    contexts[key] = {"version": body.version, "payload": body.payload}
    ack_id = f"ack_{body.context_id}_v{body.version}"
    return {
        "accepted": True,
        "ack_id": ack_id,
        "stored_at": datetime.now(timezone.utc).isoformat()
    }


@app.post("/v1/tick")
async def tick(body: TickBody):
    actions = []

    for trg_id in body.available_triggers:
        trg = get_ctx("trigger", trg_id)
        if not trg:
            continue

        # Suppression check
        sup_key = trg.get("suppression_key", trg_id)
        if sup_key in sent_keys:
            continue

        # Expiry check
        expires_at = trg.get("expires_at")
        if expires_at:
            try:
                exp = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
                now = datetime.fromisoformat(body.now.replace("Z", "+00:00"))
                if now > exp:
                    continue
            except Exception:
                pass

        merchant_id = trg.get("merchant_id") or trg.get("payload", {}).get("merchant_id")
        if not merchant_id:
            continue

        merchant = get_ctx("merchant", merchant_id)
        if not merchant:
            continue

        category_slug = merchant.get("category_slug") or merchant.get("category")
        category = get_ctx("category", category_slug) if category_slug else None
        if not category:
            continue

        customer_id = trg.get("customer_id")
        customer = get_ctx("customer", customer_id) if customer_id else None

        try:
            result = compose_message(
                category=category,
                merchant=merchant,
                trigger=trg,
                customer=customer,
                mode="compose"
            )
        except Exception as e:
            continue

        if not result.get("body"):
            continue

        conv_id = f"conv_{merchant_id}_{trg_id}_{uuid.uuid4().hex[:8]}"
        conversations[conv_id] = [
            {"from": "vera", "msg": result["body"], "ts": body.now}
        ]
        sent_keys.add(sup_key)

        merchant_name = merchant.get("identity", {}).get("name", merchant_id)
        actions.append({
            "conversation_id": conv_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": result.get("send_as", "vera"),
            "trigger_id": trg_id,
            "template_name": f"vera_{trg.get('kind', 'generic')}_v1",
            "template_params": [merchant_name, trg.get("kind", ""), result["body"][:50]],
            "body": result["body"],
            "cta": result.get("cta", "open_ended"),
            "suppression_key": sup_key,
            "rationale": result.get("rationale", "")
        })

        if len(actions) >= 20:
            break

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    conv_id = body.conversation_id
    history = conversations.get(conv_id, [])

    # Record the incoming reply
    history.append({
        "from": body.from_role,
        "msg": body.message,
        "ts": body.received_at
    })
    conversations[conv_id] = history

    # Auto-reply detection: if the same message appeared 3+ times from merchant
    merchant_msgs = [t["msg"] for t in history if t["from"] == "merchant"]
    if len(merchant_msgs) >= 3 and len(set(merchant_msgs[-3:])) == 1:
        farewell = "Koi baat nahi, samajh gayi. Jab zaroorat ho tab zaroor bataiye! 🙂"
        history.append({"from": "vera", "msg": farewell, "ts": datetime.now(timezone.utc).isoformat()})
        conversations[conv_id] = history
        return {
            "action": "end",
            "body": farewell,
            "cta": "none",
            "rationale": "Detected repeated auto-reply (3x same message). Graceful exit."
        }

    # Resolve merchant + category contexts
    merchant_id = body.merchant_id
    merchant = get_ctx("merchant", merchant_id) if merchant_id else None

    category_slug = merchant.get("category_slug") if merchant else None
    category = get_ctx("category", category_slug) if category_slug else None

    customer_id = body.customer_id
    customer = get_ctx("customer", customer_id) if customer_id else None

    # Find the most recent trigger for this conversation (best effort)
    trigger: dict = {"kind": "reply", "scope": "merchant", "id": conv_id}
    for (scope, cid), entry in contexts.items():
        if scope == "trigger":
            payload = entry["payload"]
            if payload.get("merchant_id") == merchant_id:
                trigger = payload
                break

    if not category or not merchant:
        # Minimal fallback
        return {
            "action": "send",
            "body": "Got it! Kuch aur help chahiye? 😊",
            "cta": "open_ended",
            "rationale": "Context unavailable; generic acknowledgment."
        }

    try:
        result = compose_message(
            category=category,
            merchant=merchant,
            trigger=trigger,
            customer=customer,
            conversation_history=history,
            mode="reply",
            merchant_reply=body.message
        )
    except Exception as e:
        return {
            "action": "send",
            "body": "Samajh gayi! Aur kuch chahiye?",
            "cta": "open_ended",
            "rationale": f"Fallback due to error: {str(e)}"
        }

    action = result.get("action", "send")
    response: dict = {
        "action": action,
        "rationale": result.get("rationale", "")
    }

    if action == "send":
        response["body"] = result.get("body", "")
        response["cta"] = result.get("cta", "open_ended")
        history.append({"from": "vera", "msg": response["body"], "ts": datetime.now(timezone.utc).isoformat()})
    elif action == "wait":
        response["wait_seconds"] = result.get("wait_seconds", 1800)
    elif action == "end":
        response["body"] = result.get("body", "Theek hai, baad mein baat karte hain! 🙂")

    conversations[conv_id] = history
    return response


@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    conversations.clear()
    sent_keys.clear()
    return {"status": "wiped"}
