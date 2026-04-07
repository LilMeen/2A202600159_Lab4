from __future__ import annotations

import asyncio
import uuid
from collections import defaultdict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.agent import graph


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


app = FastAPI(title="LangGraph Trace Demo", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

connections: dict[str, set[WebSocket]] = defaultdict(set)
session_histories: dict[str, list[BaseMessage]] = defaultdict(list)

MAX_HISTORY_MESSAGES = 30


async def broadcast(session_id: str, payload: dict):
    dead: list[WebSocket] = []
    for ws in list(connections[session_id]):
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)

    for ws in dead:
        connections[session_id].discard(ws)


def run_graph_with_trace(user_text: str, history: list[BaseMessage] | None = None) -> tuple[dict, list[dict], list[BaseMessage]]:
    history = history or []
    working_messages: list[BaseMessage] = [*history, HumanMessage(content=user_text)]

    initial_state = {"messages": working_messages}
    latest_state: dict = {"messages": list(working_messages), "intent": ""}
    traces: list[dict] = []
    called_functions: list[str] = []
    answer = ""

    for update in graph.stream(initial_state, stream_mode="updates"):
        for node_name, delta in update.items():
            if "intent" in delta:
                latest_state["intent"] = delta["intent"]

            if "messages" in delta and delta["messages"]:
                latest_state["messages"] = [*latest_state.get("messages", []), *delta["messages"]]
                for msg in delta["messages"]:
                    if isinstance(msg, AIMessage):
                        if msg.content:
                            answer = str(msg.content)
                        if msg.tool_calls:
                            for tool_call in msg.tool_calls:
                                name = tool_call.get("name", "")
                                if name and name not in called_functions:
                                    called_functions.append(name)

            traces.append(
                {
                    "node": node_name,
                    "intent": latest_state.get("intent", ""),
                    "executed_functions": list(called_functions),
                    "response_preview": (answer[:90] + "...") if answer else "",
                }
            )

    final_state = {
        "intent": latest_state.get("intent", ""),
        "response": answer
        or "Mình đã nhận yêu cầu của bạn. Bạn có thể cho mình thêm điểm đi, điểm đến hoặc ngân sách để tư vấn chính xác hơn nhé.",
        "executed_functions": called_functions,
    }
    updated_history = latest_state.get("messages", [])[-MAX_HISTORY_MESSAGES:]
    return final_state, traces, updated_history


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())

    await broadcast(
        session_id,
        {
            "type": "chat_received",
            "message": req.message,
            "session_id": session_id,
        },
    )

    await broadcast(
        session_id,
        {
            "type": "trace_stage",
            "session_id": session_id,
            "stage": "intent_classification",
            "status": "running",
        },
    )

    history = session_histories.get(session_id, [])
    final_state, traces, updated_history = run_graph_with_trace(req.message, history)
    session_histories[session_id] = updated_history

    await broadcast(
        session_id,
        {
            "type": "trace_stage",
            "session_id": session_id,
            "stage": "intent_classification",
            "status": "done",
            "intent": final_state.get("intent", ""),
        },
    )

    await broadcast(
        session_id,
        {
            "type": "trace_stage",
            "session_id": session_id,
            "stage": "agent_response",
            "status": "running",
        },
    )

    for item in traces:
        await broadcast(
            session_id,
            {
                "type": "trace",
                "session_id": session_id,
                "node": item["node"],
                "intent": item["intent"],
                "functions": item["executed_functions"],
                "preview": item["response_preview"],
            },
        )
        await asyncio.sleep(0.35)

    answer = final_state.get("response", "Xin lỗi, mình chưa tạo được câu trả lời.")
    function_names = final_state.get("executed_functions", [])

    await broadcast(
        session_id,
        {
            "type": "chat_done",
            "session_id": session_id,
            "answer": answer,
            "functions": function_names,
        },
    )

    await broadcast(
        session_id,
        {
            "type": "trace_stage",
            "session_id": session_id,
            "stage": "agent_response",
            "status": "done",
        },
    )

    return {
        "session_id": session_id,
        "answer": answer,
        "functions": function_names,
        "traces": traces,
    }


@app.websocket("/ws/{session_id}")
async def ws_trace(websocket: WebSocket, session_id: str):
    await websocket.accept()
    connections[session_id].add(websocket)

    await websocket.send_json(
        {
            "type": "connected",
            "session_id": session_id,
            "message": "Tracing channel connected",
        }
    )

    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        connections[session_id].discard(websocket)
