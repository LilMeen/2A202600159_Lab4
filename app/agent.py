
import os
from typing import Annotated, Literal

from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

from app.tool import search_flights, search_hotels, calculate_budget


load_dotenv()


# ============================================================
# 1. Đọc System Prompt
# ============================================================

_PROMPT_FILE = os.path.join(os.path.dirname(__file__), "system_prompt.txt")
with open(_PROMPT_FILE, "r", encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()


# ============================================================
# 2. State
# ============================================================

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: str          # kết quả từ IntentClassifier


# ============================================================
# 3. LLM & Tools
# ============================================================

tools_list = [search_flights, search_hotels, calculate_budget]

llm = ChatOpenAI(model="gpt-4o", temperature=0.3, api_key=os.getenv("OPENAI_API_KEY"))
llm_with_tools = llm.bind_tools(tools_list)

# LLM nhẹ hơn cho intent classification (không cần tools)
intent_llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))


# ============================================================
# 4. Intent Classifier Node
# ============================================================

INTENT_SYSTEM = """Bạn là bộ phân loại ý định (intent classifier) cho chatbot du lịch TravelBuddy.
Phân loại tin nhắn của người dùng vào MỘT trong các nhãn sau:

- travel_query      : hỏi về chuyến bay, khách sạn, địa điểm, ngân sách du lịch
- greeting          : chào hỏi, làm quen, hỏi bot là ai
- out_of_scope      : yêu cầu không liên quan đến du lịch (code, tài chính, chính trị, ...)
- clarification     : cung cấp thêm thông tin bị hỏi trước đó (VD: trả lời "2 đêm", "5 triệu")

Chỉ trả về DUY NHẤT tên nhãn, không giải thích thêm."""

VALID_INTENTS = {"travel_query", "greeting", "out_of_scope", "clarification"}


def intent_classifier_node(state: AgentState) -> AgentState:
    """Phân loại ý định của tin nhắn người dùng cuối cùng."""
    # Lấy tin nhắn người dùng gần nhất
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if last_human is None:
        return {"intent": "travel_query"}

    response = intent_llm.invoke([
        SystemMessage(content=INTENT_SYSTEM),
        HumanMessage(content=last_human.content),
    ])

    intent = response.content.strip().lower()
    if intent not in VALID_INTENTS:
        intent = "travel_query"  # fallback an toàn

    print(f"\n🎯 Intent detected: [{intent}]")
    return {"intent": intent}


# ============================================================
# 5. Agent Node (ReAct)
# ============================================================

def agent_node(state: AgentState) -> AgentState:
    """Node chính: gọi LLM (có tools). Xử lý đặc biệt theo intent."""
    messages = state["messages"]
    intent = state.get("intent", "travel_query")

    # Thêm system message nếu chưa có
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)

    # Xử lý out_of_scope ngay — không cần gọi LLM với tools
    if intent == "out_of_scope":
        refusal = AIMessage(
            content=(
                "Xin lỗi bạn, mình chỉ có thể hỗ trợ các vấn đề liên quan đến du lịch "
                "như tìm vé máy bay, khách sạn, và lên kế hoạch chuyến đi. "
                "Bạn có muốn lên kế hoạch một chuyến đi nào không? 😊"
            )
        )
        return {"messages": [refusal]}

    # Với greeting, clarification, travel_query → để LLM xử lý
    response = llm_with_tools.invoke(messages)

    # Logging
    if response.tool_calls:
        for tc in response.tool_calls:
            print(f"  🔧 Gọi tool: {tc['name']}({tc['args']})")
    else:
        print("  💬 Trả lời trực tiếp")

    return {"messages": [response]}


# ============================================================
# 6. Routing logic
# ============================================================

def route_after_intent(state: AgentState) -> Literal["agent", "agent"]:
    """Sau intent classifier luôn đến agent (agent tự xử lý out_of_scope)."""
    return "agent"


# ============================================================
# 7. Xây dựng Graph
# ============================================================

builder = StateGraph(AgentState)

# Nodes
builder.add_node("intent_classifier", intent_classifier_node)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools_list))

# Edges
builder.add_edge(START, "intent_classifier")
builder.add_edge("intent_classifier", "agent")

# Agent → Tools hoặc END (ReAct loop)
builder.add_conditional_edges(
    "agent",
    tools_condition,          # built-in: kiểm tra có tool_calls không
)
builder.add_edge("tools", "agent")   # sau khi tools chạy xong → agent tiếp tục

graph = builder.compile()

