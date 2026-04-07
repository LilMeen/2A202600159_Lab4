# LangGraph TravelBuddy Demo

Demo full flow UI -> Backend theo yeu cau:
- Khung chat nguoi dung voi bot
- Tracing graph dong hien thi chatbot dang chay node nao trong LangGraph
- Hien thi ten ham (tool/function) da duoc goi

## Chay du an

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Mo trinh duyet: http://127.0.0.1:8000

## API nhanh

- `GET /api/health`
- `POST /api/chat`
  - body: `{ "message": "...", "session_id": "optional" }`
- `WS /ws/{session_id}`
  - stream su kien `trace` va `chat_done`
