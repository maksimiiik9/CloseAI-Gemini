
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from google import genai

app = FastAPI(title="CloseAI")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    history: list[dict] = Field(default_factory=list)

@app.get("/health")
async def health():
    return {"status": "online", "app": "CloseAI"}

@app.get("/")
async def home():
    return FileResponse("static/index.html")

@app.post("/chat")
async def chat(data: ChatRequest):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Gemini API key is not configured"
        )

    conversation = []

    for item in data.history[-16:]:
        role = item.get("role")
        content = str(item.get("content", ""))[:12000]

        if role in ("user", "assistant"):
            conversation.append({
                "role": "user" if role == "user" else "model",
                "parts": [{"text": content}]
            })

    conversation.append({
        "role": "user",
        "parts": [{"text": data.message}]
    })

    try:
        client = genai.Client(api_key=api_key)

        response = await client.aio.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
            contents=conversation,
            config={
                "system_instruction": (
                    "Ты CloseAI — умный, дружелюбный "
                    "и полезный искусственный интеллект. "
                    "Отвечай на языке пользователя."
                )
            }
        )

        return {"answer": response.text or "Нет ответа от Gemini."}

    except Exception as error:
        print("Gemini error:", error)
        raise HTTPException(
            status_code=502,
            detail="Ошибка подключения к Gemini"
        )
