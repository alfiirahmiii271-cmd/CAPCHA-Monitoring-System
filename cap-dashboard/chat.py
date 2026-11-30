
"""Chat AI untuk menjawab pertanyaan tentang statistik CAPTCHA Cap."""

import json
import os
import re
import time
from datetime import date, datetime
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    build_opener,
)

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException
from google import genai
from google.genai import errors, types
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field

import cap

# =========================================================
# 1. KONFIGURASI ENVIRONMENT
# =========================================================

load_dotenv()

router = APIRouter()

DASHBOARD_AI_PROVIDER = os.getenv(
    "DASHBOARD_AI_PROVIDER", "gemini"
).strip().lower()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL", "gemini-3.1-flash-lite"
).strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv(
    "OPENAI_BASE_URL", "https://api.openai.com/v1"
).strip()
OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL", "gpt-4.1-mini"
).strip()

COMPATIBLE_API_KEY = os.getenv("COMPATIBLE_API_KEY", "").strip()
COMPATIBLE_BASE_URL = os.getenv(
    "COMPATIBLE_BASE_URL", ""
).strip()
COMPATIBLE_MODEL = os.getenv(
    "COMPATIBLE_MODEL", ""
).strip()

AI_DOMAIN = os.getenv(
    "AI_DOMAIN", "https://estria.elkar.dev"
).strip().rstrip("/")

AI_PROVIDER = os.getenv(
    "AI_PROVIDER", "AUTOMATIC"
).strip()

AI_MODEL = os.getenv(
    "AI_MODEL", "AUTOMATIC"
).strip()

AI_API_KEY = os.getenv("AI_API_KEY", "").strip()

AI_STREAM = os.getenv(
    "AI_STREAM", "false"
).strip().lower() == "true"

AI_TIMEOUT = int(os.getenv("AI_TIMEOUT", "60"))

# =========================================================
# 2. SYSTEM PROMPT
# =========================================================

SYSTEM_PROMPT = """
Kamu adalah Cap AI Assistant, asisten AI pada dashboard
CAPTCHA Cap Analytics.

Tugas utama:
1. Menjelaskan statistik CAPTCHA Cap.
2. Menganalisis jumlah challenge.
3. Menjelaskan jumlah verifikasi berhasil.
4. Menjelaskan jumlah verifikasi gagal.
5. Menjelaskan rate limit.
6. Menghitung dan menjelaskan tingkat keberhasilan.
7. Memberikan kesimpulan berdasarkan data yang tersedia.

Ketentuan:
- Jawab menggunakan bahasa Indonesia.
- Gunakan bahasa yang mudah dipahami.
- Jangan mengarang angka statistik.
- Jika data tidak tersedia, katakan dengan jujur.
- Bedakan data aktual dan analisis.
- Berikan jawaban yang ringkas, jelas, dan relevan.
- Gunakan Markdown jika diperlukan.
"""

# =========================================================
# 3. VALIDASI PESAN
# =========================================================

class Msg(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(
        min_length=1,
        max_length=8000,
    )

class ChatIn(BaseModel):
    messages: list[Msg] = Field(
        min_length=1,
        max_length=30,
    )

# =========================================================
# 4. CLIENT AI
# =========================================================

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY
    else None
)

openai_client = (
    OpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        timeout=AI_TIMEOUT,
    )
    if OPENAI_API_KEY
    else None
)

compatible_client = (
    OpenAI(
        api_key=COMPATIBLE_API_KEY,
        base_url=COMPATIBLE_BASE_URL,
        timeout=AI_TIMEOUT,
    )
    if COMPATIBLE_API_KEY and COMPATIBLE_BASE_URL
    else None
)

# =========================================================
# 5. FUNGSI STATISTIK CAPTCHA
# =========================================================

def get_stats_for_ai(
    period: str = "today",
    selected_date: str | None = None,
) -> dict:
    """
    Mengambil statistik dari cap.py.
    File cap.py tetap menjadi satu-satunya file
    yang berkomunikasi dengan server Cap.
    """

    allowed_periods = {
        "today",
        "last7days",
        "last28days",
        "last91days",
        "alltime",
    }

    if period not in allowed_periods:
        period = "today"

    try:
        if selected_date:
            try:
                date.fromisoformat(selected_date)
            except ValueError:
                selected_date = None

        if selected_date:
            result = cap.load_stats(
                period=period,
                selected_date=selected_date,
            )
        else:
            result = cap.load_stats(period=period)

        if not isinstance(result, dict):
            return {
                "error": "Format data statistik tidak valid."
            }

        return result

    except Exception as exc:
        return {
            "error": f"Gagal mengambil statistik CAPTCHA: {str(exc)}"
        }

def calculate_success_rate(stats: dict) -> float:
    challenges = int(stats.get("challenges", 0) or 0)
    verified = int(stats.get("verified", 0) or 0)

    if challenges <= 0:
        return 0.0

    return round((verified / challenges) * 100, 2)

# =========================================================
# 6. DETEKSI PERMINTAAN STATISTIK
# =========================================================

def detect_stats_request(message: str) -> bool:
    keywords = [
        "statistik",
        "statistic",
        "berapa challenge",
        "jumlah challenge",
        "jumlah verifikasi",
        "berapa verifikasi",
        "berhasil",
        "gagal",
        "rate limit",
        "tingkat keberhasilan",
        "success rate",
        "analisis data",
        "analisis statistik",
        "dashboard",
        "captcha hari ini",
    ]

    text = message.lower()

    return any(keyword in text for keyword in keywords)

def detect_period(message: str) -> str:
    text = message.lower()

    if any(word in text for word in [
        "28 hari",
        "28days",
        "28 hari terakhir",
    ]):
        return "last28days"

    if any(word in text for word in [
        "91 hari",
        "91days",
        "3 bulan",
    ]):
        return "last91days"

    if any(word in text for word in [
        "7 hari",
        "seminggu",
        "minggu terakhir",
    ]):
        return "last7days"

    if any(word in text for word in [
        "semua waktu",
        "sepanjang waktu",
        "all time",
        "keseluruhan",
    ]):
        return "alltime"

    return "today"

def extract_date(message: str) -> str | None:
    match = re.search(
        r"\b(20\d{2}-\d{2}-\d{2})\b",
        message,
    )

    if not match:
        return None

    value = match.group(1)

    try:
        date.fromisoformat(value)
        return value
    except ValueError:
        return None

# =========================================================
# 7. MEMBUAT KONTEKS STATISTIK
# =========================================================

def build_stats_context(
    message: str,
) -> dict | None:

    if not detect_stats_request(message):
        return None

    period = detect_period(message)
    selected_date = extract_date(message)

    stats = get_stats_for_ai(
        period=period,
        selected_date=selected_date,
    )

    if "error" in stats:
        return stats

    challenges = int(stats.get("challenges", 0) or 0)
    verified = int(stats.get("verified", 0) or 0)
    failed = int(stats.get("failed", 0) or 0)
    rate_limited = int(
        stats.get("rateLimited", 0) or 0
    )

    return {
        "period": period,
        "date": selected_date,
        "challenges": challenges,
        "verified": verified,
        "failed": failed,
        "rateLimited": rate_limited,
        "successRate": calculate_success_rate(stats),
        "raw_data": stats,
    }

# =========================================================
# 8. RETRY GEMINI
# =========================================================

def generate_gemini_with_retry(
    **kwargs,
):
    max_attempts = 4

    for attempt in range(max_attempts):
        try:
            return gemini_client.models.generate_content(
                **kwargs
            )

        except errors.APIError as exc:
            code = getattr(exc, "code", None)

            if code not in [429, 500, 502, 503, 504]:
                raise

            if attempt == max_attempts - 1:
                raise

            time.sleep(min(2 ** attempt, 8))

    raise RuntimeError("Gemini gagal memberikan respons.")

# =========================================================
# 9. GEMINI FUNCTION CALLING
# =========================================================

def ask_gemini(
    messages: list[dict],
    stats_context: dict | None = None,
) -> str:

    if not gemini_client:
        raise RuntimeError(
            "GEMINI_API_KEY belum dikonfigurasi."
        )

    tools = [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="get_stats",
                    description=(
                        "Mengambil statistik CAPTCHA "
                        "berdasarkan periode."
                    ),
                    parameters_json_schema={
                        "type": "object",
                        "properties": {
                            "period": {
                                "type": "string",
                                "enum": [
                                    "today",
                                    "last7days",
                                    "last28days",
                                    "last91days",
                                    "alltime",
                                ],
                            },
                            "selected_date": {
                                "type": "string",
                                "description": (
                                    "Tanggal YYYY-MM-DD "
                                    "jika diperlukan."
                                ),
                            },
                        },
                        "required": ["period"],
                    },
                )
            ]
        )
    ]

    contents = []

    for item in messages:
        contents.append(
            types.Content(
                role=(
                    "user"
                    if item["role"] == "user"
                    else "model"
                ),
                parts=[
                    types.Part(text=item["content"])
                ],
            )
        )

    prompt = SYSTEM_PROMPT

    if stats_context:
        prompt += (
            "\n\nData statistik CAPTCHA aktual:\n"
            + json.dumps(
                stats_context,
                ensure_ascii=False,
                indent=2,
            )
        )

    for _ in range(4):
        response = generate_gemini_with_retry(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=prompt,
                tools=tools,
                automatic_function_calling=(
                    types.AutomaticFunctionCallingConfig(
                        disable=True
                    )
                ),
                max_output_tokens=1200,
                temperature=0.4,
            ),
        )

        candidate = (
            response.candidates[0]
            if response.candidates
            else None
        )

        if not candidate:
            raise RuntimeError(
                "Gemini tidak menghasilkan respons."
            )

        function_calls = (
            response.function_calls or []
        )

        if not function_calls:
            answer = response.text

            if not answer:
                raise RuntimeError(
                    "Respons Gemini kosong."
                )

            return answer

        contents.append(candidate.content)

        function_responses = []

        for function_call in function_calls:
            if function_call.name != "get_stats":
                continue

            args = function_call.args or {}

            result = get_stats_for_ai(
                period=args.get("period", "today"),
                selected_date=args.get("selected_date"),
            )

            function_responses.append(
                types.Part.from_function_response(
                    name="get_stats",
                    response={
                        "result": result
                    },
                )
            )

        if not function_responses:
            break

        contents.append(
            types.Content(
                role="user",
                parts=function_responses,
            )
        )

    raise RuntimeError(
        "Gemini gagal menyelesaikan function calling."
    )

# =========================================================
# 10. OPENAI FUNCTION CALLING
# =========================================================

def ask_openai(
    messages: list[dict],
    stats_context: dict | None = None,
    client=None,
    model: str | None = None,
) -> str:

    if not client:
        raise RuntimeError(
            "Konfigurasi API OpenAI belum lengkap."
        )

    system_prompt = SYSTEM_PROMPT

    if stats_context:
        system_prompt += (
            "\n\nData statistik CAPTCHA aktual:\n"
            + json.dumps(
                stats_context,
                ensure_ascii=False,
                indent=2,
            )
        )

    conversation = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ] + messages

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_stats",
                "description": (
                    "Mengambil statistik CAPTCHA."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "period": {
                            "type": "string",
                            "enum": [
                                "today",
                                "last7days",
                                "last28days",
                                "last91days",
                                "alltime",
                            ],
                        },
                        "selected_date": {
                            "type": "string",
                        },
                    },
                    "required": ["period"],
                },
            },
        }
    ]

    for _ in range(4):
        response = client.chat.completions.create(
            model=model,
            messages=conversation,
            tools=tools,
            tool_choice="auto",
            max_tokens=1200,
            temperature=0.4,
        )

        choice = response.choices[0]
        assistant_message = choice.message

        if not assistant_message.tool_calls:
            answer = assistant_message.content

            if not answer:
                raise RuntimeError(
                    "AI tidak memberikan jawaban."
                )

            return answer

        conversation.append(
            assistant_message.model_dump(
                exclude_none=True
            )
        )

        for tool_call in assistant_message.tool_calls:
            if tool_call.function.name != "get_stats":
                continue

            args = json.loads(
                tool_call.function.arguments or "{}"
            )

            result = get_stats_for_ai(
                period=args.get("period", "today"),
                selected_date=args.get("selected_date"),
            )

            conversation.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(
                    result,
                    ensure_ascii=False,
                ),
            })

    raise RuntimeError(
        "AI gagal menyelesaikan function calling."
    )

# =========================================================
# 11. ESTRIA API MILIK MENTOR
# =========================================================

class NoRedirectHandler(HTTPRedirectHandler):

    def redirect_request(
        self,
        req,
        fp,
        code,
        msg,
        headers,
        newurl,
    ):
        return None

class EstriaAPIError(Exception):
    pass

def ask_estria(
    messages: list[dict],
    stats_context: dict | None = None,
) -> str:

    if not AI_API_KEY:
        raise EstriaAPIError(
            "AI_API_KEY belum dikonfigurasi."
        )

    if not AI_DOMAIN:
        raise EstriaAPIError(
            "AI_DOMAIN belum dikonfigurasi."
        )

    system_prompt = SYSTEM_PROMPT

    if stats_context:
        system_prompt += (
            "\n\nBerikut data statistik CAPTCHA aktual. "
            "Gunakan data ini untuk menjawab pertanyaan:\n"
            + json.dumps(
                stats_context,
                ensure_ascii=False,
                indent=2,
            )
        )

    # Format endpoint mengikuti implementasi mentor.
    endpoint = (
        AI_DOMAIN.rstrip("/")
        + "/api/v1/chat/completions"
    )

    payload = {
        "model": AI_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            *messages,
        ],
        "stream": False,
        "max_tokens": 1200,
    }

    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {AI_API_KEY}",
            "X-PROVIDER": AI_PROVIDER,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
        },
        method="POST",
    )

    opener = build_opener(
        NoRedirectHandler()
    )

    try:
        with opener.open(
            request,
            timeout=AI_TIMEOUT,
        ) as response:
            raw_response = response.read().decode(
                "utf-8"
            )

    except HTTPError as exc:
        error_body = exc.read().decode(
            "utf-8",
            errors="replace",
        )

        raise EstriaAPIError(
            f"HTTP {exc.code}: {error_body[:1000]}"
        ) from exc

    except URLError as exc:
        raise EstriaAPIError(
            f"Gagal menghubungi Estria: {exc.reason}"
        ) from exc

    except TimeoutError as exc:
        raise EstriaAPIError(
            "Koneksi Estria mengalami timeout."
        ) from exc

    except OSError as exc:
        raise EstriaAPIError(
            f"Kesalahan koneksi Estria: {str(exc)}"
        ) from exc

    try:
        result = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise EstriaAPIError(
            "Respons Estria bukan JSON yang valid."
        ) from exc

    choices = result.get("choices") or []

    if not choices:
        raise EstriaAPIError(
            "Estria tidak mengembalikan choices."
        )

    choice = choices[0]

    finish_reason = choice.get("finish_reason")

    if finish_reason != "stop":
        raise EstriaAPIError(
            "Respons Estria belum selesai. "
            f"finish_reason={finish_reason}"
        )

    answer = (
        choice.get("message", {}).get("content")
    )

    if isinstance(answer, list):
        answer = "".join(
            part.get("text", "")
            for part in answer
            if isinstance(part, dict)
        )

    if not isinstance(answer, str) or not answer.strip():
        raise EstriaAPIError(
            "Estria mengembalikan jawaban kosong."
        )

    return answer.strip()

# =========================================================
# 12. PEMILIHAN PROVIDER AI
# =========================================================

def ask(
    messages: list[dict],
) -> dict:

    latest_message = messages[-1]["content"]

    stats_context = build_stats_context(
        latest_message
    )

    if DASHBOARD_AI_PROVIDER == "gemini":
        answer = ask_gemini(
            messages,
            stats_context,
        )

    elif DASHBOARD_AI_PROVIDER == "openai":
        answer = ask_openai(
            messages,
            stats_context,
            client=openai_client,
            model=OPENAI_MODEL,
        )

    elif DASHBOARD_AI_PROVIDER == "compatible":
        answer = ask_openai(
            messages,
            stats_context,
            client=compatible_client,
            model=COMPATIBLE_MODEL,
        )

    elif DASHBOARD_AI_PROVIDER == "estria":
        answer = ask_estria(
            messages,
            stats_context,
        )

    else:
        raise RuntimeError(
            "DASHBOARD_AI_PROVIDER tidak valid. "
            "Gunakan gemini, openai, compatible, atau estria."
        )

    return {
        "reply": answer,
        "stats": stats_context,
        "provider": DASHBOARD_AI_PROVIDER,
    }

# =========================================================
# 13. API CHAT
# =========================================================

@router.post("/api/chat")
def chat_endpoint(payload: ChatIn):

    messages = [
        message.model_dump()
        for message in payload.messages
    ]

    try:
        result = ask(messages)

        return {
            "success": True,
            "reply": result["reply"],
            "stats": result["stats"],
            "provider": result["provider"],
        }

    except (
        EstriaAPIError,
        OpenAIError,
        errors.APIError,
        RuntimeError,
        ValueError,
    ) as exc:

        print(
            f"[CHAT ERROR] {type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        print(
            f"[CHAT ERROR] {type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan pada layanan AI.",
        ) from exc