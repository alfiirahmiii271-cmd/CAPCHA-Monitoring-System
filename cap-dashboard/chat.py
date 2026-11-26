
"""Chat AI untuk menjawab pertanyaan tentang statistik CAPTCHA Cap."""

import json
import os
import time
from datetime import datetime
from typing import Literal

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException
from google import genai
from google.genai import errors, types
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field

import cap

load_dotenv()

router = APIRouter()

# ==========================================
# BAGIAN 1: KONFIGURASI PROVIDER AI
# ==========================================

# DASHBOARD_AI_PROVIDER adalah pilihan provider chatbot dashboard.
# AI_PROVIDER milik gateway mentor tidak digunakan sebagai selector.
#
# Pilihan:
# gemini     = Google Gemini
# openai     = OpenAI resmi
# compatible = API yang kompatibel dengan OpenAI

DASHBOARD_AI_PROVIDER = os.getenv(
    "DASHBOARD_AI_PROVIDER",
    "",
).strip().lower()

# Kompatibilitas dengan konfigurasi lama.
# AI_PROVIDER=AUTOMATIC dari mentor tidak akan dipakai sebagai selector.
if not DASHBOARD_AI_PROVIDER:
    legacy_provider = os.getenv(
        "AI_PROVIDER",
        "gemini",
    ).strip().lower()

    if legacy_provider in ("gemini", "openai", "compatible"):
        DASHBOARD_AI_PROVIDER = legacy_provider
    else:
        DASHBOARD_AI_PROVIDER = "gemini"

SUPPORTED_PROVIDERS = (
    "gemini",
    "openai",
    "compatible",
)

if DASHBOARD_AI_PROVIDER not in SUPPORTED_PROVIDERS:
    raise RuntimeError(
        "DASHBOARD_AI_PROVIDER harus diisi "
        "'gemini', 'openai', atau 'compatible'."
    )

gemini_client = None
openai_client = None

# Konfigurasi Gemini
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite",
).strip()

GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY",
    "",
).strip()

# Konfigurasi OpenAI dan OpenAI-compatible
OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "",
).strip()

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY",
    "",
).strip()

OPENAI_BASE_URL = os.getenv(
    "OPENAI_BASE_URL",
    "https://api.openai.com/v1",
).strip()

if DASHBOARD_AI_PROVIDER == "gemini":

    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY belum diatur pada file .env."
        )

    if not GEMINI_MODEL:
        raise RuntimeError(
            "GEMINI_MODEL belum diatur pada file .env."
        )

    gemini_client = genai.Client(
        api_key=GEMINI_API_KEY,
    )

elif DASHBOARD_AI_PROVIDER in ("openai", "compatible"):

    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY belum diatur pada file .env."
        )

    if not OPENAI_MODEL:
        raise RuntimeError(
            "OPENAI_MODEL belum diatur pada file .env."
        )

    if not OPENAI_BASE_URL:
        raise RuntimeError(
            "OPENAI_BASE_URL belum diatur pada file .env."
        )

    openai_client = OpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        timeout=60.0,
        max_retries=0,
    )

print(
    f"[AI] Provider aktif: {DASHBOARD_AI_PROVIDER}"
)

# ==========================================
# BAGIAN 2: FUNGSI PENGAMBILAN STATISTIK CAP
# ==========================================

def get_stats_for_ai(period, date=None):
    """Mengambil dan menyiapkan statistik Cap untuk AI."""

    if period not in cap.PERIODS:
        raise ValueError(
            "Periode statistik tidak valid."
        )

    if date is not None:

        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError:
            raise ValueError(
                "Format tanggal harus YYYY-MM-DD."
            )

        if period != "today":
            raise ValueError(
                "Tanggal tertentu hanya dapat digunakan "
                "dengan period='today'."
            )

    data = cap.load_stats(period, date)

    if not isinstance(data, dict):
        raise ValueError(
            "Format data statistik dari Cap tidak valid."
        )

    if period == "today":

        chart_data = data.get("chart", [])

        if not isinstance(chart_data, list):
            chart_data = []

        data["chart"] = [
            {
                "jam_wib": datetime.fromtimestamp(
                    item["bucket"],
                    cap.WIB,
                ).strftime("%H:%M"),
                "challenges": item.get("challenges", 0),
                "verified": item.get("verified", 0),
                "failed": item.get("failed", 0),
            }
            for item in chart_data
            if isinstance(item, dict)
            and item.get("challenges", 0) > 0
            and "bucket" in item
        ]

    else:
        data.pop("chart", None)

    return data

# ==========================================
# BAGIAN 3: DEFINISI TOOL GEMINI
# ==========================================

GEMINI_TOOLS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_stats",
                description=(
                    "Mengambil statistik CAPTCHA asli dari Cap. "
                    "Gunakan period='today' untuk statistik hari ini. "
                    "Untuk tanggal tertentu, gunakan period='today' "
                    "dan isi date dengan format YYYY-MM-DD. "
                    "Untuk periode 7, 28, atau 91 hari, gunakan "
                    "pilihan periode yang tersedia."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "period": {
                            "type": "string",
                            "enum": cap.PERIODS,
                            "description": (
                                "Periode statistik yang diminta."
                            ),
                        },
                        "date": {
                            "type": "string",
                            "description": (
                                "Tanggal tertentu dengan format "
                                "YYYY-MM-DD. Bersifat opsional."
                            ),
                        },
                    },
                    "required": ["period"],
                },
            )
        ]
    )
]

# ==========================================
# BAGIAN 4: DEFINISI TOOL OPENAI-COMPATIBLE
# ==========================================

OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_stats",
            "description": (
                "Mengambil statistik CAPTCHA asli dari Cap. "
                "Gunakan period='today' untuk statistik hari ini. "
                "Untuk tanggal tertentu, gunakan period='today' "
                "dan isi date dengan format YYYY-MM-DD. "
                "Untuk periode 7, 28, atau 91 hari, gunakan "
                "pilihan periode yang tersedia."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "period": {
                        "type": "string",
                        "enum": cap.PERIODS,
                        "description": "Periode statistik yang diminta.",
                    },
                    "date": {
                        "type": "string",
                        "description": (
                            "Tanggal tertentu dengan format YYYY-MM-DD. "
                            "Bersifat opsional."
                        ),
                    },
                },
                "required": ["period"],
                "additionalProperties": False,
            },
        },
    }
]

# ==========================================
# BAGIAN 5: KONEKSI GEMINI DENGAN RETRY
# ==========================================

def generate_gemini_with_retry(contents, system_instruction):
    """Mengirim permintaan ke Gemini dengan mekanisme retry."""

    max_attempts = 4

    for attempt in range(max_attempts):

        waktu_mulai = time.perf_counter()

        try:
            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    tools=GEMINI_TOOLS,
                    max_output_tokens=1200,
                    automatic_function_calling=(
                        types.AutomaticFunctionCallingConfig(
                            disable=True
                        )
                    ),
                ),
            )

            durasi = time.perf_counter() - waktu_mulai

            print(
                f"[PERFORMA] Gemini merespons dalam "
                f"{durasi:.2f} detik."
            )

            return response

        except errors.APIError as error:

            status_code = getattr(error, "code", None)

            retryable_codes = (429, 500, 502, 503, 504)

            if status_code not in retryable_codes:
                raise

            if attempt == max_attempts - 1:
                raise

            delay = 2 ** (attempt + 1)

            print(
                f"[GEMINI] Error {status_code}. "
                f"Percobaan {attempt + 1}/{max_attempts}. "
                f"Mencoba kembali dalam {delay} detik."
            )

            time.sleep(delay)

# ==========================================
# BAGIAN 6: KONEKSI OPENAI-COMPATIBLE DENGAN RETRY
# ==========================================

def generate_openai_with_retry(messages, system_instruction):
    """Mengirim permintaan ke OpenAI-compatible dengan retry."""

    max_attempts = 4

    request_messages = [
        {
            "role": "system",
            "content": system_instruction,
        },
        *messages,
    ]

    for attempt in range(max_attempts):

        waktu_mulai = time.perf_counter()

        try:
            response = openai_client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=request_messages,
                tools=OPENAI_TOOLS,
                tool_choice="auto",
                max_tokens=1200,
            )

            durasi = time.perf_counter() - waktu_mulai

            print(
                f"[PERFORMA] OpenAI-compatible merespons dalam "
                f"{durasi:.2f} detik."
            )

            return response

        except OpenAIError as error:

            status_code = getattr(error, "status_code", None)

            retryable_codes = (
                408,
                429,
                500,
                502,
                503,
                504,
            )

            retryable = (
                status_code in retryable_codes
                or status_code is None
            )

            if not retryable:
                raise

            if attempt == max_attempts - 1:
                raise

            delay = 2 ** (attempt + 1)

            print(
                f"[OPENAI-COMPATIBLE] Error {status_code}. "
                f"Percobaan {attempt + 1}/{max_attempts}. "
                f"Mencoba kembali dalam {delay} detik."
            )

            time.sleep(delay)

# ==========================================
# BAGIAN 7: DETEKSI SAPAAN SEDERHANA
# ==========================================

def is_simple_greeting(message):
    """Mendeteksi sapaan sederhana tanpa memanggil AI."""

    greetings = {
        "halo",
        "hai",
        "hi",
        "hello",
        "helo",
        "pagi",
        "selamat pagi",
        "selamat siang",
        "selamat sore",
        "selamat malam",
        "assalamualaikum",
        "assalamu'alaikum",
    }

    cleaned = message.lower().strip()
    cleaned = cleaned.rstrip("!.,? ")

    return cleaned in greetings

# ==========================================
# BAGIAN 8: INSTRUKSI UTAMA CHATBOT
# ==========================================

def build_system_instruction():
    """Membuat instruksi utama Cap AI Assistant."""

    waktu_sekarang = datetime.now(cap.WIB).strftime(
        "%A, %d %B %Y pukul %H:%M WIB"
    )

    return f"""
Kamu adalah Cap AI Assistant, asisten analisis statistik CAPTCHA
yang profesional dan terintegrasi dengan dashboard Cap.

Waktu saat ini: {waktu_sekarang}.

IDENTITAS DAN GAYA KOMUNIKASI:
- Gunakan bahasa Indonesia.
- Bersikap profesional, ramah, dan informatif.
- Jawaban mudah dibaca dan tidak bertele-tele.
- Fokus pada aktivitas dan statistik CAPTCHA Cap.

FORMAT JAWABAN:
1. Gunakan judul utama dengan format #.
2. Gunakan subjudul ## untuk membagi pembahasan.
3. Awali laporan statistik dengan ringkasan singkat.
4. Gunakan bullet list untuk rincian statistik.
5. Tebalkan angka dan istilah penting menggunakan **teks tebal**.
6. Tambahkan bagian ## Analisis AI jika relevan.
7. Tambahkan bagian ## Kesimpulan untuk merangkum hasil.
8. Hindari paragraf yang terlalu panjang.

ATURAN PENGAMBILAN DATA:
1. Jika pertanyaan membutuhkan angka statistik, panggil fungsi get_stats.
2. Jangan mengarang atau memperkirakan angka statistik.
3. Semua angka statistik harus berasal dari hasil fungsi get_stats.
4. Pertanyaan tentang hari ini menggunakan period "today".
5. Pertanyaan tentang periode 7, 28, atau 91 hari menggunakan
   pilihan periode yang sesuai.
6. Pertanyaan tentang tanggal tertentu menggunakan period "today"
   dan parameter date berformat YYYY-MM-DD.
7. Jika data tidak tersedia, jelaskan dengan jujur.
8. Jangan membuat angka pengganti jika terjadi kesalahan API.
9. Jika pengguna meminta grafik, gunakan data grafik dari hasil fungsi.
10. Jangan mengaku telah mengambil data jika fungsi gagal.

ATURAN ANALISIS:
- Jelaskan hubungan antara challenges, verified, failed,
  dan rateLimited berdasarkan data yang tersedia.
- Jangan menganggap penyebab kegagalan tanpa bukti.
- Berikan rekomendasi hanya jika relevan dengan data.
- Jika failed dan rateLimited bernilai 0, sampaikan bahwa
  tidak ada kegagalan dan pembatasan yang tercatat.
- Jangan menyimpulkan kondisi keamanan server hanya berdasarkan
  statistik CAPTCHA.

BATASAN:
Jika pertanyaan tidak berkaitan dengan CAPTCHA Cap,
jelaskan bahwa kamu hanya membantu topik tersebut.

Arti data:
- challenges: jumlah tantangan CAPTCHA.
- verified: jumlah CAPTCHA berhasil diverifikasi.
- failed: jumlah CAPTCHA gagal diverifikasi.
- rateLimited: jumlah permintaan yang terkena pembatasan.
"""

# ==========================================
# BAGIAN 9: PROSES CHAT GEMINI
# ==========================================

def ask_gemini(messages, system_instruction):
    """Memproses percakapan Gemini dan menjalankan tool get_stats."""

    contents = []

    for message in messages:

        role = (
            "user"
            if message["role"] == "user"
            else "model"
        )

        contents.append(
            types.Content(
                role=role,
                parts=[
                    types.Part.from_text(
                        text=message["content"]
                    )
                ],
            )
        )

    latest_stats = None

    for _ in range(5):

        response = generate_gemini_with_retry(
            contents=contents,
            system_instruction=system_instruction,
        )

        function_calls = response.function_calls or []

        if not function_calls:

            return {
                "reply": (response.text or "").strip(),
                "stats": latest_stats,
            }

        if not response.candidates:
            raise ValueError(
                "Gemini tidak memberikan kandidat jawaban."
            )

        model_content = response.candidates[0].content

        if model_content is None:
            raise ValueError(
                "Isi respons Gemini tidak tersedia."
            )

        contents.append(model_content)

        function_response_parts = []

        for function_call in function_calls:

            try:

                if function_call.name != "get_stats":
                    raise ValueError(
                        "Fungsi yang diminta tidak dikenal."
                    )

                arguments = dict(
                    function_call.args or {}
                )

                function_result = get_stats_for_ai(
                    **arguments
                )

                latest_stats = function_result

                function_response = {
                    "result": function_result
                }

            except Exception as error:

                print(
                    "[CAP] Kesalahan saat mengambil statistik: "
                    f"{error}"
                )

                function_response = {
                    "error": str(error)
                }

            function_response_parts.append(
                types.Part.from_function_response(
                    name=function_call.name,
                    response=function_response,
                )
            )

        contents.append(
            types.Content(
                role="user",
                parts=function_response_parts,
            )
        )

    return {
        "reply": (
            "Pertanyaan terlalu kompleks untuk diproses "
            "dalam satu percakapan. Silakan coba dengan "
            "pertanyaan yang lebih sederhana."
        ),
        "stats": latest_stats,
    }

# ==========================================
# BAGIAN 10: PROSES CHAT OPENAI-COMPATIBLE
# ==========================================

def ask_openai(messages, system_instruction):
    """Memproses percakapan OpenAI-compatible dan menjalankan tool."""

    conversation = [
        {
            "role": message["role"],
            "content": message["content"],
        }
        for message in messages
    ]

    latest_stats = None

    for _ in range(5):

        response = generate_openai_with_retry(
            messages=conversation,
            system_instruction=system_instruction,
        )

        if not response.choices:
            raise ValueError(
                "OpenAI-compatible tidak memberikan jawaban."
            )

        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls or []

        if not tool_calls:

            return {
                "reply": (
                    assistant_message.content or ""
                ).strip(),
                "stats": latest_stats,
            }

        conversation.append(
            assistant_message.model_dump(
                exclude_none=True
            )
        )

        for tool_call in tool_calls:

            try:

                if tool_call.function.name != "get_stats":
                    raise ValueError(
                        "Fungsi yang diminta tidak dikenal."
                    )

                arguments = json.loads(
                    tool_call.function.arguments or "{}"
                )

                if not isinstance(arguments, dict):
                    raise ValueError(
                        "Argumen fungsi harus berupa objek."
                    )

                function_result = get_stats_for_ai(
                    **arguments
                )

                latest_stats = function_result

                tool_result = {
                    "result": function_result
                }

            except Exception as error:

                print(
                    "[CAP] Kesalahan saat mengambil statistik: "
                    f"{error}"
                )

                tool_result = {
                    "error": str(error)
                }

            conversation.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(
                        tool_result,
                        ensure_ascii=False,
                        default=str,
                    ),
                }
            )

    return {
        "reply": (
            "Pertanyaan terlalu kompleks untuk diproses "
            "dalam satu percakapan. Silakan coba dengan "
            "pertanyaan yang lebih sederhana."
        ),
        "stats": latest_stats,
    }

# ==========================================
# BAGIAN 11: FUNGSI UTAMA CHATBOT
# ==========================================

def ask(messages):
    """Memproses percakapan menggunakan provider yang dipilih."""

    if not messages:
        raise ValueError(
            "Pesan percakapan tidak boleh kosong."
        )

    pesan_terakhir = messages[-1]["content"]

    # Sapaan sederhana tidak perlu memanggil API AI.
    if is_simple_greeting(pesan_terakhir):

        return {
            "reply": (
                "Halo! Selamat datang di Cap AI Assistant. "
                "Ada yang bisa saya bantu terkait CAPTCHA, "
                "statistik, atau aktivitas keamanan Cap?"
            ),
            "stats": None,
        }

    system_instruction = build_system_instruction()

    if DASHBOARD_AI_PROVIDER == "gemini":

        return ask_gemini(
            messages,
            system_instruction,
        )

    if DASHBOARD_AI_PROVIDER in ("openai", "compatible"):

        return ask_openai(
            messages,
            system_instruction,
        )

    raise RuntimeError(
        "Provider AI tidak dikenali."
    )

# ==========================================
# BAGIAN 12: VALIDASI PESAN
# ==========================================

class Msg(BaseModel):

    role: Literal["user", "assistant"]

    content: str = Field(
        min_length=1,
        max_length=8000,
    )

class ChatIn(BaseModel):

    messages: list[Msg] = Field(
        min_length=1,
        max_length=40,
    )

# ==========================================
# BAGIAN 13: ENDPOINT CHATBOT
# ==========================================

@router.post("/api/chat")
def post_chat(body: ChatIn):

    if body.messages[0].role != "user":

        raise HTTPException(
            status_code=400,
            detail="Pesan pertama harus berasal dari pengguna.",
        )

    if body.messages[-1].role != "user":

        raise HTTPException(
            status_code=400,
            detail="Pesan terakhir harus berasal dari pengguna.",
        )

    messages = [
        message.model_dump()
        for message in body.messages
    ]

    try:

        result = ask(messages)

        reply = (
            result.get("reply")
            or "(tidak ada jawaban)"
        )

    except errors.APIError as error:

        print(f"[GEMINI] Kesalahan API: {error}")

        raise HTTPException(
            status_code=502,
            detail=(
                "Gagal menghubungi Google Gemini. "
                "Periksa API key, model, dan koneksi."
            ),
        )

    except OpenAIError as error:

        print(
            f"[OPENAI-COMPATIBLE] Kesalahan API: {error}"
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Gagal menghubungi layanan OpenAI-compatible. "
                "Periksa BASE_URL, API key, dan model."
            ),
        )

    except Exception as error:

        print(
            f"Kesalahan pada proses chatbot: {error}"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Terjadi kesalahan saat memproses "
                "pertanyaan chatbot."
            ),
        )

    return {
        "reply": reply,
        "stats": result.get("stats"),
    }