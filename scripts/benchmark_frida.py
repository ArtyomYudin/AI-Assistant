import time
import io
import base64
import urllib.request
import json

URL = "http://localhost:8000/v1/embeddings"

def send_request(payload: dict) -> tuple[float, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return elapsed_ms, result

# 1. Короткий поисковый запрос (query)
ms_query, res_q = send_request({
    "input": [{"text": "Как сбросить пароль учетной записи Active Directory через PowerShell?"}],
    "input_type": "query",
    "dense_dim": 2048,
    "return_tokens": True
})
q_tokens = len(res_q["data"][0]["tokens"])
print(f"1. Запрос пользователя (query, {q_tokens} токенов): {ms_query:.1f} мс")

# 2. Длинный текстовый документ (~3000 символов)
long_text = "Инструкция по настройке VPN-подключения и проверке маршрутизации в корпоративной сети ИТО. " * 35
ms_doc, res_d = send_request({
    "input": [{"title": "Регламент VPN", "text": long_text}],
    "input_type": "document",
    "dense_dim": 2048,
    "return_tokens": True
})
d_tokens = len(res_d["data"][0]["tokens"])
print(f"2. Длинный документ (~3000 симв., сжато до {d_tokens} токенов): {ms_doc:.1f} мс")

# 3. Батч из 8 документов одновременно
ms_batch, _ = send_request({
    "input": [{"title": f"Раздел {i}", "text": long_text[:1000]} for i in range(8)],
    "input_type": "document",
    "dense_dim": 2048,
    "return_tokens": True
})
print(f"3. Батч из 8 документов: {ms_batch:.1f} мс ({ms_batch / 8:.1f} мс на документ)")

# 4. Тест картинки (имитация рендера страницы PDF 1000x1400 px), если установлен Pillow
try:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (1000, 1400), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((50, 50), "Схема сети ИТО: IP 10.10.0.1 -> Gateway -> DNS", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    ms_img, res_img = send_request({
        "input": [{"image_base64": img_b64}],
        "input_type": "document",
        "dense_dim": 2048,
        "return_tokens": True
    })
    img_tokens = len(res_img["data"][0]["tokens"])
    print(f"4. Страница PDF как картинка (1000x1400, {img_tokens} токенов): {ms_img:.1f} мс")
except ImportError:
    print("4. Тест картинки пропущен (не установлен Pillow на хосте)")
