import httpx
import os
import sys


async def check_ollama():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get("http://localhost:11434/api/tags")
            if resp.status_code == 200:
                models = [m['name'] for m in resp.json().get('models', [])]
                print("✅ Ollama запущена. Модели:", models)
                return True
        return False
    except Exception:
        print("❌ Ollama не отвечает. Запустите приложение.")
        return False


def check_folders():
    dirs = ["data/raw", "data/vectorstore", "outputs", "logs"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✅ Структура папок создана.")
    return True


async def run_doctor():
    print("🩺 Диагностика GeoPhD AI Lab v1.1...\n")
    c1 = check_folders()
    c2 = await check_ollama()
    if c1 and c2:
        print("\n🚀 Система готова к запуску!")
    else:
        print("\n🛑 Есть ошибки.")
        sys.exit(1)


if __name__ == "__main__":
    import asyncio
    asyncio.run(run_doctor())
