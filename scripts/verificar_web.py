#!/usr/bin/env python3
"""
Reproduce una petición GET / contra la app web y muestra el traceback si hay error 500.
Ejecutar desde la raíz del proyecto: python scripts/verificar_web.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    from fastapi.testclient import TestClient
    from web.main import app

    client = TestClient(app)
    print("Petición GET / ...")
    try:
        r = client.get("/")
        print(f"Status: {r.status_code}")
        if r.status_code >= 400:
            print("Respuesta (primeros 2000 caracteres):")
            print(r.text[:2000])
        else:
            print("OK. Longitud HTML:", len(r.text))
    except Exception as e:
        import traceback
        print("Excepción al hacer GET /:")
        traceback.print_exc()
        return 1
    return 0 if r.status_code == 200 else 1

if __name__ == "__main__":
    sys.exit(main())
