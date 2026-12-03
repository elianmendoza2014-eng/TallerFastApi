import requests
from django.conf import settings
from django.shortcuts import render


def index(request):
    contexto = {
        "area_m2": None,
        "valor_formateado": None,
        "error": None,
    }

    if request.method == "POST":
        area_raw = (request.POST.get("area_m2") or "").strip().replace(",", ".")
        try:
            area_valor = float(area_raw)
            if area_valor <= 0:
                contexto["error"] = "Ingresa un área mayor a 0 m²."
                return render(request, "app_prediccion/index.html", contexto)

            url = f"{settings.BACKEND_API_URL.rstrip('/')}/predict"
            respuesta = requests.post(url, json={"AreaM2": area_valor}, timeout=15)
            respuesta.raise_for_status()
            data = respuesta.json()

            contexto["area_m2"] = f"{area_valor:g}"
            if "valor_formateado" in data:
                contexto["valor_formateado"] = data["valor_formateado"]
            else:
                monto = float(data.get("valor_vivienda_cop", 0))
                contexto["valor_formateado"] = f"${monto:,.2f} COP"

        except ValueError:
            contexto["error"] = "Ingresa un número válido para el área (ejemplo: 85.5 o 86)."
        except requests.RequestException:
            contexto["error"] = "No se pudo conectar con la API de predicción. Verifica que el backend esté activo."

    return render(request, "app_prediccion/index.html", contexto)