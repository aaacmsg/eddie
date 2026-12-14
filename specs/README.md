# Specs de EDDIE

| Spec | Contenido |
|---|---|
| [outcome.md](outcome.md) | Problema, usuario, resultado esperado y métricas de éxito |
| [architecture.md](architecture.md) | Arquitectura original (enviada al profesor) y final, qué cambió y por qué |
| [business-rules.md](business-rules.md) | 19 reglas que el sistema hace cumplir, con código y pruebas |
| [api.md](api.md) | Herramientas del asistente y del servidor MCP, APIs externas, variables de entorno |
| [acceptance-criteria.md](acceptance-criteria.md) | 36 criterios *Dado / Cuando / Entonces* con su verificación |
| [data-model.md](data-model.md) | SQLite (`decisions`, `runs`), `project.json`, archivos del workspace y del export |

`tests/test_specs.py` comprueba que la API, el modelo de datos y las reglas de negocio sigan alineados con el código. Para regenerar la tabla de herramientas: `python scripts/gen_api_spec.py`.
