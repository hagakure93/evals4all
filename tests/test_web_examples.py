"""Los ejemplos de las piezas interactivas de la web salen de los datos del curso.

Si cambias el dataset, el corpus o el juez simulado, regenera:

    uv run python scripts/build_web_examples.py
"""

import importlib.util

from conftest import ROOT


def test_web_examples_are_up_to_date():
    spec = importlib.util.spec_from_file_location(
        "build_web_examples", ROOT / "scripts/build_web_examples.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, text in module.build().items():
        on_disk = (ROOT / "web/src/data/examples" / name).read_text(encoding="utf-8")
        assert on_disk == text, (
            f"web/src/data/examples/{name} está desactualizado: "
            "ejecuta scripts/build_web_examples.py"
        )
