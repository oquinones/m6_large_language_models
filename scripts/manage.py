"""Tareas del proyecto: preparar, comprobar, indexar y abrir las interfaces.

``setup.ps1`` lo ejecuta fuera de ``.venv``, que puede no existir todavía, así
que solo usa la biblioteca estándar.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ("setup", "check", "index", "notebook", "app")


def run(command: list[str]) -> None:
    """Ejecuta una orden en la raíz del proyecto y falla si ella falla."""
    subprocess.run(command, cwd=ROOT, check=True)  # noqa: S603


def create_env_file() -> None:
    """Crea ``.env`` a partir de la plantilla solo si no existe."""
    template = (ROOT / ".env.example").read_bytes()
    try:
        # El modo exclusivo impide sobrescribir un .env creado entretanto.
        with (ROOT / ".env").open("xb") as target:
            target.write(template)
    except FileExistsError:
        print(".env ya existe: no se modifica.", flush=True)
    else:
        print(
            "Se ha creado .env a partir de .env.example: "
            "escribe en él tu OPENAI_API_KEY.",
            flush=True,
        )


def check(uv: str, python: str) -> None:
    """Comprueba que ``.venv`` coincide con ``uv.lock`` y que funciona."""
    run(
        [uv, "sync", "--locked", "--all-groups", "--check", "--python", python]
    )
    run([uv, "run", "--no-sync", "python", "scripts/check_environment.py"])


def perform(action: str, uv: str, extra: list[str]) -> None:
    """Ejecuta las órdenes de una acción y para en la primera que falle."""
    text = (ROOT / "environment.json").read_text(encoding="utf-8")
    config = json.loads(text)
    python = config["python"]
    # --no-sync evita que uv retire grupos ya instalados en .venv.
    project_run = [uv, "run", "--no-sync"]
    if action == "setup":
        run([uv, "sync", "--locked", "--all-groups", "--python", python])
        create_env_file()
        check(uv, python)
    elif action == "check":
        check(uv, python)
    elif action == "index":
        run([*project_run, "python", "-m", "rag_tenerife.ingestion"])
        run([*project_run, "python", "-m", "rag_tenerife.retrieval", "index"])
    elif action == "notebook":
        jupyter = ["--with", "jupyterlab", "jupyter", "lab"]
        run([*project_run, *jupyter, config["notebook"]])
    else:
        # rag-tenerife, y no streamlit run, limita la escucha a 127.0.0.1.
        run([*project_run, "rag-tenerife", *extra])


def main(argv: list[str] | None = None) -> int:
    """Interpreta ``--uv RUTA [ACCIÓN [ARGUMENTOS...]]`` y la ejecuta."""
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Tareas del proyecto.")
    parser.add_argument("--uv", required=True, help="ruta de uv")
    parser.add_argument(
        "action", nargs="?", default="setup", choices=ACTIONS, help="acción"
    )
    # Lo que sigue a la acción no pasa por argparse, que eliminaría un «--».
    args, extra = parser.parse_args(argv[:3]), argv[3:]
    if extra and args.action != "app":
        print(
            f"Error: la acción «{args.action}» no admite argumentos extra.",
            file=sys.stderr,
        )
        return 2
    try:
        perform(args.action, args.uv, extra)
    except subprocess.CalledProcessError as error:
        print(
            f"Error: ha fallado una orden de «{args.action}» "
            f"(código {error.returncode}).",
            file=sys.stderr,
        )
        return error.returncode
    except (OSError, ValueError, KeyError) as error:
        print(
            f"Error: no se ha podido completar «{args.action}»: {error}",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print("Interrumpido.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
