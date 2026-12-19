"""Transferência segura de modelos utilizados pelos rastreadores."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

registo = logging.getLogger(__name__)


def garantir_modelo(
    caminho: Path,
    url: str,
    descricao: str,
    tamanho_minimo: int = 1_000_000,
) -> Path:
    """Garante que o modelo existe e evita deixar ficheiros parciais."""
    if caminho.exists() and caminho.stat().st_size > tamanho_minimo:
        return caminho
    caminho.parent.mkdir(parents=True, exist_ok=True)
    registo.info("A transferir o modelo %s...", descricao)
    caminho_temporario: Path | None = None
    try:
        with urllib.request.urlopen(url, timeout=60) as resposta, tempfile.NamedTemporaryFile(
            delete=False, dir=caminho.parent, suffix=".tmp"
        ) as temporario:
            caminho_temporario = Path(temporario.name)
            shutil.copyfileobj(resposta, temporario)
        os.replace(caminho_temporario, caminho)
    except (urllib.error.URLError, OSError, TimeoutError) as erro:
        if caminho_temporario is not None:
            caminho_temporario.unlink(missing_ok=True)
        raise RuntimeError(
            "Não foi possível transferir o modelo. Verifique a ligação à Internet "
            f"ou transfira manualmente:\n  {url}\npara:\n  {caminho}\n(Detalhe: {erro})"
        ) from erro
    registo.info("Modelo guardado em %s", caminho)
    return caminho
