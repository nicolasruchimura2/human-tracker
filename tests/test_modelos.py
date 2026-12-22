"""Testes da transferência verificada (sem rede: usa URLs ``file://``)."""

from __future__ import annotations

import hashlib
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

from human_tracker.modelos import DADOS_AVALIACAO, MODELOS, ErroModelo, RecursoRemoto, garantir_recurso


def sha(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


class GarantirRecursoTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.raiz = Path(self._tmp.name)
        self.origem = self.raiz / "servidor"
        self.origem.mkdir()
        self.destino = self.raiz / "modelos"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _publicar(self, nome: str, dados: bytes) -> str:
        caminho = self.origem / nome
        caminho.write_bytes(dados)
        return caminho.as_uri()

    def test_downloads_and_verifies_plain_file(self) -> None:
        dados = b"modelo" * 100
        recurso = RecursoRemoto("x", "teste", "x.bin", self._publicar("x.bin", dados), sha(dados))
        caminho = garantir_recurso(recurso, self.destino)
        self.assertEqual(caminho.read_bytes(), dados)
        self.assertEqual([p.name for p in self.destino.iterdir()], ["x.bin"])  # sem temporários

    def test_extracts_member_from_zip(self) -> None:
        onnx = b"grafo-onnx" * 50
        zip_caminho = self.origem / "pacote.zip"
        with zipfile.ZipFile(zip_caminho, "w") as arquivo:
            arquivo.writestr("20230831/pasta/end2end.onnx", onnx)
            arquivo.writestr("20230831/pasta/pipeline.json", "{}")
        recurso = RecursoRemoto("z", "teste", "m.onnx", zip_caminho.as_uri(), sha(onnx), membro_zip="end2end.onnx")
        self.assertEqual(garantir_recurso(recurso, self.destino).read_bytes(), onnx)

    def test_wrong_hash_is_rejected_and_nothing_is_left(self) -> None:
        recurso = RecursoRemoto("x", "teste", "x.bin", self._publicar("x.bin", b"adulterado"), sha(b"original"))
        with self.assertRaises(ErroModelo):
            garantir_recurso(recurso, self.destino)
        self.assertFalse((self.destino / "x.bin").exists())
        self.assertEqual(list(self.destino.iterdir()), [])

    def test_falls_back_to_mirror(self) -> None:
        dados = b"espelho"
        recurso = RecursoRemoto(
            "x", "teste", "x.bin", (self.origem / "inexistente.bin").as_uri(), sha(dados), espelhos=(self._publicar("x.bin", dados),)
        )
        self.assertEqual(garantir_recurso(recurso, self.destino).read_bytes(), dados)

    def test_corrupted_local_file_is_replaced(self) -> None:
        dados = b"bom"
        recurso = RecursoRemoto("x", "teste", "x.bin", self._publicar("x.bin", dados), sha(dados))
        self.destino.mkdir()
        (self.destino / "x.bin").write_bytes(b"truncad")
        self.assertEqual(garantir_recurso(recurso, self.destino).read_bytes(), dados)

    def test_valid_local_file_is_used_without_network(self) -> None:
        dados = b"local"
        recurso = RecursoRemoto("x", "teste", "x.bin", "file:///nao/existe.bin", sha(dados))
        self.destino.mkdir()
        (self.destino / "x.bin").write_bytes(dados)
        self.assertEqual(garantir_recurso(recurso, self.destino).read_bytes(), dados)


class CatalogoTest(unittest.TestCase):
    def test_every_resource_is_pinned_and_unique(self) -> None:
        recursos = [*MODELOS.values(), *DADOS_AVALIACAO.values()]
        for recurso in recursos:
            self.assertRegex(recurso.sha256, re.compile(r"^[0-9a-f]{64}$"), recurso.nome)
            self.assertNotIn("/latest/", recurso.url, f"{recurso.nome}: use uma versão fixa")
            self.assertTrue(recurso.url.startswith("https://"), recurso.nome)
        self.assertEqual(len({r.ficheiro for r in recursos}), len(recursos))


if __name__ == "__main__":
    unittest.main()
