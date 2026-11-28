"""Fixtures dos testes de integração: app real, banco temporário, dataset sintético."""
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.helpers import write_movielens_csv


@pytest.fixture()
def client(tmp_path):
    write_movielens_csv(tmp_path)  # evita download durante os testes
    settings = Settings(data_dir=tmp_path, auto_download=False)
    with TestClient(create_app(settings)) as c:  # `with` dispara o lifespan (carga do banco)
        yield c
