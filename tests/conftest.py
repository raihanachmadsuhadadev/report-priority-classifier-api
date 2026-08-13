import joblib
import pytest

from app import create_app
from train import build_pipeline


@pytest.fixture(scope="session")
def test_model_path(tmp_path_factory):
    texts = [
        "Cat bangku taman mengelupas", "Lampu dekorasi taman mati",
        "Rambu kecil mulai pudar", "Rumput taman perlu dipangkas",
        "Saluran air tersumbat mengganggu warga", "Jalan berlubang menghambat kendaraan",
        "Sampah menumpuk mengganggu akses", "Beberapa lampu jalan mati",
        "Kabel listrik putus menjuntai", "Pohon besar tumbang menutup jalan",
        "Banjir memutus akses utama", "Struktur jembatan hampir roboh",
    ]
    labels = ["low"] * 4 + ["medium"] * 4 + ["high"] * 4
    pipeline = build_pipeline().fit(texts, labels)
    path = tmp_path_factory.mktemp("model") / "test-pipeline.joblib"
    joblib.dump(pipeline, path)
    return path


@pytest.fixture()
def app(test_model_path):
    return create_app({"TESTING": True, "MODEL_PATH": test_model_path})


@pytest.fixture()
def client(app):
    return app.test_client()
