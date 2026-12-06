# общие функции для попыток 9 и 10

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


DATA_HASHES = {
    'train': '8e0e6a86c67846762ed435635fd40bc8992ee59e34f400f93d6ccd848381893d',
    'test': '5e19996cdafd917ae303e9bc98c6de826729b65875dff6cad2b4e17a8b170666',
    'sample_submission': '374ca0fd1a4a8626b9aef5fa36b21e79db52f3cc18e5f67c18de7b96b101da1c',
}

# для каждой попытки храним две суммы: для архива и для ответа
RECIPE_HASHES = {
    'paired-stack': (
        '8a1c2155a3d38fa5fbe43525faa1485c609f144a466893c42e9cf00d4b17d12a',
        'ef88441fbb488eab086cc3f89e988d0d5efdd7d23c00e2a4b693ed17cd7cf893',
    ),
    'context-odds': (
        '8f6180c490413b72a17fc92917935aa4d14e5bfbfb02c80234050277d606cc26',
        'ef333ece2d3115fe2e9f0c6bd5525343c70a1959b05e47d5ad7da16f7de3f69f',
    ),
}

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ASSETS = ROOT / "strict-three"


def check_file(path, expected):
    # проверяем файл по контрольной сумме
    with path.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    if checksum != expected:
        raise ValueError(f"Не совпала контрольная сумма {path.name}")


def read_data():
    # проверяем и читаем три таблицы
    for name, checksum in DATA_HASHES.items():
        check_file(DATA / f"{name}.csv", checksum)
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    sample = pd.read_csv(DATA / "sample_submission.csv")
    # в тесте должны быть другие посты
    assert set(train["text"]).isdisjoint(test["text"])
    assert test["id"].is_unique
    assert sample["id"].is_unique
    assert set(test["id"]) == set(sample["id"])
    return train, test, sample


def prepare_run(version, mode):
    if mode not in {"replay", "train"}:
        raise ValueError("Выберите replay или train")
    # сохраняем каждый запуск в отдельную папку
    runs = ROOT / "notebook-runs"
    runs.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=version + "-", dir=runs))
    if mode == "replay":
        # берём готовые прогнозы
        return run, ASSETS / "kaggle", ASSETS

    # запускаем обучение из архива
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Для обучения нужна CUDA")
    archive = ASSETS / f"one-t4-{version}.zip"
    check_file(archive, RECIPE_HASHES[version][0])
    with ZipFile(archive) as bundle:
        bundle.extractall(run)
    (run / "2a/data").symlink_to(DATA, target_is_directory=True)
    subprocess.run([sys.executable, "reproduce.py", "2a"], cwd=run, check=True)
    [model_dir] = (run / "runs").iterdir()
    return run, model_dir, model_dir


def check_probabilities(values, rows):
    assert values.shape == (rows, 3)
    assert np.isfinite(values).all()
    assert (values >= 0).all()
    # в каждой строке вероятности дают в сумме 1
    np.testing.assert_allclose(values.sum(axis=1), 1, atol=1e-5)


def check_submission(frame, sample, classes):
    assert list(frame.columns) == list(sample.columns) == ["id", "label"]
    assert frame["id"].equals(sample["id"])
    assert frame["id"].is_unique
    assert frame.notna().all().all()
    assert frame["label"].isin(classes).all()


def check_answer(path, version):
    _, answer_checksum = RECIPE_HASHES[version]
    check_file(path, answer_checksum)
