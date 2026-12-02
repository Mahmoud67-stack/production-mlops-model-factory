"""Download the two documented UCI datasets and validate their schemas."""

import csv
import hashlib
import io
import math
from urllib.request import urlopen
from zipfile import ZipFile

BASE = "https://archive.ics.uci.edu/static/public/"
DATASETS = {
    "maintenance": (
        "601/ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset.zip",
        "ai4i2020.csv",
        (
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ),
        "Machine failure",
    ),
    "churn": (
        "563/iranian%2Bchurn%2Bdataset.zip",
        "Customer Churn.csv",
        (
            "Call  Failure",
            "Complains",
            "Subscription  Length",
            "Charge  Amount",
            "Seconds of Use",
            "Frequency of use",
            "Frequency of SMS",
            "Distinct Called Numbers",
        ),
        "Churn",
    ),
}
MAX_BYTES = 4_000_000


def load(use_case):
    route, filename, features, target = DATASETS[use_case]
    url = BASE + route
    with urlopen(url, timeout=20) as response:  # noqa: S310 - fixed HTTPS dataset routes
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("archive exceeded size limit")
    with ZipFile(io.BytesIO(raw)) as archive:
        entry = archive.getinfo(filename)
        if entry.file_size > MAX_BYTES:
            raise ValueError("CSV exceeded size limit")
        text = archive.read(entry).decode("utf-8-sig")
    data = []
    for row in csv.DictReader(io.StringIO(text)):
        normalized = {" ".join(k.split()): v for k, v in row.items()}
        values = [float(normalized[" ".join(name.split())]) for name in features]
        label = int(normalized[target])
        if not all(map(math.isfinite, values)) or label not in {0, 1}:
            raise ValueError("invalid feature or target")
        data.append((values, label))
    return list(features), data, {"source": url, "sha256": hashlib.sha256(raw).hexdigest()}
