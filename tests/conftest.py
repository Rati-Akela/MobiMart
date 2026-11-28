import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def stores():
    import pandas as pd

    return pd.read_csv(ROOT / "data" / "stores.csv")


@pytest.fixture(scope="session")
def products():
    from mobimart import data

    return data.generate_products(42)


@pytest.fixture(scope="session")
def sales(products, stores):
    from mobimart import data

    return data.generate_sales(products, stores, 42)
