from vectordb_bench import config
import ujson
import pathlib

_price_file = pathlib.Path(config.RESULTS_LOCAL_DIR, "dbPrices.json")
if not _price_file.exists():
    _price_file = pathlib.Path(__file__).resolve().parents[2] / "results" / "dbPrices.json"
with open(_price_file) as f:
    DB_DBLABEL_TO_PRICE = ujson.load(f)
