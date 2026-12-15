"""Spark scorecard agrees with a pandas recomputation on a small sample. Skipped without PySpark/Java."""
import shutil

import pytest

pyspark = pytest.importorskip("pyspark")
if not shutil.which("java"):
    pytest.skip("Java is not installed", allow_module_level=True)


def test_scorecard_matches_pandas():
    from pyspark.sql import SparkSession

    from spark.supplier_scorecard import generate, scorecard

    spark = (SparkSession.builder.master("local[2]").config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", "4").getOrCreate())
    try:
        lines = generate(spark, 20_000).cache()
        card = scorecard(lines).toPandas().set_index(["supplier", "month"])
        pdf = lines.select("supplier", "month", "is_late").toPandas()
        expected = pdf.groupby(["supplier", "month"]).agg(orders=("is_late", "size"), late=("is_late", "mean"))
        assert len(card) == len(expected)
        for key, row in expected.iterrows():
            assert card.loc[key, "orders"] == row["orders"]
            assert abs(card.loc[key, "on_time_pct"] - round(100 * (1 - row["late"]), 2)) < 0.011
    finally:
        spark.stop()
