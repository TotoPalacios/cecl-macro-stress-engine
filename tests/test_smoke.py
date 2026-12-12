import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import scipy
import sklearn
import statsmodels.api as sm

import cecl_macro_stress_engine


def test_environment_smoke() -> None:
    assert cecl_macro_stress_engine.__version__ == "0.1.0"
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.1, 3.9, 6.2, 8.0]})
    result = sm.OLS(df["y"], sm.add_constant(df["x"])).fit()
    assert result.rsquared > 0.99

    arrow_tbl = pa.Table.from_pandas(df)
    con = duckdb.connect()
    con.register("arrow_tbl", arrow_tbl)
    row_count = con.execute("SELECT count(*) FROM arrow_tbl").fetchone()[0]
    assert row_count == 4
    assert np.__version__ and scipy.__version__ and sklearn.__version__
