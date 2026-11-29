import qlib
from qlib.constant import REG_CN
from qlib.data import D
import pandas as pd

PROVIDER = "/mnt/storage/chenxi/quant/project/data/cn/qlib_bin"
qlib.init(provider_uri=PROVIDER, region=REG_CN, kernels=1)
print("qlib version:", qlib.__version__)
print("provider_uri:", PROVIDER)

cal = D.calendar(freq="day")
print("calendar entries:", len(cal))
print("calendar first date:", str(pd.Timestamp(cal[0]).date()))
print("calendar last date:", str(pd.Timestamp(cal[-1]).date()))
last = str(pd.Timestamp(cal[-1]).date())

for name in ["csi300", "csi500"]:
    inst = D.instruments(market=name)
    # as_list=False -> dict: instrument -> [(start, end), ...] segments inside the window
    seg = D.list_instruments(inst, start_time="2000-01-01", end_time=last, as_list=False)
    print(name + ": unique instruments appearing in history(2000-01-01.." + last + ") =", len(seg))
    lst = D.list_instruments(inst, start_time=last, end_time=last, as_list=True)
    print(name + ": constituents on " + last + " =", len(lst))

df = D.features(D.instruments(market="csi300"), ["$close", "$volume"],
                start_time="2024-01-01", end_time="2024-01-31", freq="day")
print("csi300 panel 2024-01 shape:", df.shape)
print("close NaN ratio in that slice:", float(df["$close"].isna().mean()))
print("head3:")
print(df.head(3))
print("SMOKE_TEST_OK")
