"""Public panel format and frozen-training regressions."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from public_neural import train
from weekly_market import daily_panel


def test_regional_first_table_and_factor_eof(tmp_path):
    p=tmp_path/"regional.zip"
    with ZipFile(p,"w") as z:
        z.writestr("regional.csv","notes\n ,Lo,Hi\n20010102  ,1.0,2.0\n20010103  ,-99.99,3.0\n\nother\n,Lo,Hi\n20010102,42,42\n")
    df=daily_panel(p)
    assert df.shape==(2,2)
    assert np.isnan(df.Lo.iloc[1]) and df.Hi.iloc[0]==.02
    with ZipFile(p,"w") as z:
        z.writestr("rf.csv",",RF\n20010102,.10")
    assert daily_panel(p).iloc[0,0]==.001


def test_heldout_rewards_cannot_change_training():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(8,8,15))
    obs=rng.normal(size=(8,8))
    succ=rng.normal(size=(8,8,8,15))
    action=np.arange(8)
    dates=pd.date_range("2007-12-27",periods=8).to_numpy()
    a=train((x,action,obs,succ,dates),"all",11,3)
    mask=dates>=np.datetime64("2008-01-01")
    x[mask]=100; obs[mask]=-33; succ[mask]=999
    b=train((x,action,obs,succ,dates),"all",11,3)
    for left,right in zip(a[0].parameters(),b[0].parameters()):
        torch.testing.assert_close(left,right,atol=0,rtol=0)
    np.testing.assert_array_equal(a[1],b[1])
    np.testing.assert_array_equal(a[2],b[2])
