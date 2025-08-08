# === [utils/data_loader.py] ===

import pandas as pd

def load_ohlcv_csv(path: str, columns=["open", "high", "low", "close", "volume"], normalize=True) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    df = df[[col for col in columns if col in df.columns]]
    df = df.dropna().reset_index(drop=True)

    if normalize:
        df[columns] = (df[columns] - df[columns].mean()) / (df[columns].std() + 1e-8)

    return df