import pandas as pd
from pathlib import Path

def main():
    wd = Path('.').resolve()
    train = pd.read_csv(wd / 'train.csv')
    test = pd.read_csv(wd / 'test.csv')

    if 'ID' not in test.columns:
        raise SystemExit("test.csv must contain 'ID' column")
    if 'Target' not in train.columns:
        raise SystemExit("train.csv must contain 'Target' column")

    majority = train['Target'].mode()[0]
    sub = test[['ID']].copy()
    sub['Target'] = majority
    out = wd / 'submission.csv'
    sub.to_csv(out, index=False)
    print(f"Wrote {out} with constant Target='{majority}' for {len(sub)} rows.")

if __name__ == '__main__':
    main()

