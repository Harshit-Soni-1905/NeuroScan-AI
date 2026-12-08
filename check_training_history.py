import pandas as pd

df = pd.read_csv('reports/training_history.csv')
print('Columns:', list(df.columns))
if 'epoch' in df.columns:
    print('Epochs:', df['epoch'].tolist()[:5])
    best_idx = df['val_f1'].idxmax()
    print('Best val f1 row:', df.loc[best_idx][['epoch', 'val_f1', 'val_acc']])
    print('All epochs:', df['epoch'].tolist())
