import os
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, 'data', 'methods_comparison_full.csv'))
df['pct'] = df['acc'] * 100
print('Rows:', len(df), '| subjects:', df.subject.nunique(),
      '| methods:', sorted(df.method.unique()))

print('\n=== Overall means across all configurations (%) ===')
print(df.groupby('method')['pct'].agg(['mean', 'std']).round(1))

print('\n=== Configuration x Method (%) ===')
print(df.pivot_table(index='config', columns='method', values='pct').round(1))

print('\n=== Table 2: Means and SD on cfg2 (%) ===')
print(df[df.config == 'cfg2'].groupby('method')['pct'].agg(['mean', 'std']).round(1))

print('\n=== Pairwise comparisons on cfg2 (vs ts_lda) ===')
sub = df[df.config == 'cfg2'].pivot_table(index='subject', columns='method', values='pct')
for m in sub.columns:
    if m == 'ts_lda':
        continue
    _, p = wilcoxon(sub['ts_lda'], sub[m])
    d = sub['ts_lda'].mean() - sub[m].mean()
    print(f'ts_lda vs {m}: diff={d:+.1f} pp, p={p:.4f}')

print('\n=== Configuration effect within each method (Friedman) ===')
for m in sorted(df.method.unique()):
    g = [df[(df.method == m) & (df.config == c)]['pct'].values
         for c in ['cfg1', 'cfg2', 'cfg3', 'cfg4']]
    _, p = friedmanchisquare(*g)
    best = df[df.method == m].groupby('config')['pct'].mean()
    print(f'{m}: best={best.idxmax()} {best.max():.1f}%, '
          f'worst={best.idxmin()} {best.min():.1f}%, '
          f'delta={best.max() - best.min():.1f} pp, p={p:.4f}')

print('\n=== 3.1: Subject-specificity (single source) ===')
sc = df.pivot_table(index='subject', columns='config', values='pct', aggfunc='mean')
best_cfg = sc.idxmax(axis=1)
print('proportions of optimal configurations (%):')
print(best_cfg.value_counts(normalize=True).mul(100).round(1))
best_val = sc.max(axis=1)
print(f'best per subject: mean={best_val.mean():.1f}, std={best_val.std():.1f}, '
      f'median={best_val.median():.1f}')
print(f'proportion >70%: {(best_val > 70).mean() * 100:.1f}%')
n_ep = df.groupby('subject')['n_epochs'].first()
thr = (0.5 + 1.64 * (0.25 / n_ep) ** 0.5) * 100
print(f'proportion at chance level: {(best_val <= thr).mean() * 100:.1f}%')