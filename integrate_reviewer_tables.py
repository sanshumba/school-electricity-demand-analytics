from pathlib import Path
import pandas as pd, numpy as np, re
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
p=Path(sys.argv[1]).resolve(); r=p/'reviewer_results'; t=(p/'main.tex').read_text()
def read(n): return pd.read_csv(r/(n+'.csv'))
def tab(cap,heads,rows):
 return '\\begingroup\\small\\setlength{\\tabcolsep}{4pt}\\begin{longtable}{'+ 'l'*len(heads)+'}\\caption{'+cap+'}\\\\\\toprule\n'+' & '.join(heads)+' \\\\ \\midrule\\endhead\n'+'\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)+'\n\\bottomrule\\end{longtable}\\endgroup\n'
def replace_table(prefix,new):
 global t
 a=t.index('\\caption{'+prefix); b=t.rfind('\\begingroup',0,a); e=t.index('\\endgroup',a)+len('\\endgroup'); t=t[:b]+new+t[e:]
def fmt(x):return f'{x:.4f}'
q=read('P1_review_summary').query("population=='all' and stratum=='all'").set_index('model'); c=read('P1_checkpoint_comparison'); assert len(c)==1944 and c[['max_val_difference','max_test_difference']].to_numpy().max()==0
h=read('historical_p0_matched_summary'); assert (h.n==415586).all(); i=read('school_day_interaction').iloc[0]; z=read('wp3_inference').query("population=='availability' and outcome=='zero_fraction' and spec=='season' and term=='high_loadshedding' and method in ['DK7','DK14','DK28']")
method=r'''\paragraph{Replication and validation-only recalibration.} The P1 grid was refitted with the same seeded specification, retaining unsorted, untruncated validation and test quantiles. Four processing variants were evaluated on identical predictions: raw, non-negative truncation, sorting, and sorting followed by truncation. Processed arrays were compared elementwise with the unified checkpoints. For each origin and each validation-selected local, pooled or blended model, the empirical residual correction is
\begin{equation}
\delta_{\tau,k}=\operatorname{Quantile}_{\tau}\{y_j-\widehat q_{\tau,j}:j\in V_k,\ y_j\ge0,\ y_j\text{ finite}\},\qquad
\widetilde{\mathbf q}_{t}=\max\{0,\operatorname{sort}(\widehat{\mathbf q}_{t}+\boldsymbol\delta_k)\}.
\end{equation}
Here $V_k$ is the preceding 14-day validation window. Corrections use validation predictions from models trained before that window; test predictions use models refitted before the origin. The same validation window selects configurations and offsets; test outcomes are not used. This is empirical residual recalibration, not a finite-sample coverage guarantee. The original forecasts remain the primary comparison; recalibrated forecasts are a sensitivity analysis. The additional P1 refit comprises 27,216 fits, separate from the original 63,672.
\paragraph{Archived matched-target sensitivity.} Historical P0 predictions are joined by school and timestamp to the recorded and enhanced targets. Both scores use the finite non-negative recorded-target mask (415,586 observations per model). Predictions are held fixed; the contrast measures evaluation-target sensitivity rather than the effect of retraining on reconstructed data. Archived model labels are retained separately from unified P0 configurations.
'''
t=t.replace('\\subsection{5.2 Scheduling and',method+'\n\\subsection{5.2 Scheduling and',1)
t=t.replace('18 tariff and 48 adaptive contrasts','18 tariff and 25 unique non-deterministic adaptive contrasts').replace('The tie-breaking and tariff tables display selected metrics; the original adjustment includes all tested metrics.','All 18 tie-breaking and 18 tariff contrasts are reported. The adaptive family excludes repeated cost-aware policies and deterministic completion contrasts against immediate consumption. A separate pointwise interaction contrast uses shared school weights and 14-day circular blocks on the full calendar, taking the difference of the two subgroup mean paired peak contrasts within each draw.')
rows=[]
for k,l in [('raw','Raw'),('clip','Truncated'),('sort','Sorted'),('sort_clip','Sorted and truncated')]:
 a=q.loc[k+'__pooled_d5_t100'];rows.append([l,*[fmt(a[x]) for x in ['mae','pinball','cov80','width80']]])
new=tab('P1 pooled depth 5, 100 trees: processing sensitivity on identical predictions.',['Processing','MAE','Pinball','Cov. 80','Width'],rows)
new+='All 1,944 P1 checkpoint comparisons have zero maximum absolute validation and test differences after sorting and truncation. None of the four variants reproduces the earlier pooled depth-5 pinball loss (0.1717); sorting and truncation alone do not explain the historical difference. The reproducible unified results are used for primary inference.\n'
rows=[]
for k,l in [('local','Local'),('pooled','Pooled'),('blend','Blend')]:
 for m,lab in [('sort_clip__'+k+'_selected','Original'),('calibrated__'+k,'Recalibrated')]:
  a=q.loc[m];rows.append([l,lab,*[fmt(a[x]) for x in ['mae','pinball','cov50','cov80','cov90','width80']]])
new+=tab('Validation-only P1 recalibration on 415,586 recorded targets; coverage as fractions, errors and width in kWh.',['Model','Version','MAE','Pinball','50\\%','80\\%','90\\%','Width'],rows)
new+='The blend moves from 86.39\\% to 82.74\\% coverage at nominal 80\\%, reducing absolute coverage error by approximately 57\\%. Its width falls from 2.6980 to 2.6114 kWh and pinball loss from 0.173920 to 0.173511, while MAE increases from 0.474710 to 0.477056. These are descriptive improvements, not adjusted superiority tests; persistence remains sharper.\n'
labels={'local':'Local GBT','pooled':'Pooled GBT','partial':'Archived blend','calibrated':'Archived calibrated GBT','hist_local':'Local histogram GBT','hist_pooled':'Pooled histogram GBT','hist_partial':'Histogram blend','hist_calibrated':'Calibrated histogram','hist_matched':'Histogram (archive matched)','pooled_matched':'Pooled (archive matched)','historical':'Historical quantiles'}
rows=[]
for m,g in h.groupby('model'):
 a=g.set_index('target'); e=a.loc['enhanced'];b=a.loc['recorded'];rows.append([labels[m],fmt(e.mae),fmt(b.mae),f'{100*(b.mae/e.mae-1):.2f}',fmt(e.pinball),fmt(b.pinball)])
new+=tab('Archived P0 predictions rescored on identical 415,586 timestamps; errors in kWh. Archive matched labels identify historical configurations, not the evaluation mask.',['Archive model','MAE enh.','MAE rec.','Rise (\\%)','PB enh.','PB rec.'],rows)
new+='Holding archived local GBT predictions fixed, MAE rises by 80.29\\% when recorded rather than enhanced targets are used (0.4788 to 0.8632 kWh). This establishes sensitivity to target representation on a common mask, not a causal reconstruction or retraining effect.\n'
a=t.index('The P0 enhanced and recorded scores');b=t.index('\\begin{longtable}',a);t=t[:a]+'The unified P0 aggregate scores retain unequal masks; the separate archived comparison below controls the evaluation mask.\n'+new+t[b:]
for name,prefix,cap in [('tie_break','Adjusted tie-breaking peak contrasts','All 18 tie-breaking contrasts (first minus second); Bonferroni-adjusted 95\\% intervals.'),('tariff_contrasts','Adjusted tariff savings contrasts','All 18 tariff contrasts (first minus second); Bonferroni-adjusted 95\\% intervals.')]:
 d=read(name);rows=[]
 for a in d.itertuples():
  row=([{'all':'All days','yes':'School','no':'Non-school'}[a.stratum]] if name=='tie_break' else [])+[a.a.replace('_',' '),a.b.replace('_',' '),a.metric.replace('_',' '),fmt(a.difference),fmt(a.low),fmt(a.high)];rows.append(row)
 replace_table(prefix,tab(cap,(['Days'] if name=='tie_break' else [])+['First','Second','Metric','Diff.','Lower','Upper'],rows))
d=read('adaptive_contrasts');assert len(d)==25 and (d.family==25).all();replace_table('Adaptive contrasts',tab('Adaptive contrasts (first minus reference); 25 unique tests, Bonferroni-adjusted 95\\% intervals. Savings in ZAR, peak in kWh per interval, completion as fraction.',['Policy','Threshold','Ref.','Metric','Diff.','Lower','Upper'],[[a.policy.replace('_',' '),str(a.threshold) if a.policy=='adaptive' else '--',a.baseline,a.metric.replace('_',' '),fmt(a.difference),fmt(a.low),fmt(a.high)] for a in d.itertuples()]))
t=t.replace('The difference between subgroup point estimates is 0.1799 kWh; no interaction inference is claimed.',f'The direct non-school-minus-school interaction is {i.difference:.4f} kWh per interval (pointwise 95\\% bootstrap interval {i.low:.4f}--{i.high:.4f}; {int(i.valid_draws):,} valid draws), supporting a larger benefit on non-school days relative to the solver-selected cost-only allocation.')
t=t.replace('School-day contrasts are inconclusive; lower available slack is consistent with this pattern, but a formal subgroup interaction has not been tested.','School-day contrasts are inconclusive, but the direct interaction supports a larger benefit on non-school days. Lower available slack is consistent with this pattern; it does not establish mediation.')
t=t.replace('P0 is retrospective and cannot establish prospective performance or isolate target reconstruction from evaluation-mask differences.','P0 is retrospective and cannot establish prospective performance. Archived common-mask rescoring isolates evaluation-target differences, not the effect of reconstruction on training.')
t=t.replace('The shock-response results','The supply-condition associations').replace('The three evaluations share the institutional dataset but do not constitute a deployed sequential pipeline.','').replace('use quantile loss, 100 estimators and\nseed 42.','use quantile loss and seed 42. The fixed retrospective conventional GBT uses 100 estimators; the prospective grid uses staged predictions from 200-tree fits.')
t=t.replace('the indicators overlap.','the indicators overlap. Thus $\\beta_H$ contrasts stages 4--5 with stages 0--3, and $\\beta_H+\\beta_G$ contrasts stage 6 with stages 0--3.')
t=t.replace('Pooled performance continues to improve at the upper grid boundary;','The largest pooled configuration is selected in 22 of 24 protocol-origin combinations. Pooled performance continues to improve at the upper grid boundary;')
t=t.replace('Cost-preserving tie-breaking reduces realised peaks on non-school days, with inconclusive school-day effects.','Validation-only recalibration reduces blended 80\\% coverage error from 6.39 to 2.74 percentage points. Archived common-mask rescoring increases local GBT MAE by 80.29\\% on recorded rather than enhanced targets. Uniform allocation has a larger peak benefit on non-school days (interaction 0.180 kWh per interval; 95\\% interval 0.121--0.252).')
t=t.replace('Across the full dataset, zero replacement accounts','Recorded-zero fraction is 7.71 percentage points higher in stages 4--5 than stages 0--3 (DK14 pointwise 95\\% interval 5.91--9.51). Across the full dataset, zero replacement accounts',1)
t=t.replace('Direct reconstruction coefficient differences exclude','Archived common-mask rescoring demonstrates evaluation-target sensitivity; validation-only recalibration improves aggregate 80\\% coverage but slightly worsens median accuracy. The recorded-zero association (7.71 percentage points, DK14 interval 5.91--9.51) supports measurement audits. Direct reconstruction coefficient differences exclude')
t=t.replace('The reported results use the unified rerun rather than earlier experimental batches.','Primary results use the unified rerun, with a separately identified P1 replication and recalibration and archived P0 common-mask rescoring. The additional results and scripts are supplied separately.')
t=t.replace('The denominator is all expected intervals. This supports measurement audits, not causal outage classification.','The denominator is all expected intervals. This supports measurement audits, not causal outage classification.\n'+tab('Recorded-zero fraction association (stage 4--5 versus 0--3); pointwise 95\\% intervals in percentage points.',['Estimator','Estimate','Lower','Upper'],[[a.method,*[f'{100*x:.2f}' for x in [a.estimate,a.low,a.high]]] for a in z.itertuples()]))
t=t.replace('adaptive & 0.9000 & 1.0000','Fixed & -- & 0.9925 & 0.0000 & -1.3117 & 0.2367 \\\\ \nImmediate & -- & 1.0000 & -- & 0.0000 & 0.0000 \\\\ \nadaptive & 0.9000 & 1.0000',1)
# updated calibration plot
fig,ax=plt.subplots(figsize=(7,4)); ax.plot([50,80,90],[50,80,90],'k--',label='Ideal');
for k in ['local','pooled','blend']:
 for m,style in [('sort_clip__'+k+'_selected','o-'),('calibrated__'+k,'s--')]:
  ax.plot([50,80,90],100*q.loc[m,['cov50','cov80','cov90']].astype(float).values,style,label=k.title()+(' recalibrated' if m.startswith('calibrated') else ' original'))
ax.set(xlabel='Nominal coverage (%)',ylabel='Empirical coverage (%)');ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(p/'media/calibration_rerun.png',dpi=220);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,2.5));ax.axis('off');ax.text(.5,.83,'School electricity measurements (53 schools)',ha='center',bbox=dict(boxstyle='round',fc='white')); 
for x,title,sub in [(0.17,'WP1: Forecasting','Accuracy and calibration'),(.5,'WP2: Scheduling','Cost, feasibility, recovery'),(.83,'WP3: Operational risk','Measurement and supply')]:
 ax.annotate('',xy=(x,.44),xytext=(.5,.73),arrowprops=dict(arrowstyle='->',color='0.4'));ax.text(x,.31,title+'\n'+sub,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round',fc='white'))
ax.text(.5,.04,'Parallel evaluations; no forecast-to-dispatch coupling',ha='center',fontsize=9);fig.tight_layout();fig.savefig(p/'media/image1.png',dpi=220);plt.close(fig)
(p/'main.tex').write_text(t)
