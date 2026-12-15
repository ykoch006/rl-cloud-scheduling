import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',type=Path,default=Path('.'))
parser.add_argument('--out',type=Path,default=Path('figures'))
args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
s=pd.read_csv(args.results/'summary.csv')
runs=[json.loads(line) for line in (args.results/'attempts.jsonl').read_text().splitlines() if line.strip()]
manifest=json.loads((args.results/'manifest.json').read_text()); planned={r['run_id'] for r in manifest['plan']}; latest={r['run_id']:r for r in runs if r['run_id'] in planned}; records=[r for r in latest.values() if r['kind']=='quality' and r['status']=='ok']
policies=['fcfs-backfill','sjf','best-fit','round-robin','random-valid','fcfs-strict']
labels=['FCFS backfill','SJF','Best-fit','Round-robin','Random-valid','Strict FCFS (reference)']
markers=['o','s','^','D','v','x']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':220,'font.family':'DejaVu Sans'})

def draw(name, title, subtitle, xlabel, ylabel, scenarios, x, metric=None, scale=1, extractor=None):
    fig,ax=plt.subplots(figsize=(8.2,5.4)); fig.subplots_adjust(left=.12,right=.97,bottom=.24,top=.83)
    for i,(p,label) in enumerate(zip(policies,labels)):
        vals=[]
        for sc in scenarios:
            if extractor is None:
                row=s[(s.scenario==sc)&(s.policy==p)&(s.metric==metric)].iloc[0]
                vals.append([row.q1*scale,row['median']*scale,row.q3*scale])
            else:
                z=[extractor(r) for r in records if r['spec']['scenario']['id']==sc and r['spec']['policy']==p]
                vals.append(np.percentile([v for v in z if v is not None],[25,50,75])*scale)
        q1,med,q3=np.array(vals).T
        ax.errorbar(x, med, yerr=[med-q1,q3-med], marker=markers[i], markersize=5, capsize=3, lw=1.5, elinewidth=.8, linestyle='--' if p=='fcfs-strict' else '-',label=label,alpha=.9)
    fig.text(.12,.95,title,fontsize=15,weight='bold',ha='left');fig.text(.12,.90,subtitle,fontsize=9,ha='left',color='.35')
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel);ax.set_xticks(x);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.19)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=3,frameon=False,fontsize=8.5)
    fig.text(.12,.025,'Median and interquartile range across 10 workload seeds; strict FCFS is a separate reference.',fontsize=8,color='.35')
    fig.savefig(args.out/(name+'.png'));fig.savefig(args.out/(name+'.svg'));plt.close(fig)

draw('01_burst_sla','SLA violations increase with burst intensity','5 servers · expected mean CPU offered load = 70% · candidate window = 5','Peak arrival-rate multiplier','SLA violations (%)',['reference','burst-2','burst-4'],[1,2,4],'sla_violation_rate',100)
draw('02_load_wait_p95','Tail waiting time increases with offered load','5 servers · steady arrivals · candidate window = 5','Target CPU offered load (%)','Per-run p95 wait (ticks)',['load-0.50','reference','load-0.85','load-0.95'],[50,70,85,95],'wait_p95')
draw('03_cluster_effort','Feasibility checks per job increase with cluster size','Expected CPU offered load = 70% · steady arrivals · candidate window = 5','Number of servers','Feasibility checks per job',['reference','servers-10','servers-25','servers-50'],[5,10,25,50],'can_fit_per_job')
draw('04_cluster_runtime_instrumented','Instrumented simulation runtime versus cluster size','Includes profiling overhead and more jobs at larger sizes; not pure controller latency','Number of servers','Simulation wall time (ms)',['reference','servers-10','servers-25','servers-50'],[5,10,25,50],extractor=lambda r:r['timing']['simulation_wall_ns']/1e6)
draw('05_candidate_window','Candidate-window size and extreme waiting time','5 servers · expected CPU offered load = 70% · steady arrivals','Candidate-window limit','Per-run p99 wait (ticks)',['reference','window-10','window-25'],[5,10,25],'wait_p99')
draw('06_cluster_quality','Tail waiting time decreases as capacity pools grow','Expected CPU offered load = 70% · steady arrivals · candidate window = 5','Number of servers','Per-run p99 wait (ticks)',['reference','servers-10','servers-25','servers-50'],[5,10,25,50],'wait_p99')
# Size-class comparison: grouped point/error plot, all policies represented.
fig,ax=plt.subplots(figsize=(8.2,5.4));fig.subplots_adjust(left=.12,right=.97,bottom=.25,top=.83)
classes=['small','medium','large'];x=np.arange(3)
for i,(p,label) in enumerate(zip(policies,labels)):
    rows=[r for r in records if r['spec']['scenario']['id']=='load-0.95' and r['spec']['policy']==p]
    a=np.array([np.percentile([r['quality']['waits_by_cpu_class'][c]['p95'] for r in rows if r['quality']['waits_by_cpu_class'][c]['p95'] is not None],[25,50,75]) for c in classes]);q1,med,q3=a.T
    ax.errorbar(x+(i-2.5)*.085,med,yerr=[med-q1,q3-med],marker=markers[i],linestyle='none',capsize=3,label=label)
ax.set_xticks(x,['Small: <10','Medium: 10–<30','Large: ≥30']);ax.set_xlabel('Job CPU demand (units)');ax.set_ylabel('Per-run p95 wait (ticks)');ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.19)
fig.text(.12,.95,'Heavy-load waiting times by job size',fontsize=15,weight='bold');fig.text(.12,.90,'5 servers · target CPU offered load = 95% · steady arrivals',fontsize=9,color='.35');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.23),ncol=3,frameon=False,fontsize=8.5);fig.text(.12,.025,'Median and interquartile range across 10 workload seeds; CPU demand defines job size.',fontsize=8,color='.35');fig.savefig(args.out/'07_size_fairness.png');fig.savefig(args.out/'07_size_fairness.svg');plt.close(fig)
