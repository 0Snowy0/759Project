#!/usr/bin/env python3
"""Reproduce ECE 759 performance analysis from the two supplied benchmark CSVs.

Dependencies: pandas, numpy, matplotlib.
Usage:
  python analyze_and_plot.py --fair fair_cpu_gpu_133584.csv \
    --summary fair_cpu_gpu_133584_summary.csv --cuda cuda_multi_direct.csv \
    --out output_dir

Produces publication/slide-ready PNG figures and audit tables. Measured values
are preserved; medians and ranges are descriptive, not confidence intervals.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

COLORS={'serial':'#243b53','openmp-1':'#8ca0b4','openmp-2':'#3796b9',
        'openmp-4':'#16795e','cuda-direct':'#c15c29',
        1:'#24466e',4:'#178079',16:'#be672f'}
MARKERS={'serial':'o','openmp-1':'o','openmp-2':'s','openmp-4':'D','cuda-direct':'^'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':17,
                     'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':True,
                     'axes.linewidth':0.6,'axes.edgecolor':'#b2bcc5',
                     'axes.labelcolor':'#30465a','xtick.color':'#42556a',
                     'ytick.color':'#42556a', 'legend.fontsize':10,
                     'savefig.facecolor':'white','figure.facecolor':'white'})

def fig_base(title, subtitle, xlabel, ylabel, ylim=None):
    fig,ax=plt.subplots(figsize=(12.8,7.1))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    fig.subplots_adjust(left=0.102,right=0.968,top=0.80,bottom=0.18)
    ax.text(0.0,1.14,title,transform=ax.transAxes,fontsize=19,fontweight='bold',color='#183851')
    ax.text(0.0,1.065,subtitle,transform=ax.transAxes,fontsize=10.8,color='#63798b')
    ax.set_xlabel(xlabel,labelpad=12)
    ax.set_ylabel(ylabel,labelpad=14)
    ax.tick_params(length=0,pad=9)
    if ylim is not None: ax.set_ylim(*ylim)
    return fig,ax

def save(fig,ax,out,name,footnote,legend=True,legend_ncol=2):
    if legend:
        ax.legend(frameon=False,ncol=legend_ncol,loc='upper left',bbox_to_anchor=(0,1.005),columnspacing=2.4,handlelength=2.2)
    fig.text(0.10,0.047,footnote,fontsize=9,color='#708292',va='top')
    fig.savefig(out/f'{name}.png',dpi=190,facecolor='white')
    plt.close(fig)

def metric(fair,ns,tc,imp,col):
    return np.array([fair[(fair.candidate_count==n)&(fair.target_count==tc)&(fair.implementation==imp)][col].median() for n in ns])

def range_metric(fair,ns,tc,imp,col):
    lo=np.array([fair[(fair.candidate_count==n)&(fair.target_count==tc)&(fair.implementation==imp)][col].min() for n in ns])
    hi=np.array([fair[(fair.candidate_count==n)&(fair.target_count==tc)&(fair.implementation==imp)][col].max() for n in ns])
    return lo,hi

def line_range(ax,x,med,lo,hi,label,color,marker='o',log=False,lw=2.8):
    ax.plot(x,med,color=color,label=label,lw=lw,marker=marker,markersize=8,solid_capstyle='round',zorder=4)
    if lo is not None:
        ax.fill_between(x,lo,hi,color=color,alpha=.10,linewidth=0,zorder=1)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fair',type=Path,required=True)
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--cuda',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();o=a.out;o.mkdir(parents=True,exist_ok=True)
    r=pd.read_csv(a.fair);s=pd.read_csv(a.summary);c=pd.read_csv(a.cuda)
    assert len(r)==225 and len(s)==45 and len(c)==81, 'Unexpected record count'
    assert (r.hashes_computed==r.candidate_count).all() and (r.found_targets==r.target_count).all()
    assert (c.hashes_computed==c.candidate_count).all() and (c.found_targets==c.target_count).all()
    assert r.groupby(['candidate_count','target_count','implementation']).size().eq(5).all()
    assert c.groupby(['candidate_count','target_count','threads_per_block']).size().eq(3).all()
    key=['candidate_count','target_count','implementation']
    our=r.groupby(key)['process_wall_seconds'].median().rename('recalculated_median').reset_index()
    check=our.merge(s[key+['median_process_wall_seconds']],on=key)
    assert np.allclose(check.recalculated_median,check.median_process_wall_seconds,rtol=1e-10)
    rc=r.copy();rc['speed_mhash']=rc.candidate_count/rc.process_wall_seconds/1e6
    c['kernel_giga']=c.kernel_hashes_per_sec/1e9
    ns=[100_000,1_000_000,10_000_000]
    xs=np.arange(3);xl=[r'$10^5$',r'$10^6$',r'$10^7$']

    # 01 - runtime comparison at one target
    fig,ax=fig_base('Full-process runtime: CPU, OpenMP and CUDA',
        'One MD5 target | 7-digit numeric passwords | five repeated trials','Candidate search-space size','Process wall time (seconds)')
    for imp,name in [('serial','Sequential CPU'),('openmp-2','OpenMP · 2 threads'),('openmp-4','OpenMP · 4 threads'),('cuda-direct','CUDA Direct')]:
        med=metric(r,ns,1,imp,'process_wall_seconds');lo,hi=range_metric(r,ns,1,imp,'process_wall_seconds')
        line_range(ax,xs,med,lo,hi,name,COLORS[imp],MARKERS[imp])
    ax.set_yscale('log');ax.set_xticks(xs,xl);ax.set_ylim(0.004,3)
    save(fig,ax,o,'F01_process_runtime','Bands show min–max across five repeats; medians are markers. Lower is better.')

    # 02 - speedup at one target
    fig,ax=fig_base('End-to-end speedup changes with workload size',
        'Five-run medians relative to Serial CPU | same Euler node and inputs','Candidate search-space size','Speedup vs. Serial CPU (×)',(0,6.05))
    for imp,name in [('openmp-2','OpenMP · 2 threads'),('openmp-4','OpenMP · 4 threads'),('cuda-direct','CUDA Direct')]:
        speed=metric(s,ns,1,imp,'speedup_vs_serial_process')
        ax.plot(xs,speed,marker=MARKERS[imp],markersize=8,lw=2.8,color=COLORS[imp],label=name)
        if imp=='cuda-direct':
            for i,v in enumerate(speed):ax.annotate(f'{v:.2f}×',(xs[i],v),xytext=(4,10),textcoords='offset points',fontsize=10,color=COLORS[imp],fontweight='bold')
    ax.axhline(1,lw=1.5,ls='--',color='#b0bbc4')
    ax.set_xticks(xs,xl)
    save(fig,ax,o,'F02_process_speedup','Speedup = median(Serial process time) / median(method process time). Higher is better.')

    # 03 - target count vs end to end speedup at N=10m
    fig,ax=fig_base('Multi-target end-to-end speedup (10 million candidates)',
        'Increasing the target count from 1 to 16 | medians across five trials','Number of target hashes','Speedup vs. Serial CPU (×)',(0,6.1))
    ts=[1,4,16]; tpos=np.arange(len(ts))
    for imp,name in [('openmp-2','OpenMP · 2 threads'),('openmp-4','OpenMP · 4 threads'),('cuda-direct','CUDA Direct')]:
        q=np.array([float(s[(s.candidate_count==10_000_000)&(s.target_count==m)&(s.implementation==imp)].speedup_vs_serial_process.iloc[0]) for m in ts])
        ax.plot(tpos,q,marker=MARKERS[imp],markersize=9,lw=3,color=COLORS[imp],label=name)
        if imp=='cuda-direct':
            for i,v in enumerate(q): ax.annotate(f'{v:.2f}×',(tpos[i],v),xytext=(0,10),textcoords='offset points',fontsize=10,ha='center',color=COLORS[imp],weight='bold')
    ax.axhline(1,color='#bbc3ce',ls='--',lw=1.1)
    ax.set_xticks(tpos,['1','4','16'])
    save(fig,ax,o,'F03_multitarget_process_speedup','Process-time speedup is relative to Serial CPU with the same target count.')

    # 04 - omp scalability
    fig,ax=fig_base('OpenMP: scaling from one to four logical threads',
        'Each workload is benchmarked on the same four allocated logical CPUs','OpenMP thread count','Speedup vs. Serial CPU (×)',(0,4.45))
    for n,col,mark in [(100000,'#7393a7','o'),(1000000,'#2b8992','s'),(10000000,'#16795e','D')]:
        q=[float(s[(s.candidate_count==n)&(s.target_count==1)&(s.implementation==f'openmp-{j}')].speedup_vs_serial_process.iloc[0]) for j in [1,2,4]]
        ax.plot([1,2,4],q,marker=mark,markersize=8,lw=2.8,color=col,label=f'N = {n:,}')
    ax.plot([1,2,4],[1,2,4],color='#aab4bc',ls='--',lw=1.5,label='Ideal linear scaling')
    ax.set_xticks([1,2,4])
    save(fig,ax,o,'F04_openmp_scalability','OpenMP thread counts are logical threads; ideal 4× is a reference, not a prediction.')

    # 05 - cuda kernel candidate scaling
    fig,ax=fig_base('CUDA Direct: kernel throughput vs. search space',
        '128 threads/block | three CUDA runs per configuration','Candidate search-space size','Kernel throughput (billion MD5/s)',(0,4.35))
    for m in [1,4,16]:
        df=c[(c.target_count==m)&(c.threads_per_block==128)]
        vals=np.array([df[df.candidate_count==n].kernel_giga.median() for n in ns])
        lo=np.array([df[df.candidate_count==n].kernel_giga.min() for n in ns]);hi=np.array([df[df.candidate_count==n].kernel_giga.max() for n in ns])
        line_range(ax,xs,vals,lo,hi,f'{m} '+('target' if m==1 else 'targets'),COLORS[m],['o','s','^'][[1,4,16].index(m)])
    ax.set_xticks(xs,xl)
    save(fig,ax,o,'F05_cuda_kernel_scaling','CUDA-event kernel time excludes CUDA setup, memory operations and process startup.')

    # 06 - cuda block config
    fig,ax=fig_base('CUDA Direct: 128 threads/block leads at 10 million',
        'Varying CUDA block size | 1, 4 and 16 target hashes','CUDA threads per block','Kernel throughput (billion MD5/s)',(0,4.25))
    blocks=[128,256,512]; bpos=np.arange(3)
    for m in [1,4,16]:
        df=c[(c.target_count==m)&(c.candidate_count==10_000_000)]
        vals=np.array([df[df.threads_per_block==b].kernel_giga.median() for b in blocks])
        lo=np.array([df[df.threads_per_block==b].kernel_giga.min() for b in blocks]);hi=np.array([df[df.threads_per_block==b].kernel_giga.max() for b in blocks])
        line_range(ax,bpos,vals,lo,hi,f'{m} '+('target' if m==1 else 'targets'),COLORS[m],['o','s','^'][[1,4,16].index(m)])
    ax.set_xticks(bpos,[str(k) for k in blocks])
    save(fig,ax,o,'F06_cuda_block_size','128 is best among the three block sizes tested; the hardware bottleneck is not yet profiled.')

    # 07 - target lookup cost
    fig,ax=fig_base('CUDA Direct: 16 targets reduce kernel throughput by 6.4%',
        '10 million candidates | 128 threads/block | one MD5 per candidate','Number of targets','Kernel throughput (billion MD5/s)',(0,4.2))
    df=c[(c.candidate_count==10_000_000)&(c.threads_per_block==128)]
    med=np.array([df[df.target_count==m].kernel_giga.median() for m in ts]);lo=np.array([df[df.target_count==m].kernel_giga.min() for m in ts]);hi=np.array([df[df.target_count==m].kernel_giga.max() for m in ts])
    ax.plot(tpos,med,color='#197e77',lw=3.5,marker='o',markersize=10)
    ax.fill_between(tpos,lo,hi,color='#197e77',alpha=.12)
    for i,v in enumerate(med):ax.annotate(f'{v:.3f}',(i,v),xytext=(0,13),textcoords='offset points',ha='center',color='#176f6b',fontsize=13,weight='bold')
    ax.set_xticks(tpos,['1','4','16'])
    save(fig,ax,o,'F07_cuda_target_scaling','Single 64-round MD5 is computed per candidate; full 16-byte digest is compared to each target.',legend=False)

    # 08 - timing layers
    fig,ax=fig_base('A fast kernel does not imply a fast process',
        '10 million candidates | CUDA Direct | 128 threads/block | 5-run medians','Target hashes','Measured time (milliseconds, log scale)')
    js=np.arange(3);w=.22
    vals={
        'CUDA kernel only':[s[(s.candidate_count==10_000_000)&(s.target_count==m)&(s.implementation=='cuda-direct')].median_cuda_kernel_seconds.iloc[0]*1000 for m in ts],
        'Search API':[s[(s.candidate_count==10_000_000)&(s.target_count==m)&(s.implementation=='cuda-direct')].median_search_api_seconds.iloc[0]*1000 for m in ts],
        'Whole process':[s[(s.candidate_count==10_000_000)&(s.target_count==m)&(s.implementation=='cuda-direct')].median_process_wall_seconds.iloc[0]*1000 for m in ts],
    }
    for off,(label,numbers) in enumerate(vals.items()):
        bars=ax.bar(js+(off-1)*w,numbers,w,fc=['#7aa4b7','#32938d','#c15c29'][off],label=label)
        for b,v in zip(bars,numbers):ax.text(b.get_x()+b.get_width()/2,v*1.10,f'{v:.1f}',ha='center',va='bottom',fontsize=9,color='#30465a')
    ax.set_yscale('log');ax.set_ylim(0.8,1000);ax.set_xticks(js,['1','4','16'])
    save(fig,ax,o,'F08_timing_layers','Different timing scopes: process startup is included only in whole-process timing.',legend_ncol=3)

    # 09 - process-time variation, contextual QA
    fig,ax=fig_base('GPU process startup exhibits visible run-to-run variation',
        '10 million candidates, one target | individual trial process wall times','Measured repetition','Whole-process runtime (seconds)',(0,1.66))
    for imp,name in [('cuda-direct','CUDA Direct'),('openmp-4','OpenMP · 4 threads'),('serial','Serial CPU')]:
        d=r[(r.candidate_count==10_000_000)&(r.target_count==1)&(r.implementation==imp)].sort_values('repeat')
        ax.plot(np.arange(1,6),d.process_wall_seconds.values,marker=MARKERS[imp],lw=2.6,markersize=8,color=COLORS[imp],label=name)
    ax.set_xticks([1,2,3,4,5]);
    save(fig,ax,o,'F09_repeat_variability','The CUDA five-run median is less sensitive to fast/slow process initialization outliers.')

    # Auditable data summaries
    sc=c.groupby(['candidate_count','target_count','threads_per_block']).agg(n_repeats=('repeat','size'),
        median_kernel_seconds=('kernel_seconds','median'),min_kernel_seconds=('kernel_seconds','min'),max_kernel_seconds=('kernel_seconds','max'),
        median_kernel_giga_hash_s=('kernel_giga','median'),median_api_seconds=('wall_seconds','median')).reset_index()
    sc.to_csv(o/'cuda_configuration_summary.csv',index=False)
    s.to_csv(o/'fair_configuration_summary.csv',index=False)
    info={'count_fair':len(r),'count_cuda':len(c),'groups_fair':len(s),'groups_cuda':len(sc),
          'all_hash_counts_valid':bool((r.hashes_computed==r.candidate_count).all() and (c.hashes_computed==c.candidate_count).all()),
          'all_targets_found':bool((r.found_targets==r.target_count).all() and (c.found_targets==c.target_count).all()),
          'fair_repeats':5,'cuda_repeats':3,
          'timing_definition':'Fair speedup uses medians of full process wall time, never kernel-only time',
          'ranges':'Min-max across repeats; not confidence intervals',
          'gpu_fastest_block_10m':128}
    (o/'validation.json').write_text(json.dumps(info,indent=2)+'\n')
    print('Saved 9 figures and audit tables to',o)

if __name__=='__main__':main()
