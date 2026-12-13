"""Plot the reproduced 700-step notebook case, without changing its solver."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits
from reproduce_cfdpython import pressure_matrix, full_flow

ROOT=Path(__file__).resolve().parent
with threadpool_limits(limits=1):
    a=pressure_matrix()
    flow,_=full_flow(700,'upstream_50_Jacobi',a,splu(a.tocsc()))
x=np.linspace(0,2,41)
xx,yy=np.meshgrid(x,x)
fig,axes=plt.subplots(1,2,figsize=(6.8,2.35),layout='constrained')
speed=np.hypot(flow['u'],flow['v'])
im=axes[0].contourf(xx,yy,speed,levels=20,cmap='viridis')
axes[0].quiver(xx[::3,::3],yy[::3,::3],flow['u'][::3,::3],flow['v'][::3,::3],color='white',scale=8,width=.004)
axes[0].set_title('Velocity after 700 steps',fontsize=10)
fig.colorbar(im,ax=axes[0],label='Speed')
im=axes[1].contourf(xx,yy,flow['p'],levels=20,cmap='coolwarm')
axes[1].set_title('Pressure',fontsize=10)
fig.colorbar(im,ax=axes[1],label='Pressure')
for ax in axes:
    ax.set(xlabel='x',ylabel='y',aspect='equal',xlim=(0,2),ylim=(0,2))
    ax.tick_params(labelsize=8)
fig.savefig(ROOT/'cavity_flow.png',dpi=300)
(ROOT/'figure_data_summary.json').write_text(json.dumps({'source':'Pinned CFDPython Step11 original50Jacobi iteration case',
    'nt':700,'max_speed':float(speed.max()),'pressure_min':float(flow['p'].min()),'pressure_max':float(flow['p'].max()),
    'u_l2':float(np.linalg.norm(flow['u'])),'v_l2':float(np.linalg.norm(flow['v']))},indent=2)+'\n')
print('Saved cavity_flow.png from the actual reproduced notebook fields.')
