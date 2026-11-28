from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
r=Path(__file__).resolve().parents[3];o=Path(__file__).parent;a=r/'manuscript/RSC_DD/descriptor_comparison_20261030';d=json.loads((o/'scores.json').read_text());ids=d['eligible_ids'];rows=d['models']
# Read the saved predictions for this calculation. The model need not be trained again to check its
# scores.
anchor=np.load(r/'revision/results/generalization_evaluation/task_065/predictions.npz');ix={str(v):i for i,v in enumerate(anchor['molecule_ids'])};target=anchor['energy_target'][[ix[v] for v in ids]]
# Independent accumulation: average each member's predictions in a loop and
# sum per-molecule errors, rather than reuse the primary scorer's reduction.
for key,row in rows.items():
    p=r/f'outputs/locked_predictions/{key}.npz';assert hashlib.sha256(p.read_bytes()).hexdigest()==row['source_sha256'];z=np.load(p);ix={str(v):i for i,v in enumerate(z['molecule_ids'])};take=[ix[v] for v in ids]
    total=np.zeros_like(target)
    for member in z['energy_prediction']:total+=member[take]/5.0 if member.dtype==np.float64 else member[take].astype(np.float64)/5.0
    for j,env in enumerate(['gas','acetone']):
        err=abs(total[:,j]-target[:,j]);state=np.sum(err,axis=0)/7424
        assert np.allclose(state,row['solvents'][env]['per_state_mae_eV'],rtol=0,atol=1e-12)
        assert abs(float(sum(np.sum(err,axis=1))/(7424*30))-row['solvents'][env]['all30_mae_eV'])<1e-12
saved=json.loads((a/'presentation_data.json').read_text())['energy']
curve_models = [
    (65, 'painn_3d', 'PaiNN'),
    (66, 'graph_baseline_matched_capacity', 'Connectivity'),
    (67, 'graph_unatq_matched_capacity', 'u-NatQ'),
    (68, 'graph_dnatq_matched_capacity', 'd-NatQ'),
    (69, 'descriptor_geometry', 'XGB (295)'),
    (70, 'descriptor_structure_nbo_gs', 'XGB (2,487)'),
]
metrics = []
curve_labels = []
for task_id, condition, label in curve_models:
    directory = r / f'revision/results/generalization_evaluation/task_{task_id:03}'
    run = json.loads((directory / 'run.json').read_text())
    if run['condition'] != condition or run['task_id'] != task_id:
        raise ValueError(f'{label}: expected task {task_id} for {condition} in {directory}')
    metric_file = directory / 'metrics.json'
    content = metric_file.read_bytes()
    if hashlib.sha256(content).hexdigest() != run['output_sha256']['metrics.json']:
        raise ValueError(f'{label}: metrics do not match the run record in {directory}')
    metrics.append(json.loads(content))
    curve_labels.append(label)
curve_labels.append('SchNet')  # Scored separately from the named schnet_3d prediction archive.

anchor_difference=rows['painn_3d']['solvents']['acetone']['all30_mae_eV']-metrics[0]['continuous']['energy']['solvents']['acetone']['pooled']['mae']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':10.5,'pdf.fonttype':42,'axes.linewidth':1,'legend.frameon':False})
labels=['XGBoost (9)','XGBoost (295)','XGBoost (2,487)','Connectivity Graph','u-NatQ','d-NatQ','SchNet','PaiNN','PaiNN + Connectivity','PaiNN + u-NatQ','PaiNN + d-NatQ'];keys=['xgboost_descriptors',None,None,None,None,None,'schnet_3d','painn_3d','painn_baseline_fusion','painn_unatq_fusion','painn_dnatq_fusion']
v=[rows['xgboost_descriptors']['solvents']['acetone']['all30_mae_eV']]+[saved[i]['all30_mae_eV'] for i in [4,5,1,2,3]]+[saved[0]['all30_mae_eV'] if k=='painn_3d' else rows[k]['solvents']['acetone']['all30_mae_eV'] for k in keys[6:]]
colors=['#D95F02']*3+['#1B9E77']*3+['#377EB8']*2+['#E41A1C']*3
fig,(ax,right)=plt.subplots(1,2,figsize=(7.3,4.5),sharey=True,gridspec_kw={'width_ratios':[4.5,1.0],'wspace':.05})
for axis in [ax,right]:
    bars=axis.barh(range(11),v,height=.66,color=colors,edgecolor='black',linewidth=.8)
    for bar,h in zip(bars,['','','','','..','///','','','','..','///']):bar.set_hatch(h)
    for yy,value in enumerate(v):
        if (value<.215 and axis is ax) or (value>.215 and axis is right):axis.annotate(f'{value:.3f}',(value,yy),xytext=(5,0),textcoords='offset points',va='center',fontsize=10)
ax.set_yticks(range(11),labels);ax.invert_yaxis();ax.set_xlim(0,.215);ax.set_xticks([0,.05,.10,.15,.20]);ax.set_xlabel(r'$\Delta E$ MAE (eV, Acetone)');right.set_xlim(.345,.365);right.set_xticks([.352]);right.tick_params(left=False);ax.spines['right'].set_visible(False);right.spines['left'].set_visible(False)
for axis,x in [(ax,1),(right,0)]:axis.plot([x,x],[0,1],transform=axis.transAxes,marker=[(-1,-.6),(1,.6)],markersize=8,linestyle='none',color='black',markeredgewidth=1,clip_on=False)
fig.legend(handles=[Patch(facecolor=c,edgecolor='black',label=l) for c,l in [('#D95F02','Descriptor'),('#1B9E77','Graph Only'),('#377EB8','3D Coordinates'),('#E41A1C','Hybrid')]],ncol=4,loc='upper center',bbox_to_anchor=(.60,1),fontsize=9);fig.subplots_adjust(left=.29,right=.96,bottom=.14,top=.90);fig.savefig(a/'energy_complete.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(4.,5.8))
for k in range(7):
    y=metrics[k]['continuous']['energy']['solvents']['acetone']['by_output'] if k<6 else None
    values=[x['mae'] for x in y] if y else rows['schnet_3d']['solvents']['acetone']['per_state_mae_eV']
    ax.plot(range(1,31),values,label=curve_labels[k],color=['#377EB8','#1B9E77','#1B9E77','#1B9E77','#D95F02','#D95F02','#377EB8'][k],lw=1.35,marker=['D','o','s','^','o','s','^'][k],linestyle=['-','-',':','--','--','-',':'][k],markersize=3,markeredgecolor='black',markeredgewidth=.3)
ax.set(xlabel='Singlet State Index',ylabel=r'$\Delta E$ MAE (eV, Acetone)',xlim=(1,30));ax.set_xticks([1,5,10,15,20,25,30]);ax.legend(fontsize=7.3,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.005),columnspacing=.7);fig.subplots_adjust(left=.22,right=.97,bottom=.12,top=.78);fig.savefig(a/'states.pdf');plt.close(fig)
p=anchor['energy_prediction'].mean(0)[:,1].ravel();t=anchor['energy_target'][:,1].ravel();mae=float(abs(p-t).mean());r2=1-float(np.sum((p-t)**2)/np.sum((t-t.mean())**2))
fig,ax=plt.subplots(figsize=(4.6,4.0));density=ax.hexbin(t,p,gridsize=120,bins='log',cmap='viridis',mincnt=1,linewidths=0);ax.plot([.5,8],[.5,8],'--',color='white',lw=1.3);ax.set(xlim=(.5,8),ylim=(.5,8),aspect='equal',xlabel=r'TD-DFT $\Delta E$ (eV, Acetone)',ylabel=r'PaiNN $\Delta E$ (eV, Acetone)');ax.text(.04,.96,f'MAE = {mae:.3f}\n$R^2$ = {r2:.3f}',transform=ax.transAxes,va='top',fontsize=10.5,bbox={'facecolor':'white','edgecolor':'#666666','alpha':.9,'boxstyle':'round,pad=0.25','linewidth':.7});fig.colorbar(density,ax=ax);fig.tight_layout();fig.savefig(a/'parity_matched.pdf');plt.close(fig)
(o/'verification.json').write_text(json.dumps({'independent_nine_model_rescore_passed':True,'legacy_versus_revision_painn_mae_difference_eV':anchor_difference,'note':'Legacy and revision PaiNN inference archives are not bitwise identical; plotted PaiNN retains the existing revision anchor, not the legacy rescore. Both are preserved.','cohort':7424,'all_members_retained':5,'new_inference':False,'parity_mae':mae,'parity_r2':r2,'plotted_labels':labels,'plotted_mae_eV':v},indent=2)+'\n')
