#!/usr/bin/env python3
"""Reproduce the Kolkata 500 m pilot from the supplied derived cell table.
Run: python analyze_kolkata.py --input Data_master_500m.csv --out .
No original OSM geometries are assumed or downloaded.
"""
import argparse, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import scipy
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm

SEED=20261217
AREA_KM2=0.25
MODELS={
    "B0 built fraction": ["built_fraction"],
    "M0 density + share": ["built_fraction","log_road_density","thick_share"],
    "M1 M0 + RFD": ["built_fraction","log_road_density","thick_share","RFD"],
    "M2 M1 + hierarchy": ["built_fraction","log_road_density","thick_share","RFD","H"],
    "R0 roads only": ["log_road_density","thick_share"],
    "R1 R0 + fractals": ["log_road_density","thick_share","RFD","H"],
}
SCHEMES=["tiles","buffered_tiles","bands"]
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.dpi":150,"savefig.dpi":450,
                     "axes.labelsize":10,"axes.titlesize":11,"pdf.fonttype":42})

def group_ids(d,scheme):
    if scheme in ["tiles","buffered_tiles"]:
        return (d.row//2)*4+d.col//2  # aligned 2x2 blocks, edge tiles can have one column
    if scheme=="bands":
        return pd.Series(np.select([d.col<=1,d.col<=3],[0,1],default=2),index=d.index)
    raise ValueError(scheme)

def blocked_predictions(d,features,scheme):
    groups=group_ids(d,scheme).to_numpy()
    pred=np.full(len(d),np.nan)
    folds=[]
    coords=d[["row","col"]].to_numpy()
    for g in np.unique(groups):
        test=groups==g
        train=~test
        if scheme=="buffered_tiles":
            # Exclude all training cells sharing a side with any held-out test cell.
            dist=np.abs(coords[:,None,:]-coords[None,test,:]).sum(axis=2)
            train &= dist.min(axis=1)>1
        if train.sum() < len(features)+2 or np.linalg.matrix_rank(
            np.column_stack([np.ones(train.sum()),d.loc[train,features]]))<len(features)+1:
            raise ValueError(f"Insufficient training or rank for fold {g}, {scheme}, {features}")
        m=LinearRegression().fit(d.loc[train,features],d.loc[train,"BFD"])
        pred[test]=m.predict(d.loc[test,features])
        folds.append({"fold":int(g),"n_train":int(train.sum()),"n_test":int(test.sum())})
    assert np.isfinite(pred).all()
    return pred, folds

def moran(d,var,n_perm=9999,seed=SEED):
    sub=d.dropna(subset=[var])
    xy=sub[["row","col"]].to_numpy(); W=(np.abs(xy[:,None,:]-xy[None,:,:]).sum(2)==1).astype(float)
    z=sub[var].to_numpy()-sub[var].mean()
    n=len(z); scale=n/W.sum()/(z@z)
    observed=scale*(z@W@z); expected=-1/(n-1)
    rng=np.random.default_rng(seed)
    perm=np.array([scale*(zz@W@zz) for zz in (rng.permutation(z) for _ in range(n_perm))])
    p=(1+np.sum(np.abs(perm-expected)>=abs(observed-expected)))/(n_perm+1)
    return dict(variable=var,n=n,rook_edges=int(W.sum()/2),isolates=int((W.sum(1)==0).sum()),
                moran_I=observed,expected_I=expected,permutation_p_two_sided=p,permutations=n_perm)

def savefig(fig,out,name):
    fig.savefig(out/"figures"/f"{name}.png",bbox_inches="tight",dpi=450,facecolor="white")
    fig.savefig(out/"figures"/f"{name}.pdf",bbox_inches="tight",facecolor="white")
    plt.close(fig)

def gridmap(ax,d,var,title,cmap="viridis",norm=None,vmin=None,vmax=None,fmt=".2f"):
    arr=np.full((6,7),np.nan)
    for r in d.itertuples():
        val=getattr(r,var)
        if pd.notna(val):arr[int(r.row),int(r.col)]=val
    cmap=plt.get_cmap(cmap).copy();cmap.set_bad("#ebedf0")
    im=ax.imshow(arr,origin="lower",cmap=cmap,norm=norm,vmin=vmin,vmax=vmax,extent=(-.5,6.5,-.5,5.5))
    for rr in range(6):
        for cc in range(7):
            val=arr[rr,cc]
            if np.isnan(val):
                ax.add_patch(Rectangle((cc-.5,rr-.5),1,1,fill=False,hatch="///",edgecolor="#9ca3af",linewidth=.2))
            else:
                rgb=im.cmap(im.norm(val))[:3]; l=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
                ax.text(cc,rr,format(val,fmt),ha="center",va="center",fontsize=6.8,color="black" if l>.55 else "white")
    ax.set(xticks=range(7),yticks=range(6),xlabel="Grid column (east →)",ylabel="Grid row (north →)",title=title)
    ax.set_xticks(np.arange(-.5,7.5,1),minor=True);ax.set_yticks(np.arange(-.5,6.5,1),minor=True)
    ax.grid(which="minor",color="white",lw=.8);ax.tick_params(which="minor",length=0)
    return im

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--input",default="Data_master_500m.csv");ap.add_argument("--out",default=".")
    a=ap.parse_args();out=Path(a.out);(out/"tables").mkdir(parents=True,exist_ok=True);(out/"figures").mkdir(exist_ok=True)
    d=pd.read_csv(a.input)
    assert len(d)==42 and d.grid_id.is_unique and not d.duplicated(["row","col"]).any()
    assert set(d.row)==set(range(6)) and set(d.col)==set(range(7))
    assert np.allclose(d.coverage,1)
    assert np.max(np.abs(d.road_length_m-d.thick_length_m-d.thin_length_m))<=.21
    assert d.low_data_road.equals(d.road_length_m<1000)
    assert d.low_data_built.equals(d.n_buildings<20)
    d["road_density_km_km2"]=d.road_length_m/1000/AREA_KM2
    d["log_road_density"]=np.log(d.road_density_km_km2)
    d["H"]=d.RFD_thin-d.RFD_thick
    d["BFD_minus_RFD"]=d.BFD-d.RFD
    d["valid_pair"]=(~d.low_data_road)&(~d.low_data_built)&d[["RFD","BFD","RFD_thick","RFD_thin"]].notna().all(axis=1)
    d["RFD_qc"]=d.RFD.where(~d.low_data_road)
    d["BFD_qc"]=d.BFD.where(~d.low_data_built)
    d["H_qc"]=d.H.where(d.valid_pair)
    v=d[d.valid_pair].copy()
    audit=pd.DataFrame([{"column":k,"nonmissing":d[k].notna().sum(),"n_unique":d[k].nunique(),"constant":d[k].nunique()<=1} for k in d.columns[:28]])
    audit.to_csv(out/"tables/01_data_audit.csv",index=False)
    summary=[]
    fields=["road_density_km_km2","built_fraction","thick_share","RFD","BFD","RFD_thick","RFD_thin","H","BFD_minus_RFD","RFD_R2","BFD_R2"]
    for label,sub in [("all cells",d),("valid pairs",v)]:
        for f in fields:
            x=sub[f].dropna()
            summary.append(dict(sample=label,variable=f,n=len(x),mean=x.mean(),sd=x.std(),median=x.median(),minimum=x.min(),maximum=x.max()))
    pd.DataFrame(summary).to_csv(out/"tables/02_descriptive.csv",index=False)
    results=[]
    correlations=[]
    samples={"all finite":d.dropna(subset=["BFD"]).copy(),"valid pairs":v,
             "each class >= 500 m":v[(v.thick_length_m>=500)&(v.thin_length_m>=500)],
             "each class >= 1000 m":v[(v.thick_length_m>=1000)&(v.thin_length_m>=1000)],
             "R2 >= .98 for both":v[(v.RFD_R2>=.98)&(v.BFD_R2>=.98)]}
    pairs=[("RFD","BFD"),("RFD_thin","BFD"),("RFD_thick","BFD"),("H","BFD"),
           ("RFD","log_road_density"),("BFD","built_fraction"),("H","thick_share")]
    for label,sub in samples.items():
        for x,y in pairs:
            s=sub[[x,y]].dropna()
            correlations.append(dict(sample=label,x=x,y=y,n=len(s),pearson_r=pearsonr(s[x],s[y]).statistic,
                                     spearman_rho=spearmanr(s[x],s[y]).statistic))
        results.append(dict(sample=label,n=len(sub),n_H=int(sub.H.notna().sum()),n_gap=int(sub.BFD_minus_RFD.notna().sum()),mean_H=sub.H.mean(),median_H=sub.H.median(),
                            n_positive_H=int((sub.H>0).sum()),mean_gap=sub.BFD_minus_RFD.mean()))
    pd.DataFrame(correlations).to_csv(out/"tables/03_correlations.csv",index=False)
    pd.DataFrame(results).to_csv(out/"tables/04_hierarchy_sensitivity.csv",index=False)
    cls=v.groupby("cell_road_class")[["RFD","BFD","H","road_density_km_km2","built_fraction","thick_share"]].agg(["count","mean","std"])
    cls.to_csv(out/"tables/05_supplied_road_class_summary.csv")
    cv=[]; preds=[]; folds=[]; coeff=[]
    for label,sub0 in samples.items():
        if label=="all finite":continue # excluded observations should not enter primary model comparisons
        sub=sub0.copy().reset_index(drop=True)
        for scheme in SCHEMES:
            for model,features in MODELS.items():
                try:
                    pred,ff=blocked_predictions(sub,features,scheme)
                except ValueError as e:
                    cv.append(dict(sample=label,scheme=scheme,model=model,n=len(sub),error=str(e)));continue
                cv.append(dict(sample=label,scheme=scheme,model=model,n=len(sub),
                               rmse=mean_squared_error(sub.BFD,pred)**.5,mae=mean_absolute_error(sub.BFD,pred),oof_R2=r2_score(sub.BFD,pred)))
                for rec in ff:folds.append(dict(sample=label,scheme=scheme,model=model,**rec))
                for i,record in sub.iterrows():
                    preds.append(dict(sample=label,scheme=scheme,model=model,grid_id=record.grid_id,
                                      row=record.row,col=record.col,observed=record.BFD,predicted=pred[i],residual=record.BFD-pred[i]))
        for name,features in MODELS.items():
            X=sub[features];Z=(X-X.mean())/X.std(ddof=0)
            mod=LinearRegression().fit(Z,sub.BFD)
            for f,c in zip(features,mod.coef_):
                others=[k for k in features if k!=f]
                vif=1/(1-LinearRegression().fit(Z[others],Z[f]).score(Z[others],Z[f])) if others else 1.
                coeff.append(dict(sample=label,model=name,predictor=f,coefficient_per_predictor_sd=c,VIF=vif,
                                  in_sample_R2=mod.score(Z,sub.BFD)))
    cv=pd.DataFrame(cv);preds=pd.DataFrame(preds)
    cv.to_csv(out/"tables/06_blocked_cv.csv",index=False)
    preds.to_csv(out/"tables/07_oof_predictions.csv",index=False)
    pd.DataFrame(folds).to_csv(out/"tables/08_fold_sizes.csv",index=False)
    pd.DataFrame(coeff).to_csv(out/"tables/09_collinearity.csv",index=False)
    sel=preds[(preds["sample"]=="valid pairs")&(preds.scheme=="tiles")&(preds.model=="M0 density + share")]
    d=d.merge(sel[["grid_id","predicted","residual"]],on="grid_id",how="left",validate="one_to_one")
    v=d[d.valid_pair].copy()
    mor=pd.DataFrame([moran(v,k) for k in ["RFD","BFD","H","BFD_minus_RFD","residual"]])
    mor.to_csv(out/"tables/10_spatial_autocorrelation.csv",index=False)
    d.to_csv(out/"tables/11_grid_derived_metrics.csv",index=False)
    v[["grid_id","row","col","BFD","predicted","residual","built_fraction","thick_share","H"]].sort_values("residual").to_csv(out/"tables/12_residual_rank.csv",index=False)

    # Figure 1: quality-aware spatial maps. Separate layer flags; same color scale for D.
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained")
    for ax,k,title in zip(axs,["RFD_qc","BFD_qc"],["(a) Road fractal dimension","(b) Built-up fractal dimension"]):
        im=gridmap(ax,d,k,title,"viridis",vmin=1.1,vmax=1.9)
    fig.colorbar(im,ax=axs,shrink=.8,label="Box-counting dimension")
    fig.supxlabel("Hatching: insufficient support for that layer. Source: © OpenStreetMap contributors (supplied cell table).",fontsize=8)
    savefig(fig,out,"Fig01_quality_masked_fractals")
    # Figure 2: hierarchy and major share.
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained")
    im=gridmap(axs[0],d,"H_qc","(a) Hierarchy contrast: thin − thick","magma",vmin=0,vmax=max(v.H))
    fig.colorbar(im,ax=axs[0],shrink=.8,label="Dimension difference")
    im=gridmap(axs[1],d,"thick_share","(b) Major-road length share","cividis",vmin=0,vmax=1)
    fig.colorbar(im,ax=axs[1],shrink=.8,label="Share")
    fig.supxlabel("Hatching: excluded paired cells. Source: © OpenStreetMap contributors.",fontsize=8)
    savefig(fig,out,"Fig02_hierarchy")
    # Figure 3: raw vs screened association and hierarchy/length confounding.
    fig,axs=plt.subplots(1,2,figsize=(9.5,4.3),layout="constrained")
    bad=d[~d.valid_pair & d.BFD.notna()]
    axs[0].scatter(bad.RFD,bad.BFD,facecolors="none",edgecolors="#a1a1a1",s=42,label="Excluded (finite BFD)")
    axs[0].scatter(v.RFD,v.BFD,c="#16677f",s=34,label="Valid pairs")
    p=np.polyfit(v.RFD,v.BFD,1);x=np.linspace(v.RFD.min(),v.RFD.max(),100)
    axs[0].plot(x,np.polyval(p,x),color="#16677f",lw=1.2)
    axs[0].set(xlabel="RFD",ylabel="BFD",title="(a) Road–building association")
    axs[0].legend(fontsize=8);axs[0].text(.04,.92,f"Valid r = {pearsonr(v.RFD,v.BFD).statistic:.3f}",transform=axs[0].transAxes)
    axs[1].scatter(v.thick_share,v.H,c="#c76b29",s=34)
    p=np.polyfit(v.thick_share,v.H,1);x=np.linspace(v.thick_share.min(),v.thick_share.max(),100)
    axs[1].plot(x,np.polyval(p,x),c="#a34f17")
    axs[1].axhline(0,color="gray",linestyle="--",lw=.8)
    axs[1].set(xlabel="Major-road length share",ylabel="Thin − thick dimension",title="(b) Hierarchy contrast and road mix")
    axs[1].text(.04,.08,f"r = {pearsonr(v.thick_share,v.H).statistic:.3f}",transform=axs[1].transAxes)
    savefig(fig,out,"Fig04_associations")
    # Figure 4: paired hierarchy dimensions and support sensitivity.
    fig,axs=plt.subplots(1,2,figsize=(9.5,4.3),layout="constrained")
    for _,r in v.iterrows():axs[0].plot([0,1],[r.RFD_thick,r.RFD_thin],c="#98a4ad",alpha=.55,lw=.8)
    axs[0].plot([0,1],[v.RFD_thick.mean(),v.RFD_thin.mean()],c="#a54a25",marker="o",linewidth=3,label="Cell mean")
    axs[0].set(xticks=[0,1],xticklabels=["Major","Minor"],ylabel="Box-counting dimension",title="(a) Paired hierarchy dimensions")
    axs[0].legend()
    sens=[v,v[(v.thick_length_m>=500)&(v.thin_length_m>=500)],v[(v.thick_length_m>=1000)&(v.thin_length_m>=1000)]]
    axs[1].boxplot([s.H for s in sens],tick_labels=[f"Pair QC\nn={len(sens[0])}",f"≥500 m\nn={len(sens[1])}",f"≥1000 m\nn={len(sens[2])}"],
                   showmeans=True,meanprops={"marker":"D","markerfacecolor":"#a54a25","markeredgecolor":"#a54a25"})
    axs[1].axhline(0,c="gray",ls="--",lw=.8);axs[1].set(ylabel="Hierarchy contrast H",title="(b) Support-threshold sensitivity")
    savefig(fig,out,"Fig03_paired_hierarchy")
    # Figure 5: primary nested comparison and buffer sensitivity.
    fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    names=list(MODELS)[:4]
    nms=["B0","M0","M1","M2"];x=np.arange(4);width=.24
    for j,scheme in enumerate(SCHEMES):
        q=cv[(cv["sample"]=="valid pairs")&(cv.scheme==scheme)].set_index("model").loc[names]
        axs[0].bar(x+(j-1)*width,q.rmse,width,label=scheme.replace("_"," "),color=["#276678","#da9853","#7c8796"][j])
    axs[0].set(xticks=x,xticklabels=nms,ylabel="Held-out RMSE (BFD)",title="(a) Spatially held-out prediction error")
    axs[0].legend(fontsize=8)
    for model,c in [("M0 density + share","#276678"),("M2 M1 + hierarchy","#bb6633")]:
        q=preds[(preds["sample"]=="valid pairs")&(preds.scheme=="tiles")&(preds.model==model)]
        axs[1].scatter(q.observed,q.predicted,s=26,alpha=.75,label=model,color=c)
    lim=[min(v.BFD.min(),sel.predicted.min())-.02,max(v.BFD.max(),sel.predicted.max())+.02]
    axs[1].plot(lim,lim,c="gray",ls="--",lw=1);axs[1].set(xlabel="Observed BFD",ylabel="Held-out BFD",title="(b) Tile-held-out predictions")
    axs[1].legend(fontsize=8)
    savefig(fig,out,"Fig05_spatial_validation")
    # Figure 6: cross-fitted residuals, not a hazard or accessibility map.
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    m=np.max(np.abs(v.residual))
    im=gridmap(axs[0],d,"residual","(a) Density-conditioned BFD residual","RdBu_r",norm=TwoSlopeNorm(vcenter=0,vmin=-m,vmax=m),fmt="+.03f")
    fig.colorbar(im,ax=axs[0],shrink=.8,label="Observed − held-out BFD")
    colors=["#276678" if val>=0 else "#b35c49" for val in mor.moran_I]
    labs=["RFD","BFD","Hierarchy H","BFD − RFD","M0 residual"]
    axs[1].barh(labs,mor.moran_I,color=colors);axs[1].invert_yaxis();axs[1].axvline(0,c="gray",lw=.8)
    axs[1].axvline(-1/(len(v)-1),c="gray",ls="--",lw=.8,label="Randomization expectation")
    axs[1].set(xlabel="Global Moran's I (rook)",title="(b) Spatial pattern of derived metrics")
    axs[1].legend(fontsize=7,loc="lower right")
    fig.supxlabel("Residuals are cross-fitted descriptive deviations, not causal, hazard or accessibility estimates.",fontsize=8)
    savefig(fig,out,"Fig06_spatial_residuals")
    facts={"n":len(d),"valid_pairs":len(v),"area_km2":len(d)*AREA_KM2,"low_road":int(d.low_data_road.sum()),
           "low_built":int(d.low_data_built.sum()),"missing_BFD":int(d.BFD.isna().sum()),
           "climate_unique_counts":{k:int(d[k].nunique()) for k in d if k.startswith("clim_")},
           "versions":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,
                       "scikit-learn":sklearn.__version__,"matplotlib":matplotlib.__version__},"seed":SEED}
    (out/"facts.json").write_text(json.dumps(facts,indent=2))
    print(json.dumps(facts,indent=2))
    print(cv[cv["sample"]=="valid pairs"].round(4).to_string(index=False))
    print(mor.round(4).to_string(index=False))

if __name__=="__main__":main()
