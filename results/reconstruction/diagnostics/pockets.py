import sys, numpy as np, cv2
sys.path.insert(0,'kfold_patch'); import eval_reconstruction as R
SP='results/reconstruction/diagnostics'
z=np.load(R.CACHE)
for name in ['test_kfold_cab2_EfficientNetV2M_20261014-120852','test_kfold_cab1_EfficientNetV2M_20261014-122132','official_cubicasa5k']:
    P=np.load(f'data/predictions/cubicasa/{name}/fold0.npz')
    hist=np.zeros(16); per=[]
    for pid in P.files:
        lab=P[pid]; gt=z[f'{pid}_gt']
        rs=[r for r in R.pred_rooms(lab) if r.sum()<200]
        per.append((len(rs),pid))
        for r in rs: hist+=np.bincount(gt[r],minlength=16)[:16]
    per.sort(reverse=True)
    print(name[:30],'small pockets',sum(p[0] for p in per),'GT label share under them',{i:round(h/hist.sum(),3) for i,h in enumerate(hist) if h/hist.sum()>0.01},'top plans',per[:3])
    if 'cab2_Eff' in name:
        pid=per[0][1]; lab=P[pid]; gt=z[f'{pid}_gt']
        vis=np.full(lab.shape+(3,),255,np.uint8); vis[np.isin(lab,R.SEPARATORS)]=(90,90,90)
        for r in R.pred_rooms(lab): vis[r]=(0,0,230) if r.sum()<200 else (200,230,200)
        g=np.full(lab.shape+(3,),255,np.uint8); g[np.isin(gt,R.SEPARATORS)]=(90,90,90)
        cv2.imwrite(f'{SP}/pockets_{pid}.png',np.hstack([vis,g]))
        print('saved',f'{SP}/pockets_{pid}.png', 'labels in pred:',np.bincount(lab.ravel(),minlength=8)[:8])
