"""Mesures complémentaires d'E129, décidées après lecture du tableau (donc exploratoires) : plus grande composante du masque,
LCR (BOUNTI), volumes du cervelet. À lancer dans le dossier de l'inventaire ; lit et écrit `sortie/`."""

import csv,os,sys,numpy as np,nibabel as nib
from scipy import ndimage as nd
from siam_eval import REFERENCES,lire
C={'bounti':[1,2,7,8,9,18,19]}
D=lambda x,y:2*(x&y).sum()/max(1,x.sum()+y.sum())
out=csv.writer(open('sortie/post.tsv','w'),delimiter='\t'); out.writerow('cle jeu passage vol_ref vol_siam vol_siam_cc dice dice_cc rapport_cc dice_lcr cb_ref cb_siam hd_cc'.split())
for l in lire('inventaire.tsv'):
    r=None
    if l['ref']!='-':
        r=np.asarray(nib.load(l['ref']).dataobj).astype(int); mr=np.isin(r,sum(REFERENCES[l['ref_type']].values(),[]))
    for p in l['passages'].split(','):
        im=nib.load(f"sortie/{p}/{l['cle']}.nii.gz"); s=np.asarray(im.dataobj); v=np.prod(im.header.get_zooms()[:3])/1000
        m=(s>0)&(s<6); e,n=nd.label(m); g=e==np.bincount(e.ravel())[1:].argmax()+1; row=[l['cle'],l['jeu'],p]
        if r is None: row+=['',m.sum()*v,g.sum()*v]+['']*4+['',(s==5).sum()*v,'']
        else:
            b=[x&~nd.binary_erosion(x) for x in(g,mr)]; z=im.header.get_zooms()[:3]
            h=np.percentile(np.concatenate([nd.distance_transform_edt(~b[0],sampling=z)[b[1]],nd.distance_transform_edt(~b[1],sampling=z)[b[0]]]),95)
            cb=np.isin(r,REFERENCES[l['ref_type']]['Cervelet'])
            row+=[mr.sum()*v,m.sum()*v,g.sum()*v,D(m,mr),D(g,mr),g.sum()/mr.sum(),D(s==6,np.isin(r,C['bounti'])) if l['ref_type']=='bounti' else '',cb.sum()*v,(s==5).sum()*v,h]
        out.writerow([f'{x:.4f}' if isinstance(x,(float,np.floating)) else x for x in row])
