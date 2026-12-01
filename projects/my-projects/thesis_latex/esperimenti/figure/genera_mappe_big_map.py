"""Draw matching training/test maps from the original USD layouts."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pxr import Usd,UsdGeom

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PROJECT=ROOT/'spot_rl_energy_navigation'
TRAINING=PROJECT/'train_general_big_map_test7_SAC'
EVALUATION=PROJECT/'analysis_thesis_experiments/case_1_3_general_terrain/maps'
PALETTE=PROJECT/'analysis_thesis_experiments/case_1_1_binary_terrain/experiments/terrain_palette.json'


def read_grid(usd,metadata):
    data=json.loads(metadata.read_text())
    digest=hashlib.sha256(usd.read_bytes()).hexdigest()
    if data['usd_sha256']!=digest:raise ValueError('USD differs from map metadata')
    stage=Usd.Stage.Open(str(usd))
    if not stage:raise ValueError('Could not open map USD')
    grid=[['']*7 for _ in range(7)]
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default'])
    cells=list(stage.GetPrimAtPath('/World/Grid').GetChildren())
    if len(cells)!=49:raise ValueError('Expected 49 cells')
    for cell in cells:
        _,r,c,name=cell.GetName().split('_',3);r,c=int(r),int(c)
        grid[r][c]=name
        bounds=cache.ComputeWorldBound(cell).ComputeAlignedBox()
        if abs(bounds.GetMin()[0]-(6*c-3))>1e-4 or abs(bounds.GetMin()[1]-(3*r-1.5))>1e-4:
            raise ValueError('Cell position differs from the plotted coordinates')
        if abs(bounds.GetMax()[0]-(6*c+3))>1e-4 or abs(bounds.GetMax()[1]-(3*r+1.5))>1e-4:
            raise ValueError('Cell size differs from 6 by 3 metres')
    if grid!=data['grid']:raise ValueError('USD grid differs from metadata')
    counts=Counter(name for row in grid for name in row)
    if len(counts)!=7 or set(counts.values())!={7}:raise ValueError('Expected seven cells per terrain')
    return grid,digest


def draw(grid,title,palette,stem):
    fig,axis=plt.subplots(figsize=(10,5.8),constrained_layout=True)
    for r,row in enumerate(grid):
        for c,name in enumerate(row):
            x,y=6*c-3,3*r-1.5
            axis.add_patch(Rectangle((x,y),6,3,facecolor=palette[name]['color'],edgecolor='white',lw=1.1))
            axis.text(x+.2,y+2.6,f'{r},{c}',fontsize=13,color='#4F5356',va='top')
            axis.text(x+3,y+1.5,palette[name]['label'].capitalize(),fontsize=19,
                      color='#3F4141',ha='center',va='center')
    axis.set(xlim=(-3,39),ylim=(-1.5,19.5),aspect='equal')
    axis.set_xticks(range(0,40,6));axis.set_yticks(range(0,20,3));axis.tick_params(labelsize=15)
    axis.set_xlabel('X [m]',fontsize=17);axis.set_ylabel('Y [m]',fontsize=17)
    axis.set_title(title,fontsize=23,pad=12)
    for extension in ('pdf','png'):fig.savefig(HERE/f'{stem}.{extension}',dpi=220)
    plt.close(fig)


def main():
    plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'pdf.fonttype':42})
    palette=json.loads(PALETTE.read_text())
    sources=[('Training map',TRAINING/'maps/real_terrains_v2.usd',TRAINING/'artifacts/map_metadata.json','big_map_training_layout'),
             ('Test map',EVALUATION/'real_terrains_v2_eval_01.usd',EVALUATION/'real_terrains_v2_eval_01_metadata.json','big_map_test_layout')]
    identities=[];grids=[]
    for title,usd,metadata,stem in sources:
        grid,digest=read_grid(usd,metadata);grids.append(grid)
        draw(grid,title,palette,stem)
        identities.append(dict(title=title,usd=str(usd.relative_to(ROOT)),usd_sha256=digest,
            metadata=str(metadata.relative_to(ROOT)),output=f'{stem}.pdf',grid=grid))
    if grids[0]==grids[1]:raise ValueError('Training and test layouts must differ')
    (HERE/'big_map_layouts_sources.json').write_text(json.dumps(dict(maps=identities,
        palette=str(PALETTE.relative_to(ROOT)),cell_width_m=6,cell_height_m=3),indent=2)+'\n')
    print('Saved matching Training map and Test map PDFs/PNGs; both layouts verified against their USD files.')


if __name__=='__main__':main()
