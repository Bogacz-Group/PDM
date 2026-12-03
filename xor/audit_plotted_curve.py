"""Read-only numerical comparison of submitted raster, public PDF and CSVs.

No artwork is rewritten. Axis ticks, not the model curve, calibrate the raster.
Curve pixels estimate plotted coordinates; they do not recover original runs.
"""
from pathlib import Path
import csv
import argparse
import hashlib
import json
import numpy as np
from PIL import Image
import fitz

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--submitted-image',type=Path,required=True,
                    help='Original composed Figure 3 raster (not distributed in this code repository).')
parser.add_argument('--public-dir',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--controlled-data',type=Path,
                    help='Defaults to public-dir/revision_results/controlled_rate_comparison.csv.')
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
HERE=args.output_dir;HERE.mkdir(parents=True,exist_ok=True)
MANUSCRIPT=args.submitted_image
PUBLIC=args.public_dir
CONTROLLED=args.controlled_data or PUBLIC/'revision_results/controlled_rate_comparison.csv'
expected_image_sha='ede8a6d09c557d2baf9029878e9a840291e64dd1921dacbeeb9e8a721ecf9c84'
expected_pdf_sha='ab0aa9cddf2c38a1d1509776d51b18fc95cfa47b9826c4e0a8e645249352b972'
if hashlib.sha256(MANUSCRIPT.read_bytes()).hexdigest()!=expected_image_sha:
    parser.error('This audit is calibrated for the specified original submitted image SHA-256.')
if hashlib.sha256((PUBLIC/'plots/firing_rate_xor.pdf').read_bytes()).hexdigest()!=expected_pdf_sha:
    parser.error('The original public PDF must be retained for the vector-curve check.')


def mean_curve(path, lr):
    by_step={}
    with path.open() as f:
        for row in csv.DictReader(f):
            if row['model']=='predictive_dendrites' and float(row['lr'])==lr:
                by_step.setdefault(int(row['step']),[]).append(float(row['mse']))
    return np.array([np.mean(by_step[s]) for s in range(1,501)])


def groups(values):
    result=[]
    for value in values:
        if not result or value>result[-1][-1]+1:result.append([])
        result[-1].append(int(value))
    return result


im=np.array(Image.open(MANUSCRIPT).convert('RGB'))
# In the unmodified submission raster, the Figure 3c plotting area occupies
# x=1836..2248, y=56..352. Grid colour is distinct from the background.
grid=np.max(np.abs(im.astype(int)-np.array([241,242,247])),axis=2)<=1
y_candidates=np.flatnonzero(grid[:,1900:1995].sum(axis=1)>=70)
y_groups=[g for g in groups(y_candidates) if 55<np.mean(g)<350]
y_grid=np.array([np.mean(g) for g in y_groups])
assert len(y_grid)==5, y_grid
# These are the printed tick values, independently read from the figure.
y_values=np.array([11.,6.,1.,-4.,-9.])
y_fit=np.polyfit(y_values,y_grid,1)
x_candidates=np.flatnonzero(grid[305:345,:].sum(axis=0)>=30)
x_groups=[g for g in groups(x_candidates) if 1840<np.mean(g)<2200]
x_grid=np.array([np.mean(g) for g in x_groups])
assert len(x_grid)==3,x_grid
x_values=np.array([0.,200.,400.])
x_fit=np.polyfit(x_values,x_grid,1)
blue=np.max(np.abs(im.astype(int)-np.array([76,115,178])),axis=2)<=15
coords=[]
for x in range(1865,2229):
    ys=np.flatnonzero(blue[190:320,x])+190
    if len(ys):coords.append((x,float(np.median(ys))))
coords=np.array(coords)
steps=(coords[:,0]-x_fit[1])/x_fit[0]
logs=(coords[:,1]-y_fit[1])/y_fit[0]
curves={'public_recorded_lr0.1':mean_curve(PUBLIC/'results/firing_rate.csv',.1),
        'controlled_lr0.1':mean_curve(CONTROLLED,.1),
        'controlled_lr0.05':mean_curve(CONTROLLED,.05)}
result={'input_hashes':{'submitted_image_sha256':expected_image_sha,'public_pdf_sha256':expected_pdf_sha,'controlled_csv_sha256':hashlib.sha256(CONTROLLED.read_bytes()).hexdigest()},'method':'Calibrate from printed axis ticks and gridlines; extract saturated blue centreline pixels independently of either rate candidate.',
        'raster_axis_calibration':{'x_grid_centres_px':x_grid.tolist(),'x_tick_values':x_values.tolist(),
            'y_grid_centres_px':y_grid.tolist(),'y_tick_log10_values':y_values.tolist(),
            'x_pixels_per_iteration':float(x_fit[0]),'y_pixels_per_log10_unit':float(y_fit[0])},
        'raster_points':len(coords),'step_range':[float(steps.min()),float(steps.max())],
        'raster_vs_data':{}}
for label,curve in curves.items():
    expected=np.interp(steps,np.arange(1,501),np.log10(curve))
    error=logs-expected
    result['raster_vs_data'][label]={'rmse_log10_mse':float(np.sqrt(np.mean(error**2))),
        'median_absolute_log10_mse_error':float(np.median(np.abs(error))),
        'max_absolute_log10_mse_error':float(np.max(np.abs(error))),
        'rmse_pixels':float(np.sqrt(np.mean(error**2))*abs(y_fit[0]))}

# The public PDF's blue mean path is a simplified vector polyline; convert its
# vertices using PDF gridline positions (same tick values) and compare to CSV.
page=fitz.open(PUBLIC/'plots/firing_rate_xor.pdf')[0]
drawings=page.get_drawings()
paths=[d for d in drawings if d['type']=='s' and d.get('color') and
       abs(d['color'][0]-76/255)<1e-5 and len(d['items'])>10]
assert len(paths)==1
points=np.array([[p.x,p.y] for item in paths[0]['items'] for p in item[1:] if hasattr(p,'x')])
points=np.unique(points,axis=0)
pdf_xfit=np.polyfit([0,200,400],[drawings[i]['rect'].x0 for i in [2,3,4]],1)
pdf_yfit=np.polyfit([-9,-4,1,6,11],[drawings[i]['rect'].y0 for i in [5,7,9,10,11]],1)
pdf_steps=(points[:,0]-pdf_xfit[1])/pdf_xfit[0]
pdf_logs=(points[:,1]-pdf_yfit[1])/pdf_yfit[0]
error=pdf_logs-np.interp(pdf_steps,np.arange(1,501),np.log10(curves['public_recorded_lr0.1']))
result['public_pdf_vs_recorded_csv']={'n_vector_vertices':len(points),'rmse_log10_mse':float(np.sqrt(np.mean(error**2))),
                                     'max_absolute_log10_mse_error':float(np.max(np.abs(error)))}
result['limitations']=['Rasterization, colour thresholds and plot-line simplification limit numerical precision.',
                      'Agreement establishes which tested curve is depicted; it is not a recovered historical run log or cryptographic generating-data link.',
                      'Only the predictive-dendrite mean curve is used for this rate discrimination; uncertainty-band bootstrap draws are not expected to be identical.']
(HERE/'plotted_curve_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
with (HERE/'digitized_submitted_curve.csv').open('w') as f:
    writer=csv.writer(f,lineterminator='\n');writer.writerow(['x_pixel','y_pixel','iteration','log10_mse'])
    writer.writerows(np.column_stack([coords,steps,logs]))
print(json.dumps(result,indent=2))
