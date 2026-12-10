import numpy as np, json
from dvm import flap
h_c = 1.3/0.8          # heave amplitude / fin chord
alpha_max = np.radians(20)
ks = np.array([0.12,0.18,0.25,0.35,0.5,0.7,1.0,1.4,2.0,2.8])
rows=[]
for k in ks:
    om = 2*k                      # U=1,c=1
    th0 = max(np.arctan(om*h_c) - alpha_max, 0.0)
    r = flap(k, h_c, th0, cycles=5, spc=80)
    St = 2*(om/(2*np.pi))*h_c
    rows.append(dict(k=k, St=St, theta0_deg=np.degrees(th0), **{q:float(r[q]) for q in ['CT','CP','eta','CLmax']}))
    print(f"k={k:4.2f} St={St:5.2f} th0={np.degrees(th0):5.1f}  CT={r['CT']:7.3f} CP={r['CP']:7.3f} eta={r['eta']:.3f} CLmax={r['CLmax']:.2f}", flush=True)
json.dump(rows, open('fin_table.json','w'), indent=1)
