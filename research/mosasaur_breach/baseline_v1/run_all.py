from breach import *
import json
SC = {
 "консервативный": dict(mass=10000, P_spec=60,  f_max=0.7, k_swim=3.0, CL_stall=1.2),
 "базовый":        dict(mass=8000,  P_spec=120, f_max=1.0, k_swim=1.5, CL_stall=1.5),
 "оптимистичный":  dict(mass=6000,  P_spec=200, f_max=1.3, k_swim=1.2, CL_stall=1.8),
}
res={}
for name,kw in SC.items():
    mo=Mosasaur(**kw)
    # terminal speed in deep water
    Us=np.linspace(1,20,191); net=[]
    for U in Us:
        Re=U*mo.L/NU; Cf=0.075/(np.log10(Re)-2)**2
        net.append(mo.thrust(U,5)-0.5*RHO*Cf*mo.form*mo.k_swim*mo.Swet.sum()*U**2)
    vterm=Us[np.argmax(np.array(net)<0)]
    res[name]=dict(vterm=float(vterm), P_kW=mo.P/1e3, runs={})
    print(f"\n=== {name}: m={mo.mass/1e3:.0f} t, P={mo.P/1e3:.0f} kW, f_max={mo.f_max} Hz, v_term={vterm:.1f} m/s")
    for ang in [90,80,70,60,50,40,30,20]:
        r=simulate(mo,ang,runup=80)
        res[name]["runs"][ang]={k:(float(v) if v is not None else None) for k,v in r.items()}
        print(f" angle {ang:2d}: v_exit={r['v_head_exit']:5.2f} m/s  out_max={100*r['max_frac_out']:5.1f}%  "
              f"tail/lowest pt={r['max_clear']:6.2f} m  CG_max={r['max_cg_z']:5.2f} m  air={r['airborne_time']:.2f}s dist={r['airborne_dist']:.1f} m")
json.dump(res,open('results.json','w'),indent=1,ensure_ascii=False)
