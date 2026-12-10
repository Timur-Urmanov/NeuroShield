"""Fine density scan near neutral buoyancy (fixed 13 m geometry, fixed absolute muscle power)."""
import json, os
import numpy as np
from common import animal, BASE, pmap, DAT
a0=animal(**BASE); jobs=[]; rs=np.arange(1015,1036,1.0)
for rho in rs:
  M=rho*a0.V; Ps=a0.P_max/(M*0.3)
  for c in [dict(gam1=45), dict(gam1=40,flip_after_exit=1,gam_post=20)]:
    jobs.append((dict(BASE,R=a0.R,rho_b=float(rho),mass=float(M),P_spec=float(Ps)),c,80.0,dict(dt=2.5e-4)))
if __name__=='__main__':
  res=pmap(jobs)
  for i,rho in enumerate(rs):
    a,b=res[2*i],res[2*i+1]
    print(rho, f"{a['max_clear']:+.2f} {a['max_frac_out']:.2f} pitch {a['pitch_exit']:.1f} | {b['max_clear']:+.2f}")
  json.dump([dict(rho=float(rho), strat=s, **r) for i, rho in enumerate(rs) for s, r in zip(["45deg", "40deg+flippers"], res[2*i:2*i+2])],
            open(os.path.join(DAT, "density_fine.json"), "w"), indent=1, default=float)
