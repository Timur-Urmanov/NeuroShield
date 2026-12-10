from breach import *
base=dict(mass=8000,P_spec=120,f_max=1.0,k_swim=1.5,CL_stall=1.5)
tests=[("база",{}),("масса 6 т",dict(mass=6000)),("масса 10 т",dict(mass=10000)),
("f_max 0.8 Гц",dict(f_max=0.8)),("f_max 1.2 Гц",dict(f_max=1.2)),
("k_swim 3 (сильнее сопр.)",dict(k_swim=3.0)),("P 60 Вт/кг",dict(P_spec=60)),("P 250 Вт/кг",dict(P_spec=250)),
("без волн. сопр.",dict(wave_amp=0.0)),("волн. x9",dict(wave_amp=8.0)),("CL_stall 1.2",dict(CL_stall=1.2)),
("плавник 2.5 м",dict(fin_span=2.5)),("ρ тела 1060",dict(rho_b=1060)),("ρ тела 1000",dict(rho_b=1000))]
for name,kw in tests:
    mo=Mosasaur(**{**base,**kw})
    rv=simulate(mo,90,runup=80); rh=simulate(mo,45,runup=80)
    print(f"{name:26s} верт: v={rv['v_head_exit']:5.2f} хвост={rv['max_clear']:6.2f} м ({100*rv['max_frac_out']:3.0f}%) | 45°: зазор={rh['max_clear']:5.2f} м, полёт {rh['airborne_time']:.2f} с, {rh['airborne_dist']:.1f} м")
for ru in [15,30,60]:
    mo=Mosasaur(**base); rv=simulate(mo,90,runup=ru)
    print(f"разгон {ru} м: v_exit={rv['v_head_exit']:.2f} хвост={rv['max_clear']:.2f}")
