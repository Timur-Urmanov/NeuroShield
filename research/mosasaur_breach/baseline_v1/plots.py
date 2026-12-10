from breach import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SC = {"консервативный": dict(mass=10000, P_spec=60, f_max=0.7, k_swim=3.0, CL_stall=1.2),
      "базовый": dict(mass=8000, P_spec=120, f_max=1.0, k_swim=1.5, CL_stall=1.5),
      "оптимистичный": dict(mass=6000, P_spec=200, f_max=1.3, k_swim=1.2, CL_stall=1.8)}
col={"консервативный":"#c0392b","базовый":"#2c3e50","оптимистичный":"#27ae60"}
fig,ax=plt.subplots(1,2,figsize=(12,4.3))
St=[r["St"] for r in TAB]; eta=[r["eta"] for r in TAB]; ct=[r["CT"] for r in TAB]
ax[0].plot(St,eta,"o-",c="#2c3e50",label="КПД η (2D)"); ax[0].set_xlabel("число Струхаля St"); ax[0].set_ylabel("η")
a2=ax[0].twinx(); a2.semilogy(St,ct,"s--",c="#e67e22",label="C_T"); a2.set_ylabel("C_T (2D, на 0.5ρU²c)")
ax[0].axvspan(0.2,0.4,color="0.9"); ax[0].set_title("Хвостовой плавник: вихревой метод (free wake)")
for n,kw in SC.items():
    mo=Mosasaur(**kw); Us=np.linspace(0.5,16,80); T=[];D=[]
    for U in Us:
        Re=U*mo.L/NU; Cf=0.075/(np.log10(Re)-2)**2
        T.append(mo.thrust(U,5)/1e3); D.append(0.5*RHO*Cf*mo.form*mo.k_swim*mo.Swet.sum()*U**2/1e3)
    ax[1].plot(Us,T,c=col[n],label=f"тяга, {n}"); ax[1].plot(Us,D,"--",c=col[n])
ax[1].set_ylim(0,40); ax[1].set_xlabel("скорость, м/с"); ax[1].set_ylabel("кН"); ax[1].legend(fontsize=8)
ax[1].set_title("Тяга (сплошн.) vs сопротивление (пункт.) на глубине")
fig.tight_layout(); fig.savefig("fig1_propulsion.png",dpi=130)

fig,axs=plt.subplots(2,2,figsize=(13,9))
for a,(n,ang) in zip(axs.flat,[("базовый",90),("оптимистичный",90),("базовый",45),("оптимистичный",45)]):
    mo=Mosasaur(**SC[n]); r=simulate(mo,ang,runup=80,record=True)
    recs=[q for q in r["rec"] if q[4][1]>-mo.L]
    cg0=recs[0][4][0]
    for i,(t,p,T,v,cg) in enumerate(recs[::6]):
        c=plt.cm.viridis(i/ max(1,len(recs[::6])-1))
        a.plot(p[:,0]-cg0,p[:,1],c=c,lw=2,alpha=.8)
    a.axhline(0,c="#3498db",lw=2); a.fill_between([-30,40],-20,0,color="#3498db",alpha=.12)
    a.set_aspect("equal"); a.set_ylim(-14,16); a.set_xlim(-8,30 if ang<90 else 16)
    ok="ДА" if r["max_clear"]>0 else "НЕТ"
    a.set_title(f"{n}, угол {ang}°: v выхода {r['v_head_exit']:.1f} м/с, вылет целиком: {ok}\n"
                f"макс. над водой {100*r['max_frac_out']:.0f}% тела, нижняя точка {r['max_clear']:+.1f} м", fontsize=10)
fig.suptitle("Mosasaurus hoffmannii, L = 13 м: снимки каждые 0.3 с (цвет = время)")
fig.tight_layout(); fig.savefig("fig2_breach.png",dpi=120)
