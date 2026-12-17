import json
ETo_m=[3.52,3.95,4.5,4.84,4.75,4.34,4.3,4.53,4.56,4.19,3.83,3.51]
Peff_m=[53.1,43.2,24.6,27.3,78.1,151.1,172.8,132.9,151.6,128.3,76.7,85.0]
days=[31,28,31,30,31,30,31,31,30,31,30,31]
daily_eto=[];daily_pe=[]
for m in range(12):
    daily_eto+= [ETo_m[m]]*days[m]; daily_pe+=[Peff_m[m]/days[m]]*days[m]
crops={ # stages init,dev,mid,late ; Kc ini,mid,end
 'White corn':((20,35,40,30),(0.3,1.20,0.60)),
 'Tomato':((30,40,40,25),(0.6,1.15,0.80)),
 'Eggplant':((30,40,40,20),(0.6,1.05,0.90)),
 'Sweet potato':((15,30,50,30),(0.5,1.15,0.65)),
 'Peanut':((25,35,45,25),(0.4,1.15,0.60)),
}
def run(start,rainfac):
  res={}
  for c,(st,(ki,km,ke)) in crops.items():
    L=sum(st); etc=0; pe=0
    for d in range(L):
        if d<st[0]: k=ki
        elif d<st[0]+st[1]: k=ki+(km-ki)*(d-st[0]+1)/st[1]
        elif d<st[0]+st[1]+st[2]: k=km
        else: k=km+(ke-km)*(d-st[0]-st[1]-st[2]+1)/st[3]
        etc+=k*daily_eto[(start+d)%365]; pe+=daily_pe[(start+d)%365]*rainfac
    irr=max(etc-pe,0)
    res[c]=dict(days=L,ETc_mm=round(etc),Peff_mm=round(pe),NetIrr_mm=round(irr),NetIrr_m3_per_ha=round(irr*10))
  return res
for name,(s,f) in {'Dry season, normal rain (plant Jan 1)':(0,1.0),'Dry season, El Nino (40% of normal rain)':(0,0.4),'Wet season, normal (plant Jun 1)':(151,1.0)}.items():
    print(name)
    for c,v in run(s,f).items(): print('  ',c,v)
