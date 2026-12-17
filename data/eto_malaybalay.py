import math
lat=math.radians(8+9/60+4.8/3600); z=689.5
months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
days=[31,28,31,30,31,30,31,31,30,31,30,31]
rain=[174.8,112.8,104.1,118.3,240.1,319.5,350.2,300.7,290.8,292.1,177.6,160.9]
tmax=[29.1,29.7,30.7,31.6,31.1,29.9,29.1,29.2,29.5,29.8,30.1,29.8]
tmin=[17.9,17.6,17.7,18.3,19.2,19.2,19.0,18.9,18.8,18.8,18.5,18.3]
rh=[86,84,82,81,84,87,88,88,88,87,86,86]
u10=[1]*12
J=[15,46,74,105,135,166,196,227,258,288,319,349]
P=101.3*((293-0.0065*z)/293)**5.26; gam=0.000665*P
es=lambda T:0.6108*math.exp(17.27*T/(T+237.3))
out=[]
for i,m in enumerate(months):
    T=(tmax[i]+tmin[i])/2
    dr=1+0.033*math.cos(2*math.pi*J[i]/365); d=0.409*math.sin(2*math.pi*J[i]/365-1.39)
    ws=math.acos(-math.tan(lat)*math.tan(d))
    Ra=24*60/math.pi*0.082*dr*(ws*math.sin(lat)*math.sin(d)+math.cos(lat)*math.cos(d)*math.sin(ws))
    Rs=0.16*math.sqrt(tmax[i]-tmin[i])*Ra
    Rso=(0.75+2e-5*z)*Ra
    Rns=0.77*Rs
    esm=(es(tmax[i])+es(tmin[i]))/2; ea=rh[i]/100*esm
    s=5.670e-9*24*3600/1e6  # MJ m-2 day-1 K-4 -> 4.903e-9
    s=4.903e-9
    Rnl=s*(((tmax[i]+273.16)**4+(tmin[i]+273.16)**4)/2)*(0.34-0.14*math.sqrt(ea))*(1.35*min(Rs/Rso,1)-0.35)
    Rn=Rns-Rnl
    D=4098*es(T)/(T+237.3)**2
    u2=u10[i]*4.87/math.log(67.8*10-5.42)
    ETo=(0.408*D*Rn+gam*900/(T+273)*u2*(esm-ea))/(D+gam*(1+0.34*u2))
    Peff=0.8*rain[i]-25 if rain[i]>75 else max(0.6*rain[i]-10,0)
    out.append((m,round(ETo,2),round(ETo*days[i],1),rain[i],round(Peff,1)))
for o in out: print(o)
import json; json.dump({'ETo':[o[1] for o in out],'Peff':[o[4] for o in out]},open('/tmp/ag/mlb.json','w'))
dry=out[0:4]; print('Jan-Apr ETo total',round(sum(o[2] for o in dry),1),'rain',round(sum(o[3] for o in dry),1),'Peff',round(sum(o[4] for o in dry),1))
print('mean ETo Jan-Apr mm/d',round(sum(o[2] for o in dry)/120,2))
