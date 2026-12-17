import math
lat=math.radians(8+24/60+32.7/3600); z=182
months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
days=[31,28,31,30,31,30,31,31,30,31,30,31]
rain=[97.6,85.3,57.6,62.1,128.9,220.1,247.3,197.4,220.8,191.6,127.1,137.5]
tmax=[29.8,30.3,31.4,32.6,33.0,32.1,31.7,32.2,32.1,31.5,31.1,30.4]
tmin=[21.7,21.6,21.9,22.7,23.3,22.9,22.6,22.6,22.5,22.4,22.2,22.1]
rh=[85,84,81,79,80,83,84,82,83,84,84,85]
u10=[2,2,2,2,2,1,1,1,2,2,2,2]
J=[15,46,74,105,135,166,196,227,258,288,319,349]
P=101.3*((293-0.0065*z)/293)**5.26; gam=0.000665*P
es=lambda T:0.6108*math.exp(17.27*T/(T+237.3))
out=[]
for i,m in enumerate(months):
    T=(tmax[i]+tmin[i])/2
    dr=1+0.033*math.cos(2*math.pi*J[i]/365); d=0.409*math.sin(2*math.pi*J[i]/365-1.39)
    ws=math.acos(-math.tan(lat)*math.tan(d))
    Ra=24*60/math.pi*0.082*dr*(ws*math.sin(lat)*math.sin(d)+math.cos(lat)*math.cos(d)*math.sin(ws))
    Rs=0.19*math.sqrt(tmax[i]-tmin[i])*Ra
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
dry=out[0:4]; print('Jan-Apr ETo total',round(sum(o[2] for o in dry),1),'rain',round(sum(o[3] for o in dry),1),'Peff',round(sum(o[4] for o in dry),1))
print('mean ETo Jan-Apr mm/d',round(sum(o[2] for o in dry)/120,2))
