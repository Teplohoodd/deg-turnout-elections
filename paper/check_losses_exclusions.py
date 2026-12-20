"""Проверка: оценка связи потерь с голосованием без приграничных областей и с контролем числа ударов.
Вход: analysis_svo/v2/svo_areas_2016_2026.csv, analysis_strikes/data/strikes_areas.csv. Модель как в estimate_v1.py."""
import sys, numpy as np, pandas as pd, statsmodels.formula.api as smf
A=pd.read_csv(sys.argv[1]); S=pd.read_csv(sys.argv[2])
d=A[A.in_all_years & A.adults2020.gt(0) & ~A.federal_city].copy()
d["x"]=d.deaths_pre2026_per1000_adults; sd=d.x.std()
d["dE"]=100*(d.er_share_2026-d.er_share_2021); d["dT"]=100*(d.turnout_2026-d.turnout_2021)
d["lpop"]=np.log(d.adults2020); d["w"]=d.voters_2021
d=d.merge(S[["area_id","hit_26"]],on="area_id",how="left"); d["ls"]=np.log1p(d.hit_26.fillna(0))
def fit(y,data,extra=""):
    m=smf.wls(f"{y} ~ x + C(region)+urban_share+lpop{extra}",data,weights=data.w).fit(cov_type="cluster",cov_kwds={"groups":pd.factorize(data.region)[0]})
    return round(m.params["x"]*sd,2), round(m.pvalues["x"],3), int(m.nobs)
nb=~d.region.str.contains("Белгород|Курск|Брянск|Крым|Севастополь")
for name,data,extra in [("все районы",d,""),("без приграничных областей и Крыма",d[nb],""),("с контролем ударов",d,"+ls"),("без приграничных, с контролем ударов",d[nb],"+ls")]:
    print(name,"ЕР",fit("dE",data,extra),"явка",fit("dT",data,extra))
