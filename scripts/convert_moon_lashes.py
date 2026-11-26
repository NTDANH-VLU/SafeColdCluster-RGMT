"""Moon Lashes appointment export -> (1) pseudonymised research file, (2) runner contract.

  python scripts/convert_moon_lashes.py RAW.csv --salt-file SALT --pseudo OUT_PSEUDO.csv --standard OUT_STD.csv

(1) drops client names, staff names and free-text fields; customer and
appointment identifiers are replaced by HMAC-SHA256(salt, id). The salt is
kept outside the repository.
(2) keeps realised visits only: real rows (data_origin == 'real'), status not
Cancelled/No Show, scheduled date <= export date 2026-08-31, net sales > 0.
One appointment = one basket; day 1 = 2021-09-29.
"""
import argparse,hmac,hashlib,json
import pandas as pd

EXPORT_DATE=pd.Timestamp("2026-08-31 23:59:59")
DAY0=pd.Timestamp("2021-09-29")
REALISED={"Confirmed","New","Completed","Started","Arrived"}


def h(salt,x,n=16):
    return hmac.new(salt,str(x).encode(),hashlib.sha256).hexdigest()[:n]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("raw");ap.add_argument("--salt-file",required=True)
    ap.add_argument("--pseudo",required=True);ap.add_argument("--standard",required=True)
    ap.add_argument("--strict",action="store_true",
                    help="sensitivity: count only Confirmed/Completed/Started/Arrived (exclude New)")
    a=ap.parse_args()
    salt=open(a.salt_file,"rb").read().strip()
    d=pd.read_csv(a.raw,low_memory=False,parse_dates=["timestamp"])
    p=pd.DataFrame({
        "store_id":d.store_id,"location":d.Location,"data_origin":d.data_origin,
        "customer_key":d.customer_id.map(lambda x:h(salt,x)),
        "appointment_key":d.transaction_id.map(lambda x:h(salt,x,12)),
        "scheduled":d.timestamp,"status":d.Status,"category":d.Category,
        "service":d.Service.astype(str).str.strip(),"duration":d["Duration (mins)"],
        "net_sales":d["Net sales"]})
    p.to_csv(a.pseudo,index=False)
    realised=REALISED-{"New"} if a.strict else REALISED
    r=p[(p.data_origin=="real")&p.status.isin(realised)&(p.scheduled<=EXPORT_DATE)&(p.net_sales>0)]
    cust={k:i+1 for i,k in enumerate(sorted(r.customer_key.unique()))}
    appt={k:i+1 for i,k in enumerate(sorted(r.appointment_key.unique()))}
    std=pd.DataFrame({
        "household_key":r.customer_key.map(cust),"STORE_ID":r.store_id,
        "BASKET_ID":r.appointment_key.map(appt),
        "DAY":(r.scheduled.dt.normalize()-DAY0).dt.days+1,
        "PRODUCT_ID":r.service.map(lambda s:int(hashlib.md5(s.encode()).hexdigest()[:8],16)),
        "QUANTITY":1.0,"SALES_VALUE":r.net_sales.astype(float)})
    std.to_csv(a.standard,index=False)
    meta={"strict":bool(a.strict),"raw_rows":int(len(d)),"synthetic_rows_excluded":int((d.data_origin!="real").sum()),
          "realised_real_rows":int(len(std)),
          "rows_by_store":{int(k):int(v) for k,v in std.STORE_ID.value_counts().items()},
          "customers_by_store":{int(k):int(v) for k,v in std.groupby("STORE_ID").household_key.nunique().items()},
          "location2_first_sustained_day":int((pd.Timestamp("2025-05-08")-DAY0).days+1)}
    json.dump(meta,open(a.standard.replace(".csv","_meta.json"),"w"),indent=1)
    print(json.dumps(meta))


if __name__=="__main__":
    main()
