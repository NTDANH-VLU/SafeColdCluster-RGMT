"""Convert Online Retail II to the standard transaction contract used by the runner."""
import pyreadr,pandas as pd,numpy as np,hashlib,json,sys
src,out=sys.argv[1],sys.argv[2]
d=pyreadr.read_r(src)['onlineretail2']
n_raw=len(d)
d=d.dropna(subset=['CustomerID','InvoiceDate','Quantity','Price','Country'])
inv=d.Invoice.astype(str)
d=d[(d.Quantity>0)&(d.Price>0)&inv.str.fullmatch(r'\d+')]
countries=sorted(d.Country.unique())
cmap={c:i+1 for i,c in enumerate(countries)}
out_df=pd.DataFrame({
 'household_key':d.CustomerID.astype(int),
 'STORE_ID':d.Country.map(cmap).astype(int),
 'BASKET_ID':d.Invoice.astype(int),
 'DAY':(d.InvoiceDate.dt.normalize()-pd.Timestamp('2009-12-01')).dt.days.astype(int)+1,
 'PRODUCT_ID':d.StockCode.astype(str).map(lambda s:int(hashlib.md5(s.encode()).hexdigest()[:8],16)),
 'QUANTITY':d.Quantity.astype(float),
 'SALES_VALUE':(d.Quantity*d.Price).astype(float)})
out_df.to_csv(out,index=False)
json.dump({'raw_rows':n_raw,'clean_rows':len(out_df),'country_ids':cmap},open(out.replace('.csv','_meta.json'),'w'),indent=1)
print(n_raw,len(out_df),cmap['France'],cmap['Germany'],cmap['United Kingdom'])
