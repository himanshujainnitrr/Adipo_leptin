from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd
P=Path(__file__).resolve().parent.parent/'data'
P.mkdir(exist_ok=True)
urlretrieve('https://archive.ics.uci.edu/static/public/451/data.csv', P/'Coimbra_full.csv')
d=pd.read_csv(P/'Coimbra_full.csv')
assert len(d)==116 and set(d.Classification)=={1,2}
print('Full UCI dataset saved to',P/'Coimbra_full.csv')
