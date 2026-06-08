# %%
from rdkit.Chem import Descriptors

for name, fn in Descriptors.descList:
    print(name, fn.__doc__)
