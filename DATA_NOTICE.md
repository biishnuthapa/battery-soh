# Data notice

## NASA Battery Data Set (`raw/`, `raw_other/`)
B. Saha and K. Goebel, "Battery Data Set", NASA Ames Prognostics Data Repository, NASA Ames Research
Center, Moffett Field, CA, 2007. Files are unmodified copies of the `.mat` files in the public download.

## Oxford Battery Degradation Dataset 1 (`raw_oxford/`)
C. Birkl and D. Howey, "Oxford Battery Degradation Dataset 1", University of Oxford, 2017.
https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac
Please also cite: C. R. Birkl, "Diagnosis and Prognosis of Degradation in Lithium-Ion Batteries",
PhD thesis, Department of Engineering Science, University of Oxford, 2017.

The files in `raw_oxford/` are derived from that dataset by `scripts/extract_oxford.py` (1C charge
sessions; current computed as dq/dt; label = 1C discharge capacity). The dataset is made available under
the Open Database License (ODbL v1.0, http://opendatacommons.org/licenses/odbl/1.0/); its contents under
the Database Contents License (http://opendatacommons.org/licenses/dbcl/1.0/). This derived extract is
shared under the same licence.
