import hashlib,json,sys
from pathlib import Path
for line in Path('inputs.sha256').read_text().splitlines():
 h,p=line.split(maxsplit=1); assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
print('Input checksums passed',sys.version)
