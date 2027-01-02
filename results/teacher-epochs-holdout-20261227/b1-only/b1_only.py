"""只把折數限制在 B1 後執行登記過的 2.2-27 分析程式；其他完全不改。"""

import importlib.util
import sys
from pathlib import Path

p = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(p.parent))
spec = importlib.util.spec_from_file_location("ep5", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.FOLDS = m.B1
m.GROUPS = {"B1": m.B1}
sys.argv = [str(p), *sys.argv[2:]]
m.main()
