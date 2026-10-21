#!/usr/bin/env bash
# 下載 HCRL Car-Hacking 資料集，解出五個檔案，核對檢查碼。來源、引用、格式見 docs/data.md。
#
# 用法：
#   scripts/get_car_hacking.sh [目的地]   預設 ~/data/can-fl/raw/car-hacking
# 在主機一：
#   scripts/host1_job.sh start get-car-hacking 'scripts/get_car_hacking.sh'
set -euo pipefail

URL='https://www.dropbox.com/scl/fo/9rwsf9pclhvv9xxloojom/AF7JeRW893grZkigkulkAHk?rlkey=3h6zamu3kc262lrnipu5qden8&dl=1'
SUMS=$(cd "$(dirname "$0")" && pwd)/car_hacking.sha256
DEST=${1:-$HOME/data/can-fl/raw/car-hacking}

mkdir -p "$DEST"
cd "$DEST"
if sha256sum --quiet --check "$SUMS" >/dev/null 2>&1; then
    echo "已經有了，檢查碼都對：$DEST"
    exit 0
fi

# 約 950 MB
curl -sS -L --retry 3 -o car-hacking.zip "$URL"
sha256sum car-hacking.zip

# normal 在壓縮檔裡另有一份 .7z，內容跟 .txt 一樣，不用解
python3 -I - car-hacking.zip <<'EOF'
import os, shutil, sys, zipfile

names = ["DoS_dataset.csv", "Fuzzy_dataset.csv", "gear_dataset.csv", "RPM_dataset.csv",
         "normal_run_data/normal_run_data.txt"]
with zipfile.ZipFile(sys.argv[1]) as z:
    for name in names:
        with z.open(name) as src, open(os.path.basename(name), "wb") as dst:
            shutil.copyfileobj(src, dst)
EOF
rm car-hacking.zip

# 核對解出來的檔案，不核對壓縮檔：Dropbox 是下載時才把資料夾打包，不保證每次都一樣
# （2026-10-21 兩次下載的壓縮檔相同，SHA256 c47c1391…8de9）
sha256sum --check "$SUMS"
