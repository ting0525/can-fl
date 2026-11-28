# 筆電和主機一的進度同步（2026-11-28，使用者：「我會分別在兩台電腦上面做操作」）。
# GitHub 的 main 是中心：開工先拉，收工就推。兩台都是 Windows，用 PowerShell 5.1 也能跑。
#
#   開工（拉最新）：  powershell -ExecutionPolicy Bypass -File scripts\sync.ps1
#   收工（提交＋推）：powershell -ExecutionPolicy Bypass -File scripts\sync.ps1 -Push -Message "Short English summary"
#   只看狀態：        powershell -ExecutionPolicy Bypass -File scripts\sync.ps1 -Status
#
# 安全規則：只在 main 上做；不強制推送；單檔超過 50 MB 就停；有衝突就停下來，不自動合併。
# 資料、權重、分數、outputs/ 都在 .gitignore 裡，不會被帶上去。
param(
    [switch]$Push,
    [switch]$Status,
    [string]$Message = "",
    [string]$Trailer = ""  # 例如 Co-Authored-By 行，放在提交訊息最後
)

$ErrorActionPreference = "Continue"  # 5.1 下 git 寫 stderr 會被當錯誤；改看結束碼
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Git {
    # 函式名不能叫 Git（PowerShell 不分大小寫，會呼叫到自己）
    $out = & git.exe @args 2>&1 | ForEach-Object { "$_" }
    $script:GitExit = $LASTEXITCODE
    return $out
}

function Stop-Sync([string]$why) {
    Write-Host ""
    Write-Host "!!! 停下來了：$why" -ForegroundColor Red
    exit 1
}

$machine = $env:COMPUTERNAME
$branch = (Invoke-Git rev-parse --abbrev-ref HEAD) -join ""
if ($branch -ne "main") { Stop-Sync "目前在 $branch，不是 main。先 git switch main。" }
if ((Test-Path .git\rebase-merge) -or (Test-Path .git\rebase-apply) -or (Test-Path .git\MERGE_HEAD)) {
    Stop-Sync "上次的合併還沒處理完（git status 看衝突的檔）。處理完再同步，或 git rebase --abort 放棄。"
}

Write-Host "== $machine：跟 GitHub 比對"
Invoke-Git fetch --prune origin | Out-Null
if ($GitExit -ne 0) { Stop-Sync "連不上 GitHub（git fetch 失敗）。" }
$before = (Invoke-Git rev-parse HEAD) -join ""
$counts = ((Invoke-Git rev-list --left-right --count "HEAD...origin/main") -join "").Trim() -split "\s+"
$ahead, $behind = [int]$counts[0], [int]$counts[1]
$dirty = @(Invoke-Git status --porcelain | Where-Object { $_ })
Write-Host ("   本機比 GitHub：多 {0} 個提交、少 {1} 個；沒提交的改動 {2} 個檔" -f $ahead, $behind, $dirty.Count)

if ($Status) {
    $dirty | ForEach-Object { "   $_" }
    exit 0
}

# 1. 先拉（收工也先拉，提交才會疊在最新的上面）
if ($behind -gt 0) {
    Write-Host "== 拉 GitHub 上新的 $behind 個提交"
    Invoke-Git pull --rebase --autostash origin main | ForEach-Object { "   $_" }
    if ($GitExit -ne 0) { Stop-Sync "拉的時候有衝突。請 AI 幫忙看 git status 列出的衝突檔，合併後再同步。" }
    Invoke-Git log --oneline "$before..HEAD" | ForEach-Object { "   + $_" }
}

if (-not $Push) {
    if (Invoke-Git status --porcelain) {
        Write-Host "== 還有沒提交的改動（收工時用 -Push 一起推上去）："
        Invoke-Git status --short | ForEach-Object { "   $_" }
    }
    Write-Host "== 完成：已經是最新的 main"
    exit 0
}

# 2. 收工：提交、推送
Invoke-Git add -A | Out-Null
$staged = Invoke-Git diff --cached --name-only
if ($staged) {
    if (-not $Message) { Stop-Sync "有改動要提交，請用 -Message 寫一句英文說明。" }
    Write-Host "== 這次要提交的檔："
    Invoke-Git diff --cached --stat=120 | ForEach-Object { "   $_" }
    $big = @()
    foreach ($f in $staged) {
        if ((Test-Path -LiteralPath $f) -and ((Get-Item -LiteralPath $f).Length -gt 50MB)) { $big += $f }
    }
    if ($big) {
        Invoke-Git reset -q | Out-Null
        Stop-Sync ("這些檔超過 50 MB，不能放進 git：" + ($big -join "、") + "。改放主機的 ~/data 或加進 .gitignore。")
    }
    $msg = @("-m", $Message, "-m", "Synced from $machine.")
    if ($Trailer) { $msg += @("-m", $Trailer) }
    Invoke-Git commit -q @msg | Out-Null
    if ($GitExit -ne 0) { Stop-Sync "git commit 失敗。" }
} elseif ($ahead -eq 0) {
    Write-Host "== 沒有要推的東西，已經是最新的 main"
    exit 0
}

for ($try = 1; $try -le 2; $try++) {
    Write-Host "== 推上 GitHub"
    Invoke-Git push origin main | ForEach-Object { "   $_" }
    if ($GitExit -eq 0) { break }
    if ($try -eq 2) { Stop-Sync "推送失敗（可能另一台剛推過又衝突）。請 AI 幫忙看。" }
    Write-Host "   GitHub 上有新的提交，先拉再推一次"
    Invoke-Git pull --rebase --autostash origin main | ForEach-Object { "   $_" }
    if ($GitExit -ne 0) { Stop-Sync "拉的時候有衝突。請 AI 幫忙看 git status 列出的衝突檔。" }
}
Invoke-Git log --oneline -3 | ForEach-Object { "   $_" }
Write-Host "== 完成：$machine 的進度已經在 GitHub 的 main 上"
