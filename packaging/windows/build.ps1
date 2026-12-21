<#
.SYNOPSIS
  Builds georeg's two Windows installers from one offline bundle (Python, the locked
  packages, the web app, the matcher weights, PostgreSQL, WinSW), signed when a certificate
  is given: the MSI for a site's administrators (ADR 0007, WiX v6), and the per-user
  setup.exe that needs no administrator (ADR 0020, NSIS).

.DESCRIPTION
  Needs uv, Node 22, the WiX v6 .NET tool (dotnet tool install --global wix) and Visual
  Studio's C++ redistributables (its "C++ build tools" have them). Every
  download is checked against a pinned SHA-256 (uv.lock, weights.toml, downloads.toml),
  so the same commit builds the same bundle. A site downloads nothing.

.EXAMPLE
  pwsh packaging/windows/build.ps1 -Out build\windows
  pwsh packaging/windows/build.ps1 -Out build\windows -CertFile site.pfx  # signed
#>
param(
  [string]$Out = "build\windows",
  [string]$CertFile = "",
  [string]$TimestampUrl = "http://timestamp.digicert.com",
  # "high" for a release; pull requests build faster with "medium".
  [ValidateSet("none", "low", "medium", "high", "mszip")]
  [string]$Compression = "high"
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$PSNativeCommandUseErrorActionPreference = $true

function Copy-CppRuntime([string[]]$Folders) {
  # PyTorch and PostgreSQL need Microsoft's C++ runtime, which a PC may lack and only an
  # administrator may install: its DLLs go beside the programs, as Microsoft allows.
  $VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  if (-not (Test-Path $VsWhere)) { throw "vswhere.exe not found: install Visual Studio's C++ build tools" }
  $Runtime = & $VsWhere -products * -property installationPath |
    ForEach-Object { Get-ChildItem "$_\VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT" -Directory } |
    Sort-Object { [version](Get-Item (Join-Path $_.FullName "msvcp140.dll")).VersionInfo.FileVersionRaw } -Descending |
    Select-Object -First 1
  if (-not $Runtime) { throw "no x64 C++ redistributables in Visual Studio" }
  Write-Host "the C++ runtime: $($Runtime.FullName)"
  foreach ($f in $Folders) { Copy-Item (Join-Path $Runtime.FullName "*.dll") $f -Force }
}

function Set-Signature([string[]]$Files) {
  if (-not $CertFile) { Write-Warning "no certificate given: not signed"; return }
  if (-not $env:GEOREG_SIGN_PASSWORD) { throw "set GEOREG_SIGN_PASSWORD for $CertFile" }
  # signtool is in the Windows SDK, not on PATH: take the newest x64 one.
  $SignTool = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" |
    Sort-Object FullName -Descending | Select-Object -First 1
  if (-not $SignTool) { throw "signtool.exe not found: install the Windows SDK" }
  # Into this user's store first, so the password never sits on a command line.
  $Secure = ConvertTo-SecureString $env:GEOREG_SIGN_PASSWORD -AsPlainText -Force
  $Cert = Import-PfxCertificate -FilePath $CertFile -CertStoreLocation Cert:\CurrentUser\My -Password $Secure
  try {
    foreach ($f in $Files) {
      & $SignTool.FullName sign /fd SHA256 /td SHA256 /tr $TimestampUrl /sha1 $Cert.Thumbprint $f
      & $SignTool.FullName verify /pa $f
    }
  } finally {
    Remove-Item -Force "Cert:\CurrentUser\My\$($Cert.Thumbprint)"
  }
}

$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$Out = [IO.Path]::GetFullPath((Join-Path $Repo $Out))
$Stage = Join-Path $Out "georeg"
$Cache = Join-Path $Out "downloads"
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
New-Item -ItemType Directory -Force $Stage, $Cache | Out-Null
Push-Location $Repo
try {
  $Version = (Select-String -Path pyproject.toml -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
  # An MSI version is numbers only: a release candidate (1.0.0rc1) installs as 1.0.0, and
  # the release replaces it (the package allows same-version upgrades). The file keeps rc1.
  $MsiVersion = $Version -replace '[^0-9.].*$', ''

  Write-Host "1/7 Python 3.12 (a relocatable CPython build, through uv)"
  $PyHome = Join-Path $Out "uv-python"
  uv python install 3.12 --install-dir $PyHome
  # The versioned folder, not uv's cpython-3.12-... link to it (a junction).
  $Py = Get-ChildItem $PyHome -Directory -Filter "cpython-3.12.*-windows-x86_64-none" |
    Where-Object { -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) } |
    Select-Object -First 1
  Copy-Item $Py.FullName (Join-Path $Stage "python") -Recurse
  $Python = Join-Path $Stage "python\python.exe"
  Remove-Item -ErrorAction SilentlyContinue (Join-Path $Stage "python\Lib\EXTERNALLY-MANAGED")

  Write-Host "2/7 The locked packages, checked against uv.lock's hashes"
  $Req = Join-Path $Out "requirements.txt"
  uv export --frozen --no-dev --no-emit-project --format requirements-txt -o $Req
  uv pip install --python $Python --require-hashes --no-deps -r $Req

  Write-Host "3/7 The web app and georeg itself"
  Push-Location web
  try { npm ci; npm run build } finally { Pop-Location }
  $Wheels = Join-Path $Out "wheel"
  uv build --wheel --out-dir $Wheels
  $Wheel = Get-ChildItem $Wheels -Filter "georeg-*.whl" | Select-Object -First 1
  uv pip install --python $Python --no-deps $Wheel.FullName
  & $Python -I -c "import georeg.cli, georeg.coordinator.api; print('georeg imports')"

  Write-Host "4/7 Matcher weights and the bundled programs, checked against their SHA-256"
  foreach ($m in "src/georeg/matching/weights.toml", "packaging/windows/downloads.toml") {
    $state = uv run georeg-data validate $m
    if ($state -notmatch "\(frozen,") {
      throw "$m is not frozen, so its downloads would not be checked: run georeg-data freeze on it, review and commit the checksums"
    }
  }
  uv run georeg-data fetch src/georeg/matching/weights.toml --root $Cache
  uv run georeg-data fetch packaging/windows/downloads.toml --root $Cache
  # GEOREG_WEIGHTS names a fetch root: <root>\weights\<item>\<file>.
  New-Item -ItemType Directory -Force (Join-Path $Stage "weights"), (Join-Path $Stage "winsw") | Out-Null
  Copy-Item (Join-Path $Cache "weights") (Join-Path $Stage "weights") -Recurse
  Copy-Item (Join-Path $Cache "windows-bundle\winsw\WinSW-x64.exe") (Join-Path $Stage "winsw")
  $PgZip = Get-ChildItem (Join-Path $Cache "windows-bundle\postgresql") -Filter "*.zip" | Select-Object -First 1
  # The server, its libraries and tools straight into place (Windows' tar): not
  # pgAdmin, StackBuilder or the docs.
  tar -xf $PgZip.FullName -C $Stage pgsql/bin pgsql/lib pgsql/share
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue `
    (Join-Path $Stage "pgsql\bin\pgAdmin*"), (Join-Path $Stage "pgsql\bin\stackbuilder*")

  Copy-CppRuntime (Join-Path $Stage "python"), (Join-Path $Stage "pgsql\bin")
  # What only compiles C++ against PyTorch: size, and its longest paths.
  $Torch = Join-Path $Stage "python\Lib\site-packages\torch"
  Remove-Item -Recurse -Force (Join-Path $Torch "include"), (Join-Path $Torch "share")
  Remove-Item -Force (Join-Path $Torch "lib\*.lib")
  # Windows' 260-character limit is on unless an administrator lifts it. 90 are left for
  # C:\Users\<name>\AppData\Local\Programs\georeg\ and __pycache__'s longer names.
  $Long = Get-ChildItem $Stage -Recurse -File |
    Where-Object { $_.FullName.Length - $Stage.Length -gt 170 }
  if ($Long) { throw "paths too long for a user's folder: $($Long.FullName -join ', ')" }

  Write-Host "5/7 The MSI"
  $Msi = Join-Path $Out "georeg-$Version.msi"
  wix build packaging/windows/georeg.wxs -arch x64 -ext WixToolset.Util.wixext `
    -bindpath "Bundle=$Stage" -d "Version=$MsiVersion" -d "Compression=$Compression" -o $Msi

  Write-Host "6/7 The per-user installer"
  $Tools = Join-Path $Out "nsis"
  if (Test-Path $Tools) { Remove-Item -Recurse -Force $Tools }
  Expand-Archive (Get-ChildItem (Join-Path $Cache "windows-bundle\nsis") -Filter "*.zip").FullName $Tools
  $MakeNsis = (Get-ChildItem $Tools -Recurse -Filter makensis.exe |
    Where-Object { $_.Directory.Name -eq "Bin" }).FullName
  $Setup = Join-Path $Out "georeg-$Version-user-setup.exe"
  $Compressor = if ($Compression -eq "high") { "lzma" } else { "zlib" }
  & $MakeNsis /V2 /INPUTCHARSET UTF8 "/DBUNDLE=$Stage" "/DVERSION=$Version" "/DNUMBERS=$MsiVersion" `
    "/DCOMPRESSOR=$Compressor" "/DOUT=$Setup" packaging\windows\georeg.nsi

  Write-Host "7/7 Signing"
  Set-Signature $Msi, $Setup
  foreach ($f in $Msi, $Setup) {
    $Hash = (Get-FileHash $f -Algorithm SHA256).Hash.ToLower()
    "$Hash  $(Split-Path $f -Leaf)" | Set-Content "$f.sha256"
    Write-Host "built $f ($([math]::Round((Get-Item $f).Length / 1MB)) MB, sha256 $Hash)"
  }
} finally {
  Pop-Location
}
