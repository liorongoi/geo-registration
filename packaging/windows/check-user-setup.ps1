<#
.SYNOPSIS
  Checks the per-user installer (ADR 0020) as its users meet it: a standard Windows account,
  in no administrators' group and with a Hebrew name, installs it, starts georeg from its
  Start menu entry, starts it twice, upgrades it while it runs, and uninstalls it.

.DESCRIPTION
  For a throwaway machine (CI), run as an administrator: it makes the account and leaves it.
  -Out gets screenshots and georeg's logs.
#>
param([Parameter(Mandatory)][string]$Setup, [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
New-Item -ItemType Directory -Force $Out | Out-Null

$Name = [string]::new([char[]](0x05DE, 0x05E9, 0x05EA, 0x05DE, 0x05E9))  # "user", in Hebrew
$Password = ConvertTo-SecureString ("Aa1!" + [guid]::NewGuid()) -AsPlainText -Force
New-LocalUser $Name -Password $Password | Out-Null
Add-LocalGroupMember -SID "S-1-5-32-545" -Member $Name  # Users, and nothing more
$Login = [pscredential]::new("$env:COMPUTERNAME\$Name", $Password)

# A place the account may read and run from.
$Shared = "C:\georeg-user-check"
New-Item -ItemType Directory -Force $Shared | Out-Null
icacls $Shared /grant "*S-1-5-32-545:(OI)(CI)M" | Out-Null
Copy-Item $Setup "$Shared\setup.exe"

function Invoke-AsUser([string]$Program, [string]$Arguments, [int]$Minutes = 0) {
  # Its exit code after at most $Minutes; 0 minutes: started, not waited for.
  $given = @{ FilePath = $Program; Credential = $Login; LoadUserProfile = $true
              WorkingDirectory = $Shared; PassThru = $true; Environment = $UserEnvironment }
  if ($Arguments) { $given.ArgumentList = $Arguments }
  $p = Start-Process @given
  $null = $p.Handle  # kept open, or the exit code is lost
  if (-not $Minutes) { return }
  if (-not $p.WaitForExit($Minutes * 60000)) { throw "$Program $Arguments still runs after $Minutes minutes" }
  $p.ExitCode
}

Add-Type -AssemblyName System.Windows.Forms, System.Drawing
function Save-Screen([string]$File) {
  try {
    $b = [System.Windows.Forms.SystemInformation]::VirtualScreen
    $image = [System.Drawing.Bitmap]::new($b.Width, $b.Height)
    [System.Drawing.Graphics]::FromImage($image).CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
    $image.Save((Join-Path (Resolve-Path $Out) "$File.png"))
  } catch { Write-Warning "no screenshot ($_)" }
}

# Windows' file window, by messages to its controls: keystrokes go to whatever has the focus.
Add-Type @"
using System; using System.Runtime.InteropServices; using System.Text;
public static class Dialog {
  [StructLayout(LayoutKind.Sequential)] struct Rect { public int L, T, R, B; }
  [StructLayout(LayoutKind.Sequential)] struct Point { public int X, Y; }
  delegate bool Each(IntPtr w, IntPtr l);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern IntPtr FindWindowW(string cls, string title);
  [DllImport("user32.dll")] static extern bool GetWindowRect(IntPtr w, out Rect r);
  [DllImport("user32.dll")] static extern IntPtr WindowFromPoint(Point p);
  [DllImport("user32.dll")] static extern IntPtr GetAncestor(IntPtr w, uint flags);
  [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr w);
  [DllImport("user32.dll")] static extern bool EnumChildWindows(IntPtr w, Each f, IntPtr l);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetClassNameW(IntPtr w, StringBuilder s, int n);
  [DllImport("user32.dll")] static extern IntPtr GetParent(IntPtr w);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern IntPtr SendMessageW(IntPtr w, uint m, IntPtr a, string b);
  [DllImport("user32.dll")] static extern bool PostMessageW(IntPtr w, uint m, IntPtr a, IntPtr b);
  [DllImport("user32.dll")] static extern IntPtr GetDlgItem(IntPtr w, int id);
  static string Class(IntPtr w) { var s = new StringBuilder(64); GetClassNameW(w, s, 64); return s.ToString(); }
  public static IntPtr Find(string title) { return FindWindowW("#32770", title); }
  [DllImport("user32.dll")] static extern bool EnumWindows(Each f, IntPtr l);
  static string Text(IntPtr w) {
    var s = new StringBuilder(256);
    SendMessageW(w, 0x000D, new IntPtr(256), s);  // WM_GETTEXT
    return s.ToString();
  }
  // A question of the same program has the same title as its window: told by its No button.
  public static IntPtr Question(string title) {
    IntPtr found = IntPtr.Zero;
    EnumWindows((w, l) => {
      if (Class(w) != "#32770" || !IsWindowVisible(w) || GetDlgItem(w, 7) == IntPtr.Zero || Text(w) != title) return true;
      found = w;
      return false;
    }, IntPtr.Zero);
    return found;
  }
  public static string Open() {  // every open dialog and what it says, for a failure's log
    var all = new StringBuilder();
    EnumWindows((w, l) => {
      if (Class(w) != "#32770" || !IsWindowVisible(w)) return true;
      all.AppendLine(w + " " + Text(w));
      EnumChildWindows(w, (c, m) => {
        if (IsWindowVisible(c)) all.AppendLine("    " + Class(c) + ": " + Text(c));
        return true;
      }, IntPtr.Zero);
      return true;
    }, IntPtr.Zero);
    return all.ToString();
  }
  public static bool OnTop(IntPtr w) {
    Rect r; GetWindowRect(w, out r);
    var p = new Point { X = (r.L + r.R) / 2, Y = (r.T + r.B) / 2 };
    return GetAncestor(WindowFromPoint(p), 2) == w;
  }
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern IntPtr SendMessageW(IntPtr w, uint m, IntPtr a, StringBuilder b);
  public static bool Press(IntPtr w, int id = 1) {  // 1: Next, 7: No
    IntPtr b = GetDlgItem(w, id);
    // WM_COMMAND, not a click: in a window behind others, that only takes the focus from the list.
    return b != IntPtr.Zero && PostMessageW(w, 0x0111, new IntPtr(id), b);
  }
  static IntPtr Combo(IntPtr w) {
    IntPtr combo = IntPtr.Zero;
    EnumChildWindows(w, (c, l) => {
      if (Class(c) != "ComboBox" || !IsWindowVisible(c)) return true;
      combo = c;
      return false;
    }, IntPtr.Zero);
    return combo;
  }
  public static string ComboText(IntPtr w) {
    var s = new StringBuilder(64);
    SendMessageW(Combo(w), 0x000D, new IntPtr(64), s);  // WM_GETTEXT
    return s.ToString();
  }
  public static void SetCombo(IntPtr w, string text) { SendMessageW(Combo(w), 0x000C, IntPtr.Zero, text); }
  public static string ComboList(IntPtr w) {
    var all = new System.Collections.Generic.List<string>();
    int n = (int)SendMessageW(Combo(w), 0x0146, IntPtr.Zero, (string)null);  // CB_GETCOUNT
    for (int i = 0; i < n; i++) {
      var s = new StringBuilder(64);
      SendMessageW(Combo(w), 0x0148, new IntPtr(i), s);  // CB_GETLBTEXT
      all.Add(s.ToString());
    }
    return string.Join(" ", all);
  }
  public static bool Answer(IntPtr w, string file) {
    IntPtr name = IntPtr.Zero;  // the visible Edit in a ComboBox: "File name"
    EnumChildWindows(w, (c, l) => {
      if (Class(c) == "Edit" && IsWindowVisible(c) && Class(GetParent(c)) == "ComboBox") { name = c; return false; }
      return true;
    }, IntPtr.Zero);
    IntPtr open = GetDlgItem(w, 1);
    if (name == IntPtr.Zero || open == IntPtr.Zero) return false;
    SendMessageW(name, 0x000C, IntPtr.Zero, file);           // WM_SETTEXT
    return PostMessageW(open, 0x00F5, IntPtr.Zero, IntPtr.Zero);  // BM_CLICK
  }
}
"@

function Wait-For([string]$What, [int]$Seconds, [scriptblock]$Test) {
  $end = (Get-Date).AddSeconds($Seconds)
  while (-not (& $Test)) {
    if ((Get-Date) -gt $end) { Save-Screen "failed"; Write-Host ([Dialog]::Open()); throw "$What did not happen in $Seconds s" }
    Start-Sleep -Milliseconds 500
  }
  Write-Host "ok: $What"
}

function Get-Running {
  # Where georeg says it runs, once it answers there.
  if (-not (Test-Path $Running)) { return }
  try {
    $r = Get-Content $Running -Raw | ConvertFrom-Json
    if ((Invoke-RestMethod "$($r.url)health" -TimeoutSec 5).status -eq "ok") { return $r }
  } catch { }
}

function Assert([bool]$Ok, [string]$What) {
  if (-not $Ok) { throw "not so: $What" }
  Write-Host "ok: $What"
}

$UserEnvironment = @{}  # until its profile is there
# The account's own answer, so that this check cannot pass as an administrator.
Invoke-AsUser "$env:SystemRoot\System32\cmd.exe" "/c whoami /groups > $Shared\groups.txt" 5 | Out-Null
Assert (-not (Select-String -Path "$Shared\groups.txt" -Pattern "S-1-5-32-544" -Quiet)) "the account is no administrator"
$UserHome = (Get-CimInstance Win32_UserProfile |
  Where-Object SID -eq (Get-LocalUser $Name).SID.Value).LocalPath
# Start-Process passes this administrator's variables on: give it the account's, as at sign-in.
$UserEnvironment = @{ USERNAME = $Name; USERPROFILE = $UserHome; HOMEPATH = $UserHome.Substring(2)
                      APPDATA = "$UserHome\AppData\Roaming"; LOCALAPPDATA = "$UserHome\AppData\Local"
                      TEMP = "$UserHome\AppData\Local\Temp"; TMP = "$UserHome\AppData\Local\Temp" }
$App = "$UserHome\AppData\Local\Programs\georeg"
$Data = "$UserHome\AppData\Local\georeg"
$Running = "$Data\running.json"
$StartMenu = "$UserHome\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\georeg.lnk"
$Icon = "$UserHome\Desktop\georeg.lnk"
Write-Host "installing into $App"

try {
  # Two programs that have georeg's first ports: one on this PC only, one on every address.
  $others = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 8420),
            [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Any, 8520)
  $others | ForEach-Object { $_.Start() }
  # Its screens up to the port's, then the same install without screens.
  Invoke-AsUser "$Shared\setup.exe" ""
  Start-Sleep -Seconds 15
  Save-Screen "1-setup"
  $setup = [Dialog]::Find("georeg Setup")
  foreach ($page in "welcome", "install folder", "work folder") {
    Assert ([Dialog]::Press($setup)) "Next on the $page page"
    Start-Sleep -Seconds 3
  }
  Save-Screen "1-setup-port"
  $offered = [Dialog]::ComboList($setup)
  Assert ($offered -eq "8620 8720 8820 9420 9520 9620") "the port page lists only free ports ($offered)"
  Assert ([Dialog]::ComboText($setup) -eq "8620") "it has chosen the first of them ($([Dialog]::ComboText($setup)))"
  [Dialog]::SetCombo($setup, "8420")
  Assert ([Dialog]::ComboText($setup) -eq "8420") "another port can be typed"
  Assert ([Dialog]::Press($setup)) "Next with a port that is taken"
  Wait-For "the warning opens" 20 { [Dialog]::Question("georeg Setup") -ne [IntPtr]::Zero }
  Save-Screen "1-setup-port-taken"
  Assert ([Dialog]::Press([Dialog]::Question("georeg Setup"), 7)) "No to it"
  Start-Sleep -Seconds 2
  Assert ([Dialog]::ComboText($setup) -eq "8420") "the port page is still there"
  $others | ForEach-Object { $_.Stop() }
  Get-Process | Where-Object Path -eq "$Shared\setup.exe" | Stop-Process -Force
  Start-Sleep -Seconds 2

  $took = Measure-Command { $script:code = Invoke-AsUser "$Shared\setup.exe" "/S /WORK=$Shared\images /PORT=8620" 20 }
  Assert ($code -eq 0) "the install ends well ($code) in $([math]::Round($took.TotalSeconds)) s"
  Assert (Test-Path $StartMenu) "georeg is in the Start menu"
  Assert (Test-Path $Icon) "georeg has an icon on the desktop"
  Assert (Test-Path "$Data\pgdata\PG_VERSION") "the database is made"
  Assert ((Get-Content "$Data\desktop.json" -Raw | ConvertFrom-Json).roots.work -eq "$Shared\images") "the work folder is kept"
  Assert (-not (Get-Service "georeg*")) "no service is registered"

  $env:GEOREG_WEIGHTS = "$App\weights"
  & "$App\python\python.exe" -I -B -X utf8 "$PSScriptRoot\..\..\tools\check_contents.py" --per-user | Write-Host
  Assert ($LASTEXITCODE -eq 0) "every feature is in it"
  Remove-Item Env:GEOREG_WEIGHTS

  $took = Measure-Command {
    Invoke-AsUser "$env:SystemRoot\System32\cmd.exe" "/c start `"`" `"$Icon`""
    Start-Sleep -Seconds 5
    Save-Screen "2-starting"
    Wait-For "georeg answers" 600 { Get-Running }
  }
  Write-Host "the first start took $([math]::Round($took.TotalSeconds)) s"
  $first = Get-Running
  Start-Sleep -Seconds 5
  Save-Screen "3-running"
  Assert ($first.url -eq "http://127.0.0.1:8620/") "it is on the port chosen ($($first.url))"
  Assert ((Invoke-WebRequest "$($first.url)app/").Content -match "<div id=") "the web app is served"
  # As text: Invoke-RestMethod gives an empty list as one object.
  Assert ((Invoke-WebRequest "$($first.url)jobs").Content -eq "[]") "the queue answers"

  # A map service with a password, which must outlive the upgrade below. Nothing answers there.
  $service = @{ name = "Kept service"; source = @{
      connection = @{ url = "http://127.0.0.1:9/wmts"; auth = @{ kind = "basic"; username = "me"; password = "not-a-secret" } }
      layer = @{ kind = "xyz"; template = "{z}/{x}/{y}.png" } } } | ConvertTo-Json -Depth 5
  $saved = Invoke-RestMethod "$($first.url)connections" -Method Post -ContentType "application/json" -Body $service

  # "Browse this PC" in the web app: Windows' own file window opens above the rest, and a
  # file picked in a folder georeg did not know brings that folder with it.
  New-Item -ItemType Directory -Force "$Shared\Delivery 7" | Out-Null
  Set-Content "$Shared\Delivery 7\scene.tif" "not read here"
  $pick = Start-ThreadJob { param($url) Invoke-RestMethod "$($url)storage/pick" -Method Post -ContentType "application/json" -Body '{"what": "ortho", "start": "work:"}' } -ArgumentList $first.url
  Wait-For "Windows' file window opens" 60 { [Dialog]::Find("Choose the orthophoto") -ne [IntPtr]::Zero }
  Start-Sleep -Seconds 3  # its list fills
  Save-Screen "4-browse-this-pc"
  $window = [Dialog]::Find("Choose the orthophoto")
  Assert ([Dialog]::OnTop($window)) "it is above the browser"
  Assert ([Dialog]::Answer($window, "$Shared\Delivery 7\scene.tif")) "it takes a file name"
  Wait-For "the pick is answered" 60 { $pick.State -ne "Running" }
  $paths = @((Receive-Job $pick -ErrorAction Stop).paths)
  Assert ($paths.Count -eq 1 -and $paths[0] -eq "delivery-7:scene.tif") "the picked file is named under its folder"
  Assert ((Invoke-RestMethod "$($first.url)storage").folders."delivery-7" -eq "$Shared\Delivery 7") "its folder is georeg's to use at once"

  # What a PC without Visual C++ lacks must come from the install itself.
  $programs = @(Get-Process -Id $first.pid) + @(Get-Process postgres)
  $runtime = $programs | ForEach-Object { $_.Modules } |
    Where-Object ModuleName -match "^(msvcp|vcruntime|concrt)140" | ForEach-Object FileName | Sort-Object -Unique
  $runtime | Write-Host
  Assert (@($runtime).Count -gt 0 -and -not ($runtime | Where-Object { $_ -match "\\Windows\\" })) "the C++ runtime is the install's own"
  $open = Get-NetTCPConnection -State Listen | Where-Object OwningProcess -in $programs.Id
  Assert (-not ($open | Where-Object LocalAddress -notin "127.0.0.1", "::1")) "it listens on this PC only"

  Invoke-AsUser "$env:SystemRoot\System32\cmd.exe" "/c start `"`" `"$Icon`""
  Start-Sleep -Seconds 10
  Assert (@(Get-Process pythonw).Count -eq 1) "pressing the icon again opens no second window"

  # An upgrade while it runs: it stops georeg, replaces the programs and keeps the data.
  $key = (Get-FileHash "$Data\secrets\connections.key").Hash
  $code = Invoke-AsUser "$Shared\setup.exe" "/S" 20
  Assert ($code -eq 0) "the upgrade ends well ($code)"
  Assert (-not (Get-Process pythonw, postgres -ErrorAction SilentlyContinue)) "it stopped georeg first"
  Assert ((Get-FileHash "$Data\secrets\connections.key").Hash -eq $key) "it keeps the data"
  Invoke-AsUser "$App\python\pythonw.exe" "-I -X utf8 -m georeg.deploy.desktop --minimized"
  Wait-For "georeg answers after the upgrade" 600 { Get-Running }
  $again = Get-Running
  Assert ($again.url -eq $first.url) "the port is kept"
  Assert ((Invoke-RestMethod "$($again.url)storage").roots -contains "delivery-7") "the folder added in the web app is still there"
  Assert ((Invoke-RestMethod "$($again.url)connections/$($saved.id)").name -eq "Kept service") "the saved map service is still there"
  # The test opens the stored password with the key: it fails with an error if it cannot.
  Assert ((Invoke-WebRequest "$($again.url)connections/$($saved.id)/test" -Method Post).StatusCode -eq 200) "its password still opens"

  # Ended by force: the coordinator goes with the window, and the database it leaves behind
  # does not keep the uninstaller from its files.
  Stop-Process -Name pythonw -Force
  Wait-For "the coordinator ends with its window" 30 { -not (Get-Process python -ErrorAction SilentlyContinue | Where-Object Path -like "$App\*") }
  Assert ([bool](Get-Process postgres -ErrorAction SilentlyContinue)) "the database is left"

  # _?=: run in place, so that it can be waited for (it then cannot delete itself).
  $code = Invoke-AsUser "$App\uninstall.exe" "/S _?=$App" 10
  Assert ($code -eq 0) "the uninstall ends well ($code)"
  Assert (-not (Get-Process pythonw, postgres -ErrorAction SilentlyContinue)) "nothing runs"
  Assert (-not (Test-Path "$App\python") -and -not (Test-Path $StartMenu) -and -not (Test-Path $Icon)) "the programs are gone"
  Assert ((Test-Path "$Data\pgdata\PG_VERSION") -and (Test-Path "$Shared\images")) "the user's data stays"
} finally {
  Get-Content "$App\setup-error.txt" -ErrorAction SilentlyContinue
  Copy-Item "$Data\logs" $Out -Recurse -Force -ErrorAction SilentlyContinue
  Get-ChildItem "$Out\logs" -File -ErrorAction SilentlyContinue |
    ForEach-Object { "== $($_.Name)"; Get-Content $_.FullName -Tail 40 }
}
