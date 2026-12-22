; georeg for one user, with no administrator (ADR 0020): built by packaging/windows/build.ps1
; with NSIS 3, from the folder the MSI is made from:
;
;   makensis /INPUTCHARSET UTF8 /DBUNDLE=<staged folder> /DVERSION=<x.y.z...>
;            /DNUMBERS=<x.y.z> /DCOMPRESSOR=zlib|lzma /DOUT=<setup.exe> georeg.nsi
;
; It copies everything (Python, the web app, the matcher weights, PostgreSQL) under
; %LOCALAPPDATA%\Programs\georeg, makes the user's own database, and adds a Start menu entry
; and a desktop icon.
; It registers no service, writes nothing outside the user's profile and HKCU, and never asks
; for an administrator. georeg.deploy.desktop starts and stops what a service would run.
;
; Silent: georeg-setup.exe /S [/WORK=<folder>] [/PORT=<number>] [/D=<install folder>] (/D last, no quotes).
; Uninstalling keeps the user's data (%LOCALAPPDATA%\georeg) and the work folder.

Unicode true
RequestExecutionLevel user
AllowSkipFiles off ; a file that cannot be written ends a silent install, not skipped
ManifestDPIAware true
!if ${COMPRESSOR} == "lzma"
  SetCompressor lzma
  SetCompressorDictSize 64
!else
  SetCompressor ${COMPRESSOR}
!endif

!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "LogicLib.nsh"
!include "x64.nsh"
!include "nsDialogs.nsh"
!include "StrFunc.nsh"
${Using:StrFunc} StrStr

!define UNINSTALL "Software\Microsoft\Windows\CurrentVersion\Uninstall\georeg-user"
!define SETTINGS "Software\georeg-user"
!define DESKTOP "-I -X utf8 -m georeg.deploy.desktop"
!define MARKER "georeg-user-install.txt"

Name "georeg"
OutFile "${OUT}"
InstallDir "$LOCALAPPDATA\Programs\georeg"
InstallDirRegKey HKCU "${SETTINGS}" "InstallDir"
BrandingText "georeg ${VERSION}"
VIProductVersion "${NUMBERS}.0"
VIAddVersionKey "ProductName" "georeg"
VIAddVersionKey "FileDescription" "georeg setup (for this user, no administrator needed)"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "georeg"

Var WorkDir
Var Port ; empty: the one kept, or georeg's usual one
Var PortBox

!define USUAL_PORT 8420 ; georeg.deploy.desktop: DEFAULT_PORT, PORTS

!define MUI_ICON "georeg.ico"
!define MUI_UNICON "georeg.ico"
!define MUI_WELCOMEFINISHPAGE_BITMAP "welcome.bmp"
!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "Install georeg on this PC"
!define MUI_WELCOMEPAGE_TEXT "This installs everything georeg needs on this one computer, for you only: the web app, the database and the processing.$\r$\n$\r$\nNo administrator is needed, and nothing is downloaded.$\r$\n$\r$\nClick Next to continue."
!insertmacro MUI_PAGE_WELCOME

!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipFolderOnUpgrade
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE CheckInstallDir
!insertmacro MUI_PAGE_DIRECTORY

!define MUI_PAGE_HEADER_TEXT "Choose your work folder"
!define MUI_PAGE_HEADER_SUBTEXT "Where your images are, and where georeg writes its results."
!define MUI_DIRECTORYPAGE_TEXT_TOP "georeg opens images, orthophotos and heights from this folder, and writes its results there. Choose the folder that holds your images, or keep this one and copy them in later. You can add more folders at any time, in georeg's window."
!define MUI_DIRECTORYPAGE_TEXT_DESTINATION "Work folder"
!define MUI_DIRECTORYPAGE_VARIABLE $WorkDir
!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipWorkOnUpgrade
!insertmacro MUI_PAGE_DIRECTORY

Page custom PortPage PortPageLeave

!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES

!define MUI_FINISHPAGE_TITLE "georeg is installed"
!define MUI_FINISHPAGE_TEXT "Open it at any time with the georeg icon on your desktop, or from the Start menu. A small window shows that it is running, and your browser opens on georeg. The first start can take a few minutes."
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_TEXT "Start georeg now"
!define MUI_FINISHPAGE_RUN_FUNCTION StartGeoreg
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

; Asks the georeg window of the install in $INSTDIR to stop, and waits until it has. Its
; programs must not run while their files are replaced or removed.
!macro StopRunning
  ${If} ${FileExists} "$INSTDIR\python\Lib\site-packages\georeg\deploy\desktop.py"
    DetailPrint "Stopping georeg, if it is running..."
    nsExec::ExecToLog '"$INSTDIR\python\python.exe" ${DESKTOP} --quit'
    Pop $0
    ${If} $0 == 2
      MessageBox MB_OK|MB_ICONSTOP "georeg is still running. Close its window, then try again. $LOCALAPPDATA\georeg\logs\desktop.log may say more." /SD IDOK
      SetErrorLevel 3
      Abort "georeg is still running"
    ${EndIf}
  ${EndIf}
!macroend

!macro Shortcut LINK MORE
  SetOutPath "$PROFILE" ; the shortcut's working folder
  CreateShortcut "${LINK}" "$INSTDIR\python\pythonw.exe" "${DESKTOP}${MORE}" "$INSTDIR\georeg.ico"
!macroend

; Only georeg's own folders, never $INSTDIR whole: the user chose it.
!macro RemovePrograms
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\pgsql"
  RMDir /r "$INSTDIR\weights"
  Delete "$INSTDIR\georeg.ico"
  Delete "$INSTDIR\setup-error.txt"
!macroend

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_OK|MB_ICONSTOP "georeg needs 64-bit Windows 10 or later." /SD IDOK
    SetErrorLevel 3
    Abort
  ${EndIf}
  ; An upgrade goes where georeg is, even over /D: a second copy would leave the first one
  ; with no way to uninstall it.
  ReadRegStr $0 HKCU "${SETTINGS}" "InstallDir"
  ${If} $0 != ""
  ${AndIf} ${FileExists} "$0\${MARKER}"
    StrCpy $INSTDIR $0
  ${EndIf}
  ; Not Documents: it is often kept in OneDrive, which would upload every image.
  StrCpy $WorkDir "$PROFILE\georeg"
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/WORK=" $1
  ${IfNot} ${Errors}
    StrCpy $WorkDir $1
  ${EndIf}
  ClearErrors
  ${GetOptions} $0 "/PORT=" $1
  ${IfNot} ${Errors}
    StrCpy $Port $1
    Call PortIsGood
    Pop $1
    ${If} $1 == 0
      MessageBox MB_OK|MB_ICONSTOP "/PORT=$Port: choose a port from 7000 to 65535, but not 10080 or 55433." /SD IDOK
      SetErrorLevel 3
      Abort
    ${EndIf}
  ${EndIf}
FunctionEnd

; $Port as an earlier install left it, or the usual one. georeg writes the file with one
; setting to a line (georeg.own_folders.save_setting): ' "port": 8620'.
Function KeptPort
  StrCpy $Port ${USUAL_PORT}
  ClearErrors
  FileOpen $0 "$LOCALAPPDATA\georeg\desktop.json" r
  ${If} ${Errors}
    Return
  ${EndIf}
  ${Do}
    FileRead $0 $1
    ${If} ${Errors}
      ${Break}
    ${EndIf}
    StrCpy $2 $1 9
    ${If} $2 == ' "port": '
      StrCpy $1 $1 5 9
      IntOp $Port $1 + 0
    ${EndIf}
  ${Loop}
  FileClose $0
  Call PortIsGood
  Pop $0
  ${If} $0 == 0
    StrCpy $Port ${USUAL_PORT}
  ${EndIf}
FunctionEnd

; Pops a port; pushes 1 when nothing on this PC uses it now, else 0. georeg itself, still
; running at an upgrade, does not count: it is stopped before the new one starts.
Function PortIsFree
  Exch $0
  Push $1
  Push $2
  Push $3
  Push $4
  StrCpy $4 0
  ClearErrors
  FileOpen $1 "$LOCALAPPDATA\georeg\running.json" r ; there while georeg runs, with its address
  ${IfNot} ${Errors}
    FileRead $1 $2
    FileClose $1
    ${StrStr} $3 $2 "://127.0.0.1:$0/"
    ${If} $3 != ""
      StrCpy $4 1
    ${EndIf}
  ${EndIf}
  ${If} $4 == 0
    ; Bound for itself alone on every address: refused when any program has the port, on one
    ; address or all, and when Windows keeps it (Hyper-V, WSL). Nothing listens, so the
    ; firewall asks nothing.
    System::Alloc 512
    Pop $1
    System::Call 'ws2_32::WSAStartup(i 0x202, p r1) i .r2'
    System::Free $1
    ${If} $2 != 0
      StrCpy $4 1 ; it cannot be told: georeg looks again when it starts
    ${Else}
      System::Call 'ws2_32::socket(i 2, i 1, i 6) p .r1'
      System::Call 'ws2_32::setsockopt(p r1, i 0xFFFF, i -5, *i 1, i 4)' ; SO_EXCLUSIVEADDRUSE
      System::Call 'ws2_32::htons(i r0) i .r2'
      System::Call '*(&i2 2, &i2 r2, &i4 0, &i8 0) p .r3' ; sockaddr_in
      System::Call 'ws2_32::bind(p r1, p r3, i 16) i .r2'
      System::Free $3
      System::Call 'ws2_32::closesocket(p r1)'
      System::Call 'ws2_32::WSACleanup()'
      ${If} $2 == 0
        StrCpy $4 1
      ${EndIf}
    ${EndIf}
  ${EndIf}
  StrCpy $0 $4
  Pop $4
  Pop $3
  Pop $2
  Pop $1
  Exch $0
FunctionEnd

; Adds PORT to the page's list when it is free, and chooses it when none is chosen yet.
!macro OfferPort PORT
  Push ${PORT}
  Call PortIsFree
  Pop $0
  ${If} $0 == 1
    ${NSD_CB_AddString} $PortBox "${PORT}"
    ${If} $Port == ""
      StrCpy $Port ${PORT}
    ${EndIf}
  ${EndIf}
!macroend

; The port of georeg's page. Shown at an upgrade too: it is the way to change it.
Function PortPage
  ${If} $Port == ""
    Call KeptPort
    Push $Port
    Call PortIsFree
    Pop $0
    ${If} $0 == 0
      StrCpy $Port "" ; the first free one of the list
    ${EndIf}
  ${EndIf}
  !insertmacro MUI_HEADER_TEXT "Choose georeg's port" "The number in its address on this PC, such as http://127.0.0.1:${USUAL_PORT}"
  nsDialogs::Create 1018
  Pop $0
  ${If} $0 == error
    Abort
  ${EndIf}
  ${NSD_CreateLabel} 0 0 100% 36u "Two programs cannot use the same port at the same time. The list has only ports that are free now. A program that is not open now is not seen: open the ones you use beside georeg first. You can also type a number from 7000 to 65535."
  Pop $0
  ${NSD_CreateLabel} 0 46u 30u 12u "Port:"
  Pop $0
  ${NSD_CreateComboBox} 32u 44u 70u 90u ""
  Pop $PortBox
  !insertmacro OfferPort 8420
  !insertmacro OfferPort 8520
  !insertmacro OfferPort 8620
  !insertmacro OfferPort 8720
  !insertmacro OfferPort 8820
  !insertmacro OfferPort 9420
  !insertmacro OfferPort 9520
  !insertmacro OfferPort 9620
  SendMessage $PortBox ${CB_FINDSTRINGEXACT} -1 "STR:$Port" $0
  ${If} $0 = -1 ; one kept or typed before
  ${AndIf} $Port != ""
    Push $Port
    Call PortIsFree
    Pop $0
    ${If} $0 == 1
      ${NSD_CB_AddString} $PortBox $Port
    ${EndIf}
  ${EndIf}
  ${NSD_SetText} $PortBox $Port
  ${NSD_CreateLabel} 0 70u 100% 36u "You can change it later with the Port... button in georeg's window. If the port is taken when georeg starts, georeg uses the next free one and says so."
  Pop $0
  nsDialogs::Show
FunctionEnd

Function PortPageLeave
  ${NSD_GetText} $PortBox $Port
  Call PortIsGood
  Pop $0
  ${If} $0 == 0
    MessageBox MB_OK|MB_ICONEXCLAMATION "Choose a port from 7000 to 65535, but not 10080, which browsers do not open, or 55433, which georeg's database uses."
    Abort
  ${EndIf}
  Push $Port
  Call PortIsFree
  Pop $0
  ${If} $0 == 0
    MessageBox MB_YESNO|MB_ICONEXCLAMATION|MB_DEFBUTTON2 "Another program on this PC uses port $Port now. georeg cannot use it while that program is open.$\r$\n$\r$\nUse $Port all the same?" IDYES keep
    Abort
    keep:
  ${EndIf}
FunctionEnd

Function PortIsGood ; of $Port; pushes 1 or 0
  IntOp $0 $Port + 0
  ${If} $0 S== $Port ; digits only
  ${AndIf} $0 >= 7000
  ${AndIf} $0 <= 65535
  ${AndIf} $0 != 10080
  ${AndIf} $0 != 55433 ; the database's
    Push 1
  ${Else}
    Push 0
  ${EndIf}
FunctionEnd

; A folder with someone else's files in it is not used: georeg replaces its "python"
; folder at an upgrade and removes it when uninstalled.
Function InstallDirIsOurs ; pushes 1 or 0
  ${DirState} "$INSTDIR" $0 ; 1: it is there, with files in it
  ${If} $0 == 1
  ${AndIfNot} ${FileExists} "$INSTDIR\${MARKER}"
    Push 0
  ${Else}
    Push 1
  ${EndIf}
FunctionEnd

Function CheckInstallDir
  Call InstallDirIsOurs
  Pop $0
  ${If} $0 == 0
    MessageBox MB_OK|MB_ICONEXCLAMATION "$INSTDIR already holds other files. Choose an empty or a new folder."
    Abort
  ${EndIf}
FunctionEnd

Function SkipFolderOnUpgrade
  ${If} ${FileExists} "$INSTDIR\${MARKER}"
    Abort
  ${EndIf}
FunctionEnd

Function SkipWorkOnUpgrade
  ${If} ${FileExists} "$LOCALAPPDATA\georeg\desktop.json"
    Abort
  ${EndIf}
FunctionEnd

Function StartGeoreg
  SetOutPath "$PROFILE"
  Exec '"$INSTDIR\python\pythonw.exe" ${DESKTOP}'
FunctionEnd

Section "georeg (required)" Required
  SectionIn RO
  Call InstallDirIsOurs ; a silent install shows no folder page
  Pop $0
  ${If} $0 == 0
    SetErrorLevel 3
    Abort "$INSTDIR already holds other files"
  ${EndIf}
  !insertmacro StopRunning
  !insertmacro RemovePrograms

  SetOutPath "$INSTDIR"
  FileOpen $0 "$INSTDIR\${MARKER}" w
  FileWrite $0 "georeg ${VERSION}, installed for this user. Uninstall it in Settings, Apps.$\r$\n"
  FileClose $0
  SetDetailsPrint textonly ; tens of thousands of files: the list would only slow it
  File /r /x winsw "${BUNDLE}\*"
  SetDetailsPrint both
  File "georeg.ico"
  WriteUninstaller "$INSTDIR\uninstall.exe"

  WriteRegStr HKCU "${SETTINGS}" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL}" "DisplayName" "georeg (this user)"
  WriteRegStr HKCU "${UNINSTALL}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINSTALL}" "Publisher" "georeg"
  WriteRegStr HKCU "${UNINSTALL}" "DisplayIcon" "$INSTDIR\georeg.ico"
  WriteRegStr HKCU "${UNINSTALL}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNINSTALL}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINSTALL}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINSTALL}" "NoRepair" 1
  SectionGetSize ${Required} $0
  WriteRegDWORD HKCU "${UNINSTALL}" "EstimatedSize" $0

  DetailPrint "Making the database..."
  StrCpy $1 ""
  ${IfNot} ${FileExists} "$LOCALAPPDATA\georeg\desktop.json"
    StrCpy $1 '--work "$WorkDir\."' ; "\.": a drive's own "D:\" would swallow the quote
  ${EndIf}
  ${If} $Port != ""
    StrCpy $1 '$1 --port $Port'
  ${EndIf}
  nsExec::ExecToStack '"$INSTDIR\python\python.exe" ${DESKTOP} --setup $1'
  Pop $0
  Pop $1 ; what it said, its first 1000 letters
  DetailPrint "$1"
  ${If} $0 != 0
    FileOpen $2 "$INSTDIR\setup-error.txt" w
    FileWriteUTF16LE /BOM $2 "($0) $1"
    FileClose $2
    MessageBox MB_OK|MB_ICONSTOP "georeg could not make its database:$\r$\n$\r$\n$1$\r$\nThis is also in $INSTDIR\setup-error.txt." /SD IDOK
    SetErrorLevel 4
    Abort "The set-up failed ($0)"
  ${EndIf}

  !insertmacro Shortcut "$SMPROGRAMS\georeg.lnk" ""
SectionEnd

Section "Desktop shortcut" DesktopShortcut
  !insertmacro Shortcut "$DESKTOP\georeg.lnk" ""
SectionEnd

Section /o "Start at sign-in" AtSignIn
  !insertmacro Shortcut "$SMSTARTUP\georeg.lnk" " --minimized"
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${Required} "The web app, the database and the processing."
  !insertmacro MUI_DESCRIPTION_TEXT ${DesktopShortcut} "An icon on your desktop. The Start menu has one either way."
  !insertmacro MUI_DESCRIPTION_TEXT ${AtSignIn} "georeg starts, minimised, each time you sign in to Windows."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  !insertmacro StopRunning
  !insertmacro RemovePrograms
  Delete "$SMPROGRAMS\georeg.lnk"
  Delete "$DESKTOP\georeg.lnk"
  Delete "$SMSTARTUP\georeg.lnk"
  Delete "$INSTDIR\${MARKER}"
  Delete "$INSTDIR\uninstall.exe"
  SetOutPath "$TEMP"
  RMDir "$INSTDIR" ; only when nothing else is in it
  DeleteRegKey HKCU "${UNINSTALL}"
  DeleteRegKey HKCU "${SETTINGS}"
  DetailPrint "Kept: your jobs and settings in $LOCALAPPDATA\georeg, and your work folder."
SectionEnd
