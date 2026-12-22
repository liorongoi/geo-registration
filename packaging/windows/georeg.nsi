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
; Silent: georeg-setup.exe /S [/WORK=<folder>] [/D=<install folder>] (/D last, no quotes).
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
